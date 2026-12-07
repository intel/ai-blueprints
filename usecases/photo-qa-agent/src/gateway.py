# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Everything that talks to LiteLLM (the OpenAI-compatible model gateway): client, image prep, streaming,
the retrieval turn, and the Layer 1 probes."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import mimetypes
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import chainlit as cl
import httpx
from openai import AsyncOpenAI

import config
import layer1

# ------------------------------------------------------------------ http client


def make_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=config.LLM_BASE_URL,
        api_key=config.LLM_API_KEY,
        timeout=config.REQUEST_TIMEOUT,
        max_retries=0,  # a CPU request is slow; let failures surface
        http_client=httpx.AsyncClient(verify=config.VERIFY_SSL, timeout=config.REQUEST_TIMEOUT),
    )


async def list_models(client: AsyncOpenAI) -> List[str]:
    try:
        page = await client.models.list()
        return [m.id for m in page.data]
    except Exception as exc:  # noqa: BLE001 - surfaced in the welcome message
        print(f"[photo-qa] /v1/models failed: {type(exc).__name__}: {exc}")
        return []


# ------------------------------------------------------------------- image prep


def _downscale(raw: bytes, mime: str) -> Tuple[bytes, str, Optional[str]]:
    """Shrink the long side to IMAGE_MAX_PX. CPU vision prefill scales with pixel
    count, so a phone photo costs minutes if sent at full size."""
    if config.IMAGE_MAX_PX <= 0:
        return raw, mime, None
    try:
        from PIL import Image
    except ImportError:  # Pillow is optional
        return raw, mime, None
    try:
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        if max(w, h) <= config.IMAGE_MAX_PX:
            return raw, mime, f"{w}×{h}"
        scale = config.IMAGE_MAX_PX / float(max(w, h))
        img = img.convert("RGB").resize((max(1, int(w * scale)), max(1, int(h * scale))))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue(), "image/jpeg", f"{w}×{h} → {img.size[0]}×{img.size[1]}"
    except Exception as exc:  # noqa: BLE001 - never fail a turn over resizing
        print(f"[photo-qa] downscale skipped: {type(exc).__name__}: {exc}")
        return raw, mime, None


def image_parts(elements: List[Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Chainlit attachments -> OpenAI image_url parts as base64 data URIs.

    Data URIs (rather than links) mean the vLLM pods never have to reach the
    network to fetch the image — they have no egress on most clusters.
    """
    parts: List[Dict[str, Any]] = []
    notes: List[str] = []
    for el in elements:
        path = getattr(el, "path", None)
        if not path or not os.path.exists(path):
            continue
        mime = getattr(el, "mime", None) or mimetypes.guess_type(path)[0] or ""
        name = getattr(el, "name", os.path.basename(path))
        if not mime.startswith("image/"):
            notes.append(f"skipped **{name}** (`{mime or 'unknown type'}` is not an image)")
            continue
        with open(path, "rb") as fh:
            raw = fh.read()
        raw, mime, resized = _downscale(raw, mime)
        b64 = base64.b64encode(raw).decode()
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        notes.append(f"attached **{name}**"
                     + (f" ({resized}, {len(raw) // 1024} KiB)" if resized else ""))
    return parts, notes


def trim_history(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep the conversation, drop old pixels.

    Resending every image on every turn makes CPU latency grow without bound,
    so only the newest KEEP_IMAGE_TURNS image-bearing turns keep their image;
    older ones keep their text and a placeholder.

    Returns a new list. The caller's messages are never modified: a trimmed
    message is replaced by a copy, so a request that fails can leave the saved
    history, and its images, as they were.
    """
    out = list(history[-config.MAX_HISTORY_MESSAGES:])
    kept = 0
    for i in range(len(out) - 1, -1, -1):
        msg = out[i]
        if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            continue
        if not any(p.get("type") == "image_url" for p in msg["content"]):
            continue
        kept += 1
        if kept <= max(0, config.KEEP_IMAGE_TURNS):
            continue
        out[i] = {**msg, "content": [
            p if p.get("type") == "text"
            else {"type": "text", "text": "[earlier image omitted from history]"}
            for p in msg["content"]
        ]}
    return out


def latest_image_url(history: List[Dict[str, Any]]) -> Optional[str]:
    """The most recent image the user sent in this conversation, if any."""
    for msg in reversed(history):
        if msg.get("role") == "user" and isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if part.get("type") == "image_url":
                    return part["image_url"]["url"]
    return None


# ------------------------------------------------------------------- streaming


async def start_stream(client: AsyncOpenAI, messages: List[Dict[str, Any]], model: str) -> Dict[str, Any]:
    """Open one completion and drain it in the background.

    Returns as soon as the response headers arrive, so the router card can be
    updated before the first token without the update inflating the measured
    time-to-first-token.
    """
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": config.MAX_TOKENS,
        "temperature": config.TEMPERATURE,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    try:
        stream = await client.chat.completions.create(**kwargs)
    except Exception as exc:  # noqa: BLE001
        # Not every backend accepts stream_options; usage stats are optional.
        if "stream_options" not in str(exc):
            raise
        kwargs.pop("stream_options", None)
        stream = await client.chat.completions.create(**kwargs)

    header_latency = time.perf_counter() - t0
    queue: asyncio.Queue = asyncio.Queue()
    state: Dict[str, Any] = {"ttft": None, "usage": None, "error": None, "elapsed": None}

    async def _drain() -> None:
        try:
            async for chunk in stream:
                if getattr(chunk, "usage", None):
                    state["usage"] = chunk.usage
                if not chunk.choices:
                    continue
                text = getattr(chunk.choices[0].delta, "content", None)
                if text:
                    if state["ttft"] is None:
                        state["ttft"] = time.perf_counter() - t0
                    await queue.put(text)
        except Exception as exc:  # noqa: BLE001 - reported to the caller
            state["error"] = exc
        finally:
            state["elapsed"] = time.perf_counter() - t0
            await queue.put(None)

    return {"queue": queue, "task": asyncio.create_task(_drain()), "state": state,
            "stream": stream, "header_latency": header_latency}


async def stop_stream(started: Dict[str, Any]) -> None:
    """Stop a stream nobody reads any more: cancel the reader, close the HTTP response.

    The reader is a separate task, so cancelling the message handler (Chainlit's
    Stop button) does not stop it; without this the model keeps generating.
    """
    started["task"].cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await started["task"]
    with contextlib.suppress(Exception):
        await started["stream"].close()


async def consume_stream(started: Dict[str, Any], out: cl.Message) -> Dict[str, Any]:
    """Pump the background stream into `out` and summarise the turn."""
    queue: asyncio.Queue = started["queue"]
    while True:
        item = await queue.get()
        if item is None:
            break
        await out.stream_token(item)
    await started["task"]
    state, usage = started["state"], started["state"]["usage"]
    return {
        "elapsed": state["elapsed"] or 0.0,
        "ttft": state["ttft"],
        "error": state["error"],
        "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
    }


# --------------------------------------------------------------- retrieval turn


async def retrieval_turn(client: AsyncOpenAI, model: str, text: str,
                         image_url: Optional[str]) -> Tuple[str, float]:
    """RETRIEVAL routed to an embedding model: return the query embedding.

    The image goes along in vLLM's chat-style embedding input when the gateway
    passes it through; otherwise the text alone is embedded.
    """
    t0 = time.perf_counter()
    used = "text"
    resp = None
    if image_url:
        try:
            resp = await client.embeddings.create(
                model=model, input=text,
                extra_body={"messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": text},
                ]}]},
            )
            used = "image + text, if the gateway forwarded the image"
        except Exception:  # noqa: BLE001 - fall back to text-only
            resp = None
    if resp is None:
        resp = await client.embeddings.create(model=model, input=[text])
    vec = resp.data[0].embedding
    elapsed = time.perf_counter() - t0
    norm = sum(v * v for v in vec) ** 0.5
    head = ", ".join(f"{v:+.4f}" for v in vec[:8])
    return (
        f"🔎 **Retrieval embedding** from `{model}` ({used}): **{len(vec)}-d** vector, "
        f"‖v‖ = {norm:.3f}, in {elapsed:.2f}s.\n\n`[{head}, …]`\n\n"
        f"*This is the vector a multimodal search index is queried or populated with; "
        f"the demo has no index attached, so no text answer is generated. Set "
        f"`CATEGORY_MODELS=RETRIEVAL=qwen3-vl-2b` to answer in chat instead.*"
    ), elapsed


# --------------------------------------------------------------- layer 1 probes

# The same request for both encoders, so their latencies are directly comparable.
_PROBE_REQUEST = "Read the text on this receipt and return the total"


async def probe_embedding(client: AsyncOpenAI, key: str) -> str:
    """Call one encoder the way its classifier does: the category examples once
    at warm-up, then one vector per question."""
    router = layer1.CLASSIFIERS[key]
    model = router.config.embedding_model
    corpus = router.embedding_corpus
    variants: List[Tuple[str, List[str], float, str]] = [
        ("per question (1 input)", [router.build_embedding_input(_PROBE_REQUEST)],
         config.CLASSIFIER_TIMEOUT, "CLASSIFIER_TIMEOUT"),
        (f"warm-up ({len(corpus)} examples)", corpus, config.EMBED_FIT_TIMEOUT, "EMBED_FIT_TIMEOUT"),
    ]
    rows: List[str] = []
    for label, inputs, budget, knob in variants:
        t0 = time.perf_counter()
        try:
            resp = await client.embeddings.create(model=model, input=inputs, timeout=180)
            took = time.perf_counter() - t0
            data = list(getattr(resp, "data", []) or [])
            dim = len(getattr(data[0], "embedding", []) or []) if data else 0
            usage = getattr(resp, "usage", None)
            tokens = f"{getattr(usage, 'prompt_tokens', '?')} in" if usage else ""
            verdict = "✅" if took <= budget else f"⚠️ over the {budget:g}s `{knob}`"
            if len(data) != len(inputs):
                verdict = f"❌ asked for {len(inputs)} vectors, got {len(data)}"
            rows.append(f"| {label} | {took:.2f}s | {tokens} | {len(data)} × {dim}d | {verdict} |")
        except Exception as exc:  # noqa: BLE001 - the error text is the point
            detail = str(exc).replace("|", "\\|")[:300]
            rows.append(f"| {label} | {time.perf_counter() - t0:.2f}s | — | — | "
                        f"❌ `{type(exc).__name__}` {detail} |")

    other = next(k for k in layer1.ROUTER_ORDER if k != key)
    threshold_knob = "EMBED_THRESHOLD" if key == "bge" else "QWEN_EMBED_THRESHOLD"
    model_knob = "EMBEDDING_MODEL" if key == "bge" else "QWEN_EMBEDDING_MODEL"
    return "\n".join([
        f"## {layer1.ROUTERS[key]['icon']} Embedding probe — `{model}`",
        "",
        "*The two calls this classifier makes: the category examples once per app "
        "process, then one vector per question.*",
        "",
        "| Call | Latency | Tokens | Vectors | Verdict |",
        "| --- | --- | --- | --- | --- |",
        *rows,
        "",
        "**Reading it**",
        "",
        f"- Both rows fail → `{model}` is not serving, or is registered in LiteLLM under "
        f"another name (`{model_knob}`), or not with `model_info.mode: embedding`.",
        "- Warm-up over budget → raise `EMBED_FIT_TIMEOUT`. It is paid once per app process, "
        "by the first turn on this classifier.",
        "- Per-question row over budget → raise `CLASSIFIER_TIMEOUT`; run the probe twice, the "
        "first call on a cold encoder is much slower than the steady state.",
        "- Both rows fast but turns still fall back to keywords → the question did not resemble "
        "any category example. The router card prints every category's score; lower "
        f"`{threshold_knob}` if the right category wins but under the floor.",
        "",
        f"*The other classifier is probed with `probe {other}`.*",
    ])
