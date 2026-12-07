# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Layer 1: label the latest question with an image-understanding category.

Only the *latest* question is classified, so "describe this" and "read the
text on it", asked about the same image in one chat, land on different models.
The labelling runs in the app rather than in the model gateway so every turn
can show its decision (category, per-category scores, latency), the two
encoders can be compared side by side, and the platform needs no router
configuration.

Two embedding classifiers are offered — BAAI/bge-base-en-v1.5 (LiteLLM name
bge-base-en) and Qwen/Qwen3-Embedding-0.6B (qwen3-embedding-0-6b). Each
embeds the question once and takes the nearest of the per-category example
questions (category_router.py); no generation, so one encoder pass per question.
The category -> model step is config.CATEGORY_MODELS.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Tuple

from openai import AsyncOpenAI

import config
from category_router import CategoryRouter, CategoryRouterConfig

# The two classifiers the user picks between (⚙ or `router bge|qwen`).
ROUTERS: Dict[str, Dict[str, str]] = {
    "bge": {
        "key": "bge",
        "name": "BGE embedding classifier",
        "layer1": config.EMBEDDING_MODEL,
        "how": "110M-parameter BERT encoder, nearest category example",
        "cost": "one short encoder pass per question, no decoding",
        "icon": "📐",
    },
    "qwen": {
        "key": "qwen",
        "name": "Qwen3 embedding classifier",
        "layer1": config.QWEN_EMBEDDING_MODEL,
        "how": "0.6B Qwen3 encoder, nearest category example",
        "cost": "one larger encoder pass per question, no decoding",
        "icon": "🧬",
    },
}
ROUTER_ORDER = ["bge", "qwen"]

# Typed aliases for the `router` and `probe` commands.
ROUTER_ALIASES = {
    "bge": "bge", "embed": "bge", "bge-base": "bge",
    "qwen": "qwen", "qwen3": "qwen", "qwen3-embedding": "qwen",
    config.EMBEDDING_MODEL.lower(): "bge", config.QWEN_EMBEDDING_MODEL.lower(): "qwen",
}


def router_label(key: str) -> str:
    """The string shown in the ⚙ settings dropdown for one router."""
    spec = ROUTERS[key]
    return f"{spec['icon']} {spec['name']} — {spec['layer1']}"


LABEL_TO_KEY = {router_label(k): k for k in ROUTER_ORDER}

def _router(model: str, threshold: float, prefix: str = "") -> CategoryRouter:
    """One encoder's Layer 1: the shared example corpus, scored with this encoder."""
    return CategoryRouter(CategoryRouterConfig(
        embedding_model=model,
        embedding_similarity_threshold=threshold,
        embedding_query_prefix=prefix,
    ))


CLASSIFIERS: Dict[str, CategoryRouter] = {
    "bge": _router(config.EMBEDDING_MODEL, config.EMBED_THRESHOLD),
    "qwen": _router(config.QWEN_EMBEDDING_MODEL, config.QWEN_EMBED_THRESHOLD,
                    config.QWEN_EMBED_QUERY_PREFIX),
}
CATEGORY_NAMES = CLASSIFIERS["bge"].category_names
_FIT_LOCKS = {key: asyncio.Lock() for key in CLASSIFIERS}


async def embed(client: AsyncOpenAI, model: str, texts: List[str], timeout: float) -> List[List[float]]:
    resp = await asyncio.wait_for(client.embeddings.create(model=model, input=texts), timeout)
    data = sorted(resp.data, key=lambda d: d.index)
    return [d.embedding for d in data]


async def _ensure_index(client: AsyncOpenAI, key: str) -> Tuple[bool, str]:
    """Embed the category examples once per process and encoder. (ready, note)."""
    router = CLASSIFIERS[key]
    if router.embedding_ready:
        return True, ""
    async with _FIT_LOCKS[key]:
        if router.embedding_ready:
            return True, ""
        corpus = router.embedding_corpus
        t0 = time.perf_counter()
        try:
            router.fit_embedding_index(
                await embed(client, router.config.embedding_model, corpus, config.EMBED_FIT_TIMEOUT)
            )
        except Exception as exc:  # noqa: BLE001 - falls back to keywords
            return False, f"could not embed the example corpus: `{type(exc).__name__}: {exc}`"
        return True, (f"embedded {len(corpus)} category examples in "
                      f"{time.perf_counter() - t0:.1f}s (first turn only)")


async def classify(client: AsyncOpenAI, key: str, text: str) -> Dict[str, Any]:
    """Layer 1 on one question. {category, via, latency, scores?, note}."""
    router = CLASSIFIERS[key]
    out: Dict[str, Any] = {"category": None, "via": "", "note": ""}
    t0 = time.perf_counter()
    try:
        ready, out["note"] = await _ensure_index(client, key)
        if ready:
            t0 = time.perf_counter()  # the one-off warm-up is not this turn's cost
            vec = (await embed(client, router.config.embedding_model,
                               [router.build_embedding_input(text)],
                               config.CLASSIFIER_TIMEOUT))[0]
            out["scores"] = router.embedding_index.scores(vec)
            verdict = router.classify_embedding(vec)
            if verdict.category:
                out.update(category=verdict.category, via="embedding")
            else:
                out["note"] = (
                    f"best match `{verdict.best}` scored {verdict.score:.3f}, below the "
                    f"{router.config.embedding_similarity_threshold} floor"
                )
    except Exception as exc:  # noqa: BLE001 - Layer 1 must never fail the turn
        out["note"] = f"`{ROUTERS[key]['layer1']}` failed: `{type(exc).__name__}: {exc}`"

    if not out["category"]:
        kw = router.classify_keywords(text)
        if kw:
            out.update(category=kw, via="keywords")
        else:
            out.update(category=router.config.fallback_category, via="fallback")
    out["latency"] = time.perf_counter() - t0
    return out


def pick_backend(category: str, available: List[str]) -> Tuple[str, List[str]]:
    """(model, skipped) — the first of the category's models LiteLLM serves."""
    wanted = (config.CATEGORY_MODELS.get(category) or config.CATEGORY_MODELS.get("GENERAL")
              or config.VLM_BACKENDS)
    if not available:
        return wanted[0], []
    for i, model in enumerate(wanted):
        if model in available:
            return model, wanted[:i]
    # Nothing listed is served: any chat backend beats failing the turn.
    live = [m for m in config.VLM_BACKENDS if m in available]
    return (live[0] if live else wanted[0]), wanted
