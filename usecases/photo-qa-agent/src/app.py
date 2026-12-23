# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Photo-QA Agent — Chainlit handlers.

Each turn:
  1. Layer 1 labels the *latest* question (layer1.classify) with one of
     SCENE_UNDERSTANDING / OCR / GROUNDING / RETRIEVAL / GENERAL, using the
     embedding classifier the user picked (⚙ or `router bge|qwen`).
  2. The category picks the model (layer1.pick_backend over CATEGORY_MODELS).
  3. The turn, with its conversation history, goes to that model by its real
     name through LiteLLM, and streams under a router card that
     shows the decision and its latency.

Run with `python main.py` (or `chainlit run app.py`).
"""

from __future__ import annotations

import asyncio
import hmac
import logging
from typing import Any, Dict, List, Optional

import chainlit as cl
from chainlit.input_widget import Select
from openai import AsyncOpenAI

import config
import gateway
import layer1
import telemetry
import ui

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- sign-in

if config.UI_PASSWORD:
    @cl.password_auth_callback
    def auth(username: str, password: str) -> Optional[cl.User]:
        ok_user = hmac.compare_digest(username.encode(), config.UI_USERNAME.encode())
        ok_pass = hmac.compare_digest(password.encode(), config.UI_PASSWORD.encode())
        return cl.User(identifier=username) if ok_user and ok_pass else None


# ---------------------------------------------------------------- session


def active_key() -> str:
    key = cl.user_session.get("router") or config.DEFAULT_ROUTER
    return key if key in layer1.ROUTERS else config.DEFAULT_ROUTER


def session_turns() -> List[Dict[str, Any]]:
    return cl.user_session.get("turns") or []


async def router_settings() -> None:
    await cl.ChatSettings([
        Select(
            id="router", label="Layer 1 classifier",
            values=[layer1.router_label(k) for k in layer1.ROUTER_ORDER],
            initial_index=layer1.ROUTER_ORDER.index(active_key()),
        )
    ]).send()


async def set_router(key: str) -> None:
    cl.user_session.set("router", key)
    await router_settings()  # keep ⚙ in step with a typed `router` command
    spec = layer1.ROUTERS[key]
    await cl.Message(
        content=f"{spec['icon']} Layer 1 is now the **{spec['name']}** — `{spec['layer1']}`, "
                f"{spec['how']}. *{spec['cost'].capitalize()}.*",
        author="router",
    ).send()


async def send_welcome(client: AsyncOpenAI) -> None:
    available, specs = await asyncio.gather(gateway.list_models(client), telemetry.machine_specs())
    cl.user_session.set("available", available)
    await cl.Message(content=ui.welcome_markdown(active_key(), available, specs)).send()


async def metrics_markdown() -> str:
    host, vllm, pods = await asyncio.gather(
        telemetry.host_telemetry(), telemetry.vllm_telemetry(), telemetry.pod_telemetry()
    )
    parts = ["## 📡 Telemetry", host, vllm]
    if pods:
        parts.append(pods)
    parts.append(ui.session_telemetry(session_turns()))
    return "\n\n".join(parts)


# ---------------------------------------------------------------- lifecycle


@cl.on_chat_start
async def start() -> None:
    client = gateway.make_client()
    cl.user_session.set("client", client)
    cl.user_session.set("history", [])
    cl.user_session.set("turns", [])
    cl.user_session.set("router", config.DEFAULT_ROUTER)
    await router_settings()
    await send_welcome(client)


@cl.on_settings_update
async def settings_update(settings: Dict[str, Any]) -> None:
    key = layer1.LABEL_TO_KEY.get(settings.get("router", ""))
    if key is not None and key != active_key():
        await set_router(key)


@cl.on_chat_end
async def end() -> None:
    client: Optional[AsyncOpenAI] = cl.user_session.get("client")
    if client is not None:
        try:
            await client.close()
        except Exception:  # noqa: BLE001 - nothing useful to do on shutdown
            logger.debug("Closing the session's OpenAI client failed (ignored)", exc_info=True)


# ---------------------------------------------------------------- commands


async def handle_command(client: AsyncOpenAI, command: str) -> bool:
    """Run a typed command. False if `command` is not one, i.e. a chat turn."""
    if command in ("help", "?"):
        await send_welcome(client)
    elif command in ("metrics", "show metrics", "telemetry", "stats"):
        pending = cl.Message(content="📡 Sampling telemetry …")
        await pending.send()
        pending.content = await metrics_markdown()
        await pending.update()
    elif command == "router" or command.startswith("router "):
        wanted = command[len("router"):].strip()
        if not wanted:
            await cl.Message(content=(
                f"## 🧭 Layer 1\n\n{ui.router_comparison()}\n\n"
                f"Active: **{layer1.ROUTERS[active_key()]['name']}**.\n\n"
                f"{ui.mapping_markdown(cl.user_session.get('available') or [])}"
            )).send()
        elif wanted in layer1.ROUTER_ALIASES:
            await set_router(layer1.ROUTER_ALIASES[wanted])
        else:
            await cl.Message(content=f"Unknown router `{wanted}` — use `router bge` "
                                     f"(`{config.EMBEDDING_MODEL}`) or `router qwen` "
                                     f"(`{config.QWEN_EMBEDDING_MODEL}`).").send()
    elif command == "clear":
        cl.user_session.set("history", [])
        await cl.Message(content="🧹 Conversation cleared.").send()
    elif command == "routes":
        await cl.Message(content=ui.routes_markdown(session_turns())).send()
    elif command in ("specs", "machine", "hardware"):
        await cl.Message(content=f"## 🖥 Machine\n\n{await telemetry.machine_specs()}").send()
    elif command == "models":
        available = await gateway.list_models(client)
        cl.user_session.set("available", available)
        body = "\n".join(f"- `{m}`" for m in sorted(available)) or "*(none returned)*"
        await cl.Message(content=f"## Models on `{config.LLM_BASE_URL}`\n{body}").send()
    elif command == "probe" or command.startswith("probe "):
        # Bare `probe` follows the session; `probe bge|qwen` checks either
        # encoder without switching routers first.
        wanted = command[len("probe"):].strip()
        key = layer1.ROUTER_ALIASES.get(wanted, active_key()) if wanted else active_key()
        probe = cl.Message(content=f"🔎 Probing `{layer1.ROUTERS[key]['layer1']}` …")
        await probe.send()
        probe.content = await gateway.probe_embedding(client, key)
        await probe.update()
    else:
        return False
    return True


# ---------------------------------------------------------------- chat turn


@cl.on_message
async def main(message: cl.Message) -> None:
    # Chainlit calls on_chat_end (which closes the client) on a temporary disconnect,
    # then restores the session without on_chat_start: recreate a closed client.
    client: Optional[AsyncOpenAI] = cl.user_session.get("client")
    if client is None or client.is_closed():
        client = gateway.make_client()
        cl.user_session.set("client", client)
    if await handle_command(client, message.content.strip().lower()):
        return

    parts, notes = gateway.image_parts(message.elements or [])
    text = message.content.strip()
    if not text and parts:
        text = "Describe this image."
    if not text:
        await cl.Message(content="Attach an image (📎) and ask a question about it, "
                                 "or type `help`.").send()
        return
    if notes:
        await cl.Message(content="📎 " + "; ".join(notes), author="attachments").send()

    before = telemetry.proc_stat()
    key = active_key()
    spec = layer1.ROUTERS[key]
    pending = cl.Message(content=f"{spec['icon']} Classifying with `{spec['layer1']}` …",
                         author="router")
    await pending.send()

    decision = await layer1.classify(client, key, text)
    model, skipped = layer1.pick_backend(decision["category"], cl.user_session.get("available") or [])
    pending.content = ui.route_card(key, text, decision, model, skipped)
    await pending.update()

    turns = session_turns()
    record: Dict[str, Any] = {"router": key, "category": decision["category"], "model": model,
                              "classify": decision["latency"], "elapsed": 0.0}

    history: List[Dict[str, Any]] = cl.user_session.get("history") or []
    content: Any = ([{"type": "text", "text": text}] + parts) if parts else text

    if model in config.EMBED_BACKENDS:
        # This message's image, else the latest one in the conversation.
        image_url = parts[0]["image_url"]["url"] if parts else gateway.latest_image_url(history)
        try:
            body, elapsed = await gateway.retrieval_turn(client, model, text, image_url)
        except Exception as exc:  # noqa: BLE001
            body, elapsed = f"❌ **Embedding request failed** — `{type(exc).__name__}: {exc}`", 0.0
        else:
            # Keep the turn, and any new image, so later questions see it.
            cl.user_session.set("history", gateway.trim_history(history + [
                {"role": "user", "content": content},
                {"role": "assistant", "content": "(Returned a retrieval embedding for this request.)"},
            ]))
        record["elapsed"] = elapsed
        turns.append(record)
        cl.user_session.set("turns", turns)
        await cl.Message(content=body + telemetry.turn_telemetry(before)).send()
        return
    # Build the request on a copy: the saved history changes only once the turn
    # has an answer, so a failed request keeps the previous image.
    request_history = gateway.trim_history(history + [{"role": "user", "content": content}])

    try:
        started = await gateway.start_stream(client, request_history, model)
    except Exception as exc:  # noqa: BLE001 - show LiteLLM's error verbatim
        pending.content += (f"\n\n❌ **Request to `{model}` failed** — `{type(exc).__name__}: {exc}`"
                            f"\n\n*Is it registered in LiteLLM? Type `models`, or remap it "
                            f"with `CATEGORY_MODELS`.*")
        await pending.update()
        return

    try:
        pending.content = ui.route_card(key, text, decision, model, skipped,
                                        started["header_latency"])
        await pending.update()

        out = cl.Message(content="", author=model.split("/")[-1])
        await out.send()
        result = await gateway.consume_stream(started, out)
    except BaseException:
        # Stop cancels this handler, not the stream reader: stop the reader and close
        # the response so the model stops generating, then let the cancellation through.
        await gateway.stop_stream(started)
        raise
    if result["error"] is not None:
        exc = result["error"]
        await out.stream_token(f"\n\n❌ **Stream ended early** — `{type(exc).__name__}: {exc}`")

    # Save the turn only when the model answered; otherwise the saved history,
    # and its image, stays as it was.
    if out.content:
        cl.user_session.set(
            "history", request_history + [{"role": "assistant", "content": out.content}]
        )

    record.update(elapsed=result["elapsed"], ttft=result.get("ttft"))
    if result.get("completion_tokens") and result.get("ttft") and result["elapsed"] > result["ttft"]:
        record["tps"] = result["completion_tokens"] / (result["elapsed"] - result["ttft"])
    turns.append(record)
    cl.user_session.set("turns", turns)

    await out.stream_token(ui.timings_footer(result, model) + telemetry.turn_telemetry(before))
    await out.update()
