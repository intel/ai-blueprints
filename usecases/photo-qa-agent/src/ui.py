# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Markdown the chat renders. Pure functions: session state is passed in."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import config
import layer1

CATEGORY_ICONS = {
    "SCENE_UNDERSTANDING": "🏞", "OCR": "🔤", "GROUNDING": "🎯",
    "RETRIEVAL": "🔎", "GENERAL": "💬",
}

_VIA = {
    "embedding": "nearest category example",
    "keywords": "⚠️ Layer 1 gave no answer — keyword fallback",
    "fallback": "⚠️ no signal — fallback category",
}


def badge(ok: bool) -> str:
    return "🟢" if ok else "🔴"


def router_comparison() -> str:
    """Side-by-side of the two Layer 1 options."""
    rows = "\n".join(
        f"| {s['icon']} **{s['name']}** | `{s['layer1']}` | {s['how']} | {s['cost']} |"
        for s in (layer1.ROUTERS[k] for k in layer1.ROUTER_ORDER)
    )
    return ("| Layer 1 | Runs on Xeon | How it labels | Cost |\n"
            "| --- | --- | --- | --- |\n" + rows)


def mapping_markdown(available: List[str]) -> str:
    live = set(available)
    rows = []
    for cat in layer1.CATEGORY_NAMES:
        models = config.CATEGORY_MODELS.get(cat) or []
        shown = " → ".join(
            f"{badge(m in live) if available else ''} `{m}`".strip() for m in models
        ) or "*(GENERAL's)*"
        rows.append(f"| {CATEGORY_ICONS.get(cat, '')} `{cat}` | {shown} |")
    return "| Category | Answered by (first one served) |\n| --- | --- |\n" + "\n".join(rows)


def welcome_markdown(key: str, available: List[str], specs: str) -> str:
    spec = layer1.ROUTERS[key]
    other = layer1.ROUTERS[next(k for k in layer1.ROUTER_ORDER if k != key)]
    live = set(available)
    fleet = [
        f"- {badge(s['layer1'] in live)} **Layer 1 · {s['name']}**: `{s['layer1']}`"
        for s in (layer1.ROUTERS[k] for k in layer1.ROUTER_ORDER)
    ]
    answering = sorted({m for ms in config.CATEGORY_MODELS.values() for m in ms})
    fleet += [f"- {badge(m in live)} **Answers**: `{m}`" for m in answering]
    warning = ""
    if not available:
        warning = (f"\n> 🔴 Could not read `{config.LLM_BASE_URL}/models`. Check `LLM_BASE_URL`, "
                   f"`LLM_API_KEY`, and that LiteLLM is reachable.\n")
    return f"""# 📷 Photo-QA Agent
### Intel® Agent Toolkit · multimodal understanding end to end on Intel® Xeon®

Each turn, **Layer 1 labels only your latest question** and the category picks the
model that answers — so *"describe this"* and *"read the text on it"* about the same
image go to different models.

**Layer 1: {spec['icon']} {spec['name']}** — `{spec['layer1']}`, {spec['how']}.
Switch in ⚙ or with `router {other['key']}` (`{other['layer1']}`).

{mapping_markdown(available)}

### Fleet
{chr(10).join(fleet)}
{warning}
### Machine
{specs or "*specs unavailable*"}

### Commands
Attach an image (📎) and ask about it; follow-up questions keep using it ·
`router bge|qwen` — Layer 1 ·
`metrics` — live CPU, memory, vLLM and session telemetry · `routes` — this session's
routing · `models` · `specs` · `probe [bge|qwen]` — time a Layer 1 encoder ·
`clear` · `help`

*Answers are generated on CPU: the first reply after a cold start can take minutes.
Images are downscaled to {config.IMAGE_MAX_PX}px on the long side, and only the
{config.KEEP_IMAGE_TURNS} most recent image(s) are resent as context.*
"""


def route_card(key: str, text: str, decision: Dict[str, Any], model: str,
               skipped: List[str], header_latency: Optional[float] = None) -> str:
    """The routing decision, rendered before the answer streams under it."""
    spec = layer1.ROUTERS[key]
    cat = decision["category"]
    q = text.replace("\n", " ").replace("|", "\\|")
    rows: List[Tuple[str, str]] = [
        ("Layer 1", f"{spec['icon']} {spec['name']} — `{spec['layer1']}`"),
        ("Classified", f"*“{q if len(q) <= 110 else q[:107] + '…'}”* (this turn only)"),
        ("Category", f"{CATEGORY_ICONS.get(cat, '')} **`{cat}`** — {_VIA.get(decision['via'], decision['via'])}"),
    ]
    scores = decision.get("scores")
    if scores:
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        rows.append(("Similarity", " · ".join(
            (f"**{c} {s:.3f}**" if i == 0 else f"{c} {s:.3f}") for i, (c, s) in enumerate(ranked)
        )))
    if decision.get("note"):
        note = decision["note"]
        if decision["via"] in ("keywords", "fallback"):
            note += f" — run `probe {key}` to time the encoder"
        rows.append(("Note", note))
    route = f"`{cat}` → **`{model}`**"
    if skipped:
        route += f" *(not served: {', '.join(f'`{m}`' for m in skipped)})*"
    rows.append(("Model", route))
    timing = f"classify **{decision['latency']:.3f}s**"
    if header_latency is not None:
        timing += f" · backend accepted in {header_latency:.2f}s"
    rows.append(("Decision latency", timing))
    table = "\n".join(f"| {k} | {v} |" for k, v in rows)
    return f"### 🧭 Router decision\n\n| | |\n| --- | --- |\n{table}"


def timings_footer(result: Dict[str, Any], model: str) -> str:
    """Generation cost, appended under the answer."""
    timing = f"{result['elapsed']:.1f}s total"
    if result.get("ttft"):
        timing += f" · first token {result['ttft']:.1f}s"
    if result.get("completion_tokens"):
        timing += f" · {result['completion_tokens']} tok out"
    if result.get("prompt_tokens"):
        timing += f" · {result['prompt_tokens']} tok in"
    return f"\n\n> ⏱ answered by `{model}` · {timing}"


def session_telemetry(turns: List[Dict[str, Any]]) -> str:
    if not turns:
        return "### 📊 This session\n\n*No routed turns yet.*"
    lines = ["### 📊 This session", "",
             "| Layer 1 | Turns | Mean classify |", "| --- | ---: | ---: |"]
    for key in layer1.ROUTER_ORDER:
        ts = [t for t in turns if t["router"] == key]
        if ts:
            s = layer1.ROUTERS[key]
            lines.append(f"| {s['icon']} `{s['layer1']}` | {len(ts)} | "
                         f"{sum(t['classify'] for t in ts) / len(ts):.3f}s |")
    lines += ["", "| Model | Category | Turns | Mean TTFT | Mean total | Decode tok/s |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for t in turns:
        groups.setdefault((t["model"], t["category"]), []).append(t)
    for (model, cat), ts in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        ttft = [t["ttft"] for t in ts if t.get("ttft")]
        rates = [t["tps"] for t in ts if t.get("tps")]
        lines.append(
            f"| `{model}` | `{cat}` | {len(ts)} | "
            f"{(f'{sum(ttft) / len(ttft):.2f}s' if ttft else '—')} | "
            f"{sum(t['elapsed'] for t in ts) / len(ts):.2f}s | "
            f"{(f'{sum(rates) / len(rates):.1f}' if rates else '—')} |"
        )
    return "\n".join(lines)


def routes_markdown(turns: List[Dict[str, Any]]) -> str:
    if not turns:
        return "No routed turns yet — attach an image and ask something."
    cats = Counter(t["category"] for t in turns)
    models = Counter(t["model"] for t in turns)
    return "\n".join(
        ["## 📊 This session's routing", "", "| Category | Turns |", "| --- | ---: |"]
        + [f"| {CATEGORY_ICONS.get(c, '')} `{c}` | {n} |" for c, n in cats.most_common()]
        + ["", "| Model | Turns |", "| --- | ---: |"]
        + [f"| `{m}` | {n} |" for m, n in models.most_common()]
        + ["", session_telemetry(turns)]
    )
