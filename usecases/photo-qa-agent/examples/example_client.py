#!/usr/bin/env python3
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Route questions the way the chat UI does, from the command line.

Uses the app's own Layer 1 (src/layer1.py and src/category_router.py), so the
category and model printed here are the ones the UI would pick. Then sends the
question — and the image, if given — to that model through LiteLLM.

    pip install -r src/requirements.txt
    export LLM_BASE_URL=https://litellm.<base_domain_name>/v1 LLM_API_KEY=<key> VERIFY_SSL=false

    # Same image, three kinds of question -> three categories:
    python examples/example_client.py --image receipt.jpg \
        "Describe this photo" "Read the total on this receipt" "Where is the date? Give a box"

    # Compare the two encoders without generating answers:
    python examples/example_client.py --router qwen --classify-only "transcribe this form"

    # Check the deployed UI is up:
    python examples/example_client.py --health http://localhost:8084
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


class _File:
    """The shape of a Chainlit file element, for gateway.image_parts()."""

    def __init__(self, path: str) -> None:
        import mimetypes
        self.path, self.name = path, os.path.basename(path)
        self.mime = mimetypes.guess_type(path)[0] or ""


async def run(args: argparse.Namespace) -> int:
    import gateway  # noqa: E402 - needs the sys.path entry above
    import layer1
    import ui

    client = gateway.make_client()
    available = await gateway.list_models(client)
    if not available:
        print(f"Cannot list models at {gateway.config.LLM_BASE_URL} — check LLM_BASE_URL / LLM_API_KEY.")
        return 1
    parts, _ = gateway.image_parts([_File(args.image)]) if args.image else ([], [])

    for question in args.questions:
        decision = await layer1.classify(client, args.router, question)
        model, skipped = layer1.pick_backend(decision["category"], available)
        print(f"\n❓ {question}")
        print(f"   Layer 1  {layer1.ROUTERS[args.router]['layer1']}  "
              f"→ {decision['category']} (via {decision['via']}, {decision['latency']:.3f}s)")
        if decision.get("scores"):
            ranked = sorted(decision["scores"].items(), key=lambda kv: -kv[1])
            print("   scores   " + "  ".join(f"{c}={s:.3f}" for c, s in ranked))
        if decision["note"]:
            print(f"   note     {decision['note']}")
        print(f"   model    {model}" + (f"  (not served: {', '.join(skipped)})" if skipped else ""))
        if args.classify_only:
            continue
        if model in gateway.config.EMBED_BACKENDS:
            body, _ = await gateway.retrieval_turn(
                client, model, question, parts[0]["image_url"]["url"] if parts else None)
            print("   " + body.splitlines()[0])
            continue
        content = ([{"type": "text", "text": question}] + parts) if parts else question
        resp = await client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": content}],
            max_tokens=gateway.config.MAX_TOKENS, temperature=gateway.config.TEMPERATURE)
        print("   answer   " + (resp.choices[0].message.content or "").strip().replace("\n", "\n            "))
    print()
    print(ui.mapping_markdown(available))
    await client.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("questions", nargs="*", default=[
        "Describe what is happening in this photo",
        "Read the text on this receipt and give me the total",
        "Give me the bounding box of the forklift",
    ])
    ap.add_argument("--image", help="image file sent with every question")
    ap.add_argument("--router", choices=["bge", "qwen"], default=os.getenv("DEFAULT_ROUTER", "bge"))
    ap.add_argument("--classify-only", action="store_true", help="print the routing, skip answers")
    ap.add_argument("--health", metavar="URL", help="only check URL/health of a deployed UI")
    args = ap.parse_args()
    if args.health:
        with urllib.request.urlopen(args.health.rstrip("/") + "/health", timeout=10) as r:  # nosec B310
            print(r.status, r.read().decode())
        return 0
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
