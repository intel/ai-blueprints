# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Entry point: serve the Chainlit app (UI, websocket and /health) on HOST:PORT."""

import os
import secrets
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Chainlit fixes its app root (.chainlit/config.toml, chainlit.md, uploads) when
# chainlit.config is first imported, so these must be set before any import of it.
os.environ.setdefault("CHAINLIT_APP_ROOT", HERE)
os.environ["CHAINLIT_HOST"] = os.getenv("HOST", "0.0.0.0")  # nosec B104 - container
os.environ["CHAINLIT_PORT"] = os.getenv("PORT", "8084")

if os.getenv("UI_PASSWORD") and not os.getenv("CHAINLIT_AUTH_SECRET"):
    # Sign-in cookies are signed with this. A per-process secret works for one
    # replica but logs everyone out on restart — deploy.sh sets a stable one.
    print("[photo-qa] UI_PASSWORD is set but CHAINLIT_AUTH_SECRET is not; "
          "generating one for this process.", file=sys.stderr)
    os.environ["CHAINLIT_AUTH_SECRET"] = secrets.token_hex(32)

from chainlit.cli import run_chainlit  # noqa: E402

if __name__ == "__main__":
    os.chdir(HERE)
    run_chainlit(os.path.join(HERE, "app.py"))
