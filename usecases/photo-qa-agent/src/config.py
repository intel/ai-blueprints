# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the Photo-QA Agent — every value is an env var.

The app deploys no models. It reaches every model — the two Layer 1
classifiers and the answering backends — by name through one OpenAI-compatible
endpoint: LiteLLM from Intel® Inference Toolkit (installed by Toolkit Manager)
by default.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple


def _env(*names: str, default: str = "") -> str:
    """First non-empty value among `names`, so legacy names keep working."""
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# ------------------------------------------------------------------- LiteLLM

# OPENAI_* are the names the blueprints dispatcher exports; GATEWAY_URL /
# LITELLM_API_KEY are the names the original stack demo used.
LLM_BASE_URL = _env(
    "LLM_BASE_URL", "OPENAI_BASE_URL", "GATEWAY_URL",
    default="http://litellm.litellm.svc.cluster.local:4000/v1",
).rstrip("/")
LLM_API_KEY = _env(
    "LLM_API_KEY", "OPENAI_API_KEY", "LITELLM_API_KEY", "LITELLM_MASTER_KEY", default="none"
)
# On by default. The platform gateway (eg-gateway) serves a self-signed wildcard
# certificate unless one is configured, so set false when LLM_BASE_URL is
# https://litellm.<base_domain_name>/v1 on a trusted network.
VERIFY_SSL = _flag("VERIFY_SSL", "true")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "900"))  # CPU vision is slow

# ------------------------------------------------------------------- layer 1

# Two embedding classifiers to choose between; both match the question against
# the same per-category example utterances, so switching isolates the encoder.
# bge-base-en is the Intel Inference Toolkit catalog name for BAAI/bge-base-en-v1.5.
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", default="bge-base-en")
QWEN_EMBEDDING_MODEL = _env("QWEN_EMBEDDING_MODEL", default="qwen3-embedding-0-6b")
DEFAULT_ROUTER = os.getenv("DEFAULT_ROUTER", "bge").strip().lower()
if DEFAULT_ROUTER not in ("bge", "qwen"):
    DEFAULT_ROUTER = "bge"

CLASSIFIER_TIMEOUT = float(os.getenv("CLASSIFIER_TIMEOUT", "10"))  # per question
EMBED_FIT_TIMEOUT = float(os.getenv("EMBED_FIT_TIMEOUT", "120"))   # example corpus, once
# Cosine floor under which a match counts as no signal (-> keyword fallback).
# Encoders spread scores differently, so each has its own; tune them with the
# Similarity row of the router card.
EMBED_THRESHOLD = float(os.getenv("EMBED_THRESHOLD", "0.5"))
QWEN_EMBED_THRESHOLD = float(os.getenv("QWEN_EMBED_THRESHOLD", "0.5"))
# Prepended to the question (not the examples) before Qwen3-Embedding encodes
# it, e.g. "Instruct: Classify the request\nQuery: ". Empty = symmetric matching.
QWEN_EMBED_QUERY_PREFIX = os.getenv("QWEN_EMBED_QUERY_PREFIX", "").replace("\\n", "\n")

# ------------------------------------------------------------------- layer 2

_DEFAULT_CATEGORY_MODELS = (
    "SCENE_UNDERSTANDING=qwen3-vl-2b;"
    "OCR=internvl3-2b;"
    "GROUNDING=qwen3-vl-2b;"
    "RETRIEVAL=qwen3-vl-embedding-2b|qwen3-vl-2b;"
    "GENERAL=qwen3-vl-2b"
)


def _parse_category_models(raw: str) -> Dict[str, List[str]]:
    """`CAT=model|fallback;CAT=model` -> {CAT: [model, fallback]}."""
    out: Dict[str, List[str]] = {}
    for item in re.split(r"[;,\n]", raw):
        if "=" not in item:
            continue
        cat, models = item.split("=", 1)
        cat = cat.strip().upper().replace(" ", "_").replace("-", "_")
        out[cat] = [m.strip() for m in models.split("|") if m.strip()]
    return out


# The category alone picks the model: no bandit sits between label and backend.
# `|` lists fallbacks — the first one LiteLLM serves is used.
CATEGORY_MODELS = _parse_category_models(_DEFAULT_CATEGORY_MODELS)
CATEGORY_MODELS.update(_parse_category_models(os.getenv("CATEGORY_MODELS", "")))

# Chat backends, tried in order when none of a category's models is served.
VLM_BACKENDS = [
    m.strip()
    for m in os.getenv(
        "VLM_BACKENDS", "qwen3-vl-2b,internvl3-2b"
    ).split(",")
    if m.strip()
]
# Models answered through /v1/embeddings instead of chat, i.e. retrieval.
EMBED_BACKENDS = {
    m.strip() for m in os.getenv("EMBED_BACKENDS", "qwen3-vl-embedding-2b").split(",")
    if m.strip()
}

# ---------------------------------------------------------------- generation

MAX_TOKENS = int(os.getenv("MAX_TOKENS", "512"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
IMAGE_MAX_PX = int(os.getenv("IMAGE_MAX_PX", "1024"))  # CPU prefill scales with pixels
KEEP_IMAGE_TURNS = int(os.getenv("KEEP_IMAGE_TURNS", "1"))
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))

# ------------------------------------------------------------------ telemetry


def _parse_metric_urls(raw: str) -> List[Tuple[str, str]]:
    """`name=http://host:port/metrics,…` -> [(name, url)]; /metrics is optional."""
    out = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        name, url = item.split("=", 1) if re.match(r"^[\w.-]+=", item) else ("", item)
        url = url if url.rstrip("/").endswith("/metrics") else url.rstrip("/") + "/metrics"
        out.append((name or url.split("//")[-1].split("/")[0], url))
    return out


VLLM_METRICS_URLS = _parse_metric_urls(os.getenv("VLLM_METRICS_URLS", ""))
METRICS_NAMESPACES = [n.strip() for n in os.getenv("METRICS_NAMESPACES", "").split(",") if n.strip()]
# auto = use kubectl (pod and node telemetry) when it is on PATH.
KUBECTL_TELEMETRY = os.getenv("KUBECTL_TELEMETRY", "auto").strip().lower()
# Free text shown as the machine description instead of auto-detection.
MACHINE_SPECS = os.getenv("MACHINE_SPECS", "").strip()

# ---------------------------------------------------------------- web server

HOST = os.getenv("HOST", "0.0.0.0")  # nosec B104 - container listens on all interfaces
PORT = int(os.getenv("PORT", "8084"))
# Empty = no sign-in. When set, the UI asks for UI_USERNAME / UI_PASSWORD.
UI_USERNAME = os.getenv("UI_USERNAME", "demo").strip() or "demo"
UI_PASSWORD = os.getenv("UI_PASSWORD", "")
