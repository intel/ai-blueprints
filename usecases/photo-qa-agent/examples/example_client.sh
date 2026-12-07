#!/usr/bin/env bash
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# example_client.sh — check the Photo-QA Agent and its models.
#
# Usage:
#   LLM_BASE_URL=https://litellm.<base_domain_name>/v1 LLM_API_KEY=<key> \
#     ./example_client.sh [UI_URL]
#
# UI_URL: https://photo-qa-agent.<base_domain_name> (Kubernetes) or
# http://localhost:8084 (Docker / port-forward, the default). Pass
# CURL_INSECURE=1 for the platform gateway's self-signed certificate.
# =============================================================================
set -euo pipefail

UI_URL="${1:-http://localhost:8084}"
LLM_BASE_URL="${LLM_BASE_URL:?set LLM_BASE_URL to the LiteLLM /v1 endpoint}"
LLM_API_KEY="${LLM_API_KEY:?set LLM_API_KEY to a LiteLLM key}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-bge-base-en}"
QWEN_EMBEDDING_MODEL="${QWEN_EMBEDDING_MODEL:-qwen3-embedding-0-6b}"

CURL=(curl -sS -H "Authorization: Bearer ${LLM_API_KEY}")
UI_CURL=(curl -sS)
if [[ "${CURL_INSECURE:-0}" == 1 ]]; then CURL+=(-k); UI_CURL+=(-k); fi

echo "=== 1. UI health (${UI_URL}/health) ==="
"${UI_CURL[@]}" "${UI_URL}/health"
echo; echo

echo "=== 2. Models the routing needs, as registered in LiteLLM ==="
registered="$("${CURL[@]}" "${LLM_BASE_URL}/models")"
for m in "${EMBEDDING_MODEL}" "${QWEN_EMBEDDING_MODEL}" \
         qwen3-vl-2b internvl3-2b qwen3-vl-embedding-2b; do
    if grep -qF "\"${m}\"" <<<"${registered}"; then echo "  🟢 ${m}"; else echo "  🔴 ${m}  (not registered)"; fi
done
echo

echo "=== 3. One Layer 1 call per encoder (what each turn costs) ==="
for m in "${EMBEDDING_MODEL}" "${QWEN_EMBEDDING_MODEL}"; do
    "${CURL[@]}" -o /dev/null -w "  ${m}: HTTP %{http_code} in %{time_total}s\n" \
        "${LLM_BASE_URL}/embeddings" -H 'Content-Type: application/json' \
        -d "{\"model\": \"${m}\", \"input\": \"Read the text on this receipt and give me the total\"}"
done
echo

echo "=== 4. The OCR backend answering a text-only question ==="
"${CURL[@]}" "${LLM_BASE_URL}/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model": "internvl3-2b", "max_tokens": 32,
         "messages": [{"role": "user", "content": "In one sentence, what is OCR?"}]}' \
    | python3 -c 'import json,sys; print("  " + json.load(sys.stdin)["choices"][0]["message"]["content"].strip())'
