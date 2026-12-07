#!/usr/bin/env bash
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# deploy.sh — One-click deployer for the Photo-QA Agent use case
#
# Deploys the Photo-QA Agent onto Intel® Agent Toolkit (installed by Toolkit
# Manager release-1.2) using Helm. This use case deploys NO models: the app
# reaches its two Layer 1 encoders and the answering vision-language models by
# name through LiteLLM (Intel® Inference Toolkit). Every name must be registered
# in LiteLLM — see README.md, "Prerequisites".
#
# Prerequisites:
#   • Intel Agent Toolkit is installed with Toolkit Manager (see ../../docs/toolkit-manager-setup.md)
#   • kubectl is configured and pointing at your cluster (env/<env>/kubeconfig.yaml)
#   • helm is installed
#
# Usage:
#   ./deploy.sh
#   (Docker / local dev: docker compose up --build -d, or
#    ../../deploy-usecase.sh photo-qa-agent --mode docker)
#
# Environment variables (all optional — auto-discovered from the cluster or
# prompted; other defaults come from config/agent-config.env, the environment wins):
#   CLUSTER_URL           Toolkit Manager base_domain_name, e.g. solutions.ai (from eg-gateway)
#   LLM_API_KEY           LiteLLM key (aliases OPENAI_API_KEY, LITELLM_API_KEY,
#                         LITELLM_MASTER_KEY; default: litellm-master-key)
#   LLM_BASE_URL          Override LiteLLM URL (alias OPENAI_BASE_URL; default: in-cluster)
#   EMBEDDING_MODEL       bge encoder name in LiteLLM   (bge-base-en)
#   QWEN_EMBEDDING_MODEL  Qwen3 encoder name in LiteLLM (qwen3-embedding-0-6b)
#   DEFAULT_ROUTER        bge | qwen — Layer 1 a new chat starts on
#   CATEGORY_MODELS       CATEGORY=model|fallback;… (empty = built-in mapping)
#   VLM_BACKENDS          Chat models tried when none of a category's models is served
#   UI_PASSWORD           Chainlit sign-in password for UI_USERNAME (default user: demo).
#                         Auto-generated if unset (kept across redeploys).
#   UI_AUTH               "false" = deploy an open UI with no sign-in (lab networks only)
#   NAMESPACE             Kubernetes namespace (default: photo-qa-agent)
#   INGRESS_HOST          HTTPRoute hostname (default: photo-qa-agent.<CLUSTER_URL>)
#   PATCH_LITELLM_AUTHZ   true = add NAMESPACE to LiteLLM's AuthorizationPolicy directly
#   SKIP_BUILD            Set to "true" to skip building the image (use a pre-built one)
#   CONTAINER_TOOL        Override image builder: "nerdctl" or "docker" (auto-detected)
#   AGENT_IMAGE           Image ref (default: photo-qa-agent:latest)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHART_DIR="${SCRIPT_DIR}/helm-chart"
SRC_DIR="${SCRIPT_DIR}/src"
CONFIG_FILE="${SCRIPT_DIR}/config/agent-config.env"

AGENT_IMAGE="${AGENT_IMAGE:-photo-qa-agent:latest}"
RELEASE_NAME="photo-qa-agent"

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info()    { echo -e "${CYAN}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
die()     { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

# shellcheck source=scripts/toolkit-manager-lib.sh
source "${SCRIPT_DIR}/../../scripts/toolkit-manager-lib.sh"

# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------
for cmd in kubectl helm; do
  command -v "$cmd" &>/dev/null || die "Required tool '${cmd}' not found. Install it and re-run."
done

# ---------------------------------------------------------------------------
# Build the image into containerd's k8s.io namespace (nerdctl) so the kubelet
# uses it with pullPolicy: IfNotPresent. Skip with SKIP_BUILD=true + AGENT_IMAGE.
# ---------------------------------------------------------------------------
build_images() {
  if [[ "${SKIP_BUILD:-false}" == "true" ]]; then
    info "SKIP_BUILD=true — skipping image build."
    return
  fi

  local tool="${CONTAINER_TOOL:-}"
  if [[ -z "${tool}" ]]; then
    if command -v nerdctl &>/dev/null; then
      tool="nerdctl"
    elif command -v docker &>/dev/null; then
      tool="docker"
      warn "nerdctl not found; using docker. On a containerd-backed cluster the"
      warn "kubelet may not see docker-built images — push to a registry and set"
      warn "AGENT_IMAGE + SKIP_BUILD=true if the pod stays in ImagePullBackOff."
    else
      die "No container builder found. Install nerdctl (or docker), or set SKIP_BUILD=true."
    fi
  fi

  local build_cmd=("${tool}")
  local ns_args=()
  if [[ "${tool}" == "nerdctl" ]]; then
    ns_args=(--namespace k8s.io)
    [[ "$(id -u)" -ne 0 ]] && build_cmd=(sudo nerdctl)
    # Install/start buildkitd + pre-stage base images if needed.
    CONTAINER_TOOL="${tool}" "${SCRIPT_DIR}/../../scripts/ensure-image-builder.sh" "${SRC_DIR}/Dockerfile"
  fi

  local proxy_args=(
    --build-arg "http_proxy=${http_proxy:-}"
    --build-arg "https_proxy=${https_proxy:-}"
    --build-arg "no_proxy=${no_proxy:-}"
    --build-arg "HTTP_PROXY=${HTTP_PROXY:-${http_proxy:-}}"
    --build-arg "HTTPS_PROXY=${HTTPS_PROXY:-${https_proxy:-}}"
    --build-arg "NO_PROXY=${NO_PROXY:-${no_proxy:-}}"
  )

  info "Building agent image '${AGENT_IMAGE}' with ${build_cmd[*]}..."
  "${build_cmd[@]}" "${ns_args[@]}" build "${proxy_args[@]}" \
    -t "${AGENT_IMAGE}" -f "${SRC_DIR}/Dockerfile" "${SRC_DIR}"
  success "Built image: ${AGENT_IMAGE}"
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
prompt_if_empty() {
  local var_name="$1" prompt_text="$2" default="${3:-}"
  if [[ -z "${!var_name:-}" ]]; then
    if [[ -n "$default" ]]; then
      read -rp "  ${prompt_text} [${default}]: " input
      input="${input:-$default}"
    else
      read -rp "  ${prompt_text}: " input
    fi
    printf -v "$var_name" '%s' "$input"
  fi
}

prompt_secret_if_empty() {
  local var_name="$1" prompt_text="$2"
  if [[ -z "${!var_name:-}" ]]; then
    read -rsp "  ${prompt_text}: " input; echo ""
    printf -v "$var_name" '%s' "$input"
  fi
}

# Escape a value for `helm --set-string`: helm treats unescaped commas as list
# separators, so comma-bearing values (backend lists, NO_PROXY) need escaping.
helm_escape() {
  local v="$1"
  v="${v//\\/\\\\}"
  v="${v//,/\\,}"
  printf '%s' "$v"
}

random_hex() {
  openssl rand -hex "$1" 2>/dev/null || python3 -c "import secrets; print(secrets.token_hex($1))"
}

# Read config/agent-config.env as *defaults* — a value already in the environment
# always wins (sourcing would let the committed empty keys clobber the caller).
load_env_file() {
  [[ -f "$CONFIG_FILE" ]] || return 0
  info "Loading defaults from ${CONFIG_FILE} (environment values take precedence)..."
  local line key value
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ "$line" =~ ^[[:space:]]*(#|$) ]] && continue
    [[ "$line" == *=* ]] || continue
    key="${line%%=*}"; value="${line#*=}"
    key="${key//[[:space:]]/}"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    if [[ "$value" == \"*\" || "$value" == \'*\' ]]; then
      value="${value:1:${#value}-2}"
    fi
    if [[ -z "${!key:-}" ]]; then
      printf -v "$key" '%s' "$value"
    fi
  done < "$CONFIG_FILE"
}

# Value of one key of this release's Secret (empty if absent), so a redeploy
# keeps the sign-in password and cookie secret instead of rotating them.
release_secret_value() {
  kubectl get secret "${RELEASE_NAME}-secret" -n "${NAMESPACE}" \
    -o jsonpath="{.data.$1}" 2>/dev/null | base64 -d 2>/dev/null || true
}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "  Photo-QA Agent — Deployment"
echo "============================================================"
echo ""

# Accept the dispatcher's OPENAI_* names as aliases (before the config file
# fills in its in-cluster default).
LLM_BASE_URL="${LLM_BASE_URL:-${OPENAI_BASE_URL:-}}"
LLM_API_KEY="${LLM_API_KEY:-${OPENAI_API_KEY:-${LITELLM_API_KEY:-${LITELLM_MASTER_KEY:-}}}}"

load_env_file

tm_discover_base_domain
OPENAI_API_KEY="${LLM_API_KEY}"
tm_discover_litellm_key
LLM_API_KEY="${OPENAI_API_KEY}"

prompt_if_empty CLUSTER_URL \
  "Toolkit Manager base_domain_name (e.g. solutions.ai)"
[[ -n "${CLUSTER_URL}" ]] || die "CLUSTER_URL (Toolkit Manager base_domain_name) is required."

prompt_secret_if_empty LLM_API_KEY \
  "LiteLLM API key (LLM_API_KEY)"
[[ -n "${LLM_API_KEY:-}" ]] || die "LLM_API_KEY is required."

NAMESPACE="${NAMESPACE:-photo-qa-agent}"
INGRESS_HOST="${INGRESS_HOST:-photo-qa-agent.${CLUSTER_URL}}"
LLM_BASE_URL="${LLM_BASE_URL:-${TM_LITELLM_URL}}"

# Optional — never prompted.
VERIFY_SSL="${VERIFY_SSL:-true}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-900}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-bge-base-en}"
QWEN_EMBEDDING_MODEL="${QWEN_EMBEDDING_MODEL:-qwen3-embedding-0-6b}"
DEFAULT_ROUTER="${DEFAULT_ROUTER:-bge}"
EMBED_THRESHOLD="${EMBED_THRESHOLD:-0.5}"
QWEN_EMBED_THRESHOLD="${QWEN_EMBED_THRESHOLD:-0.5}"
QWEN_EMBED_QUERY_PREFIX="${QWEN_EMBED_QUERY_PREFIX:-}"
CLASSIFIER_TIMEOUT="${CLASSIFIER_TIMEOUT:-10}"
EMBED_FIT_TIMEOUT="${EMBED_FIT_TIMEOUT:-120}"
CATEGORY_MODELS="${CATEGORY_MODELS:-}"
VLM_BACKENDS="${VLM_BACKENDS:-qwen3-vl-2b,internvl3-2b}"
EMBED_BACKENDS="${EMBED_BACKENDS:-qwen3-vl-embedding-2b}"
MAX_TOKENS="${MAX_TOKENS:-512}"
TEMPERATURE="${TEMPERATURE:-0.2}"
IMAGE_MAX_PX="${IMAGE_MAX_PX:-1024}"
KEEP_IMAGE_TURNS="${KEEP_IMAGE_TURNS:-1}"
MAX_HISTORY_MESSAGES="${MAX_HISTORY_MESSAGES:-12}"
VLLM_METRICS_URLS="${VLLM_METRICS_URLS:-}"
MACHINE_SPECS="${MACHINE_SPECS:-}"
UI_USERNAME="${UI_USERNAME:-demo}"
UI_PASSWORD="${UI_PASSWORD:-}"
UI_AUTH="${UI_AUTH:-true}"
CHAINLIT_AUTH_SECRET="${CHAINLIT_AUTH_SECRET:-}"
NO_PROXY="${NO_PROXY:-localhost,127.0.0.1,.svc,.svc.cluster.local,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16}"

# The route opts out of the gateway's LiteLLM-key check (browsers can't send
# one), so the Chainlit sign-in is the only thing between the gateway and
# LiteLLM capacity. Keep it on unless explicitly disabled.
UI_PASSWORD_GENERATED=false
if [[ "${UI_AUTH}" == "false" ]]; then
  UI_PASSWORD=""
  warn "UI_AUTH=false — the UI will be open to anyone who can reach https://${INGRESS_HOST}."
else
  [[ -n "${UI_PASSWORD}" ]] || UI_PASSWORD="$(release_secret_value UI_PASSWORD)"
  if [[ -z "${UI_PASSWORD}" ]]; then
    UI_PASSWORD="$(random_hex 12)"
    UI_PASSWORD_GENERATED=true
  fi
  # Reuse the release's cookie secret so a redeploy does not sign everyone out.
  [[ -n "${CHAINLIT_AUTH_SECRET}" ]] || CHAINLIT_AUTH_SECRET="$(release_secret_value CHAINLIT_AUTH_SECRET)"
  [[ -n "${CHAINLIT_AUTH_SECRET}" ]] || CHAINLIT_AUTH_SECRET="$(random_hex 32)"
fi

echo ""
info "Deployment configuration:"
echo "  NAMESPACE          = ${NAMESPACE}"
echo "  INGRESS_HOST       = ${INGRESS_HOST}"
echo "  LLM_BASE_URL       = ${LLM_BASE_URL}"
echo "  Layer 1 encoders   = ${EMBEDDING_MODEL}, ${QWEN_EMBEDDING_MODEL} (default: ${DEFAULT_ROUTER})"
echo "  CATEGORY_MODELS    = ${CATEGORY_MODELS:-(built-in mapping)}"
echo "  UI sign-in         = $([[ -n "${UI_PASSWORD}" ]] && echo "required (user ${UI_USERNAME})" || echo 'open')"
echo ""

# ---------------------------------------------------------------------------
# Build image
# ---------------------------------------------------------------------------
build_images

# ---------------------------------------------------------------------------
# Namespace (PSS restricted + Istio ambient) and LiteLLM access
# ---------------------------------------------------------------------------
# TLS is terminated at the platform gateway — no per-app certificate needed.
tm_prepare_namespace "${NAMESPACE}"
tm_check_litellm_access "${NAMESPACE}"

# ---------------------------------------------------------------------------
# Helm deploy
# ---------------------------------------------------------------------------
# Split "repo:tag" into repository + tag so the chart image matches what we built.
AGENT_IMAGE_REPO="${AGENT_IMAGE%:*}"; AGENT_IMAGE_TAG="${AGENT_IMAGE##*:}"
[[ "${AGENT_IMAGE}" == *:* ]] || AGENT_IMAGE_TAG="latest"

HELM_ARGS=(
  upgrade --install "${RELEASE_NAME}" "${CHART_DIR}"
  --namespace "${NAMESPACE}"
  --set "agent.image.repository=${AGENT_IMAGE_REPO}"
  --set "agent.image.tag=${AGENT_IMAGE_TAG}"
  --set-string "agent.llm.baseUrl=$(helm_escape "${LLM_BASE_URL}")"
  --set-string "agent.llm.apiKey=$(helm_escape "${LLM_API_KEY}")"
  --set "agent.llm.verifySsl=${VERIFY_SSL}"
  --set "agent.llm.requestTimeout=${REQUEST_TIMEOUT}"
  --set-string "agent.router.default=${DEFAULT_ROUTER}"
  --set-string "agent.router.bgeModel=$(helm_escape "${EMBEDDING_MODEL}")"
  --set-string "agent.router.qwenModel=$(helm_escape "${QWEN_EMBEDDING_MODEL}")"
  --set "agent.router.bgeThreshold=${EMBED_THRESHOLD}"
  --set "agent.router.qwenThreshold=${QWEN_EMBED_THRESHOLD}"
  --set-string "agent.router.qwenQueryPrefix=$(helm_escape "${QWEN_EMBED_QUERY_PREFIX}")"
  --set "agent.router.classifierTimeout=${CLASSIFIER_TIMEOUT}"
  --set "agent.router.fitTimeout=${EMBED_FIT_TIMEOUT}"
  --set-string "agent.categoryModels=$(helm_escape "${CATEGORY_MODELS}")"
  --set-string "agent.vlmBackends=$(helm_escape "${VLM_BACKENDS}")"
  --set-string "agent.embedBackends=$(helm_escape "${EMBED_BACKENDS}")"
  --set "agent.generation.maxTokens=${MAX_TOKENS}"
  --set "agent.generation.temperature=${TEMPERATURE}"
  --set "agent.generation.imageMaxPx=${IMAGE_MAX_PX}"
  --set "agent.generation.keepImageTurns=${KEEP_IMAGE_TURNS}"
  --set "agent.generation.maxHistoryMessages=${MAX_HISTORY_MESSAGES}"
  --set-string "agent.telemetry.vllmMetricsUrls=$(helm_escape "${VLLM_METRICS_URLS}")"
  --set-string "agent.telemetry.machineSpecs=$(helm_escape "${MACHINE_SPECS}")"
  --set-string "agent.ui.username=$(helm_escape "${UI_USERNAME}")"
  --set-string "agent.ui.password=$(helm_escape "${UI_PASSWORD}")"
  --set-string "agent.ui.authSecret=${CHAINLIT_AUTH_SECRET}"
  --set-string "agent.noProxy=$(helm_escape "${NO_PROXY}")"
  --set "httpRoute.enabled=true"
  --set "httpRoute.host=${INGRESS_HOST}"
  --wait
  --timeout 5m
)

info "Deploying Photo-QA Agent via Helm..."
helm "${HELM_ARGS[@]}"

# ---------------------------------------------------------------------------
# Post-deploy summary
# ---------------------------------------------------------------------------
success "Photo-QA Agent deployed — namespace: ${NAMESPACE}"
echo ""
info "Access the Photo-QA Agent:"
info "  https://${INGRESS_HOST}   (health: /health)"
if [[ -n "${UI_PASSWORD}" ]]; then
  info "  Sign in as '${UI_USERNAME}'$([[ "${UI_PASSWORD_GENERATED}" == "true" ]] && echo ' with the generated password'):"
  info "  ${UI_PASSWORD}"
  info "  (later: kubectl get secret ${RELEASE_NAME}-secret -n ${NAMESPACE} -o jsonpath='{.data.UI_PASSWORD}' | base64 -d)"
fi
tm_print_gateway_hint "${INGRESS_HOST}"
info "  (or locally: kubectl port-forward -n ${NAMESPACE} svc/${RELEASE_NAME} 8084:8084 → http://localhost:8084)"
echo ""
