# Photo-QA Agent

**Photo question answering on Intel® Xeon® CPUs, with each question routed to the vision model that fits it.**

> **Demonstration sample, not a product.** See the repository
> [Known limitations](../../README.md#known-limitations) before exposing it
> beyond a lab network.

**What this demonstrates:** model routing for multimodal requests on Intel® Agent
Toolkit. Each question is classified by what kind of image question it is and sent to
the vision-language model best suited to it, with every model behind the one LiteLLM
endpoint, served by vLLM through the toolkit's AI gateway.

The Photo-QA Agent is a chat assistant (Chainlit UI) for question answering over
images. Upload a photo and ask about it:

- *"What is happening in this picture?"* — describe the scene, count or list objects
- *"Read the total on this receipt"* — read and extract text (OCR)
- *"Where is the forklift? Give me its bounding box"* — locate objects with coordinates
- *"Embed this image for our search index"* — produce a retrieval embedding
- follow-up and general questions, in the same conversation

No single small model is best at all of these. So before answering, the agent works out
what *kind* of question was asked and hands it to the model that fits: ask *"describe
this"* and then *"read the text on it"* about the same photo, and two different models
answer.

The blueprint itself **deploys no models**: the vision-language and embedding models
are served by Intel® Inference Toolkit (one catalog model plus the `model-manager`
commands in [Serve the vision models](#serve-the-vision-models)), and the app reaches
them by name through **LiteLLM**, which Toolkit Manager installs as part of Intel® Agent
Toolkit.

## Table of Contents

1. [Overview](#1-overview)
2. [Prerequisites](#2-prerequisites)
3. [Quick Start](#3-quick-start)
4. [Configuration](#4-configuration)
5. [Interfaces](#5-interfaces)
6. [Running the Examples](#6-running-the-examples)
7. [Local Development](#7-local-development)
8. [Troubleshooting](#8-troubleshooting)
9. [What this deploys](#9-what-this-deploys)

---

## 1. Overview

### How the agent picks a model

```
   https://photo-qa-agent.<base_domain_name>
                   │  eg-gateway (Envoy, TLS) → HTTPRoute
                   ▼
                          ┌───────────────────────────────────────────┐
   question + image       │  Photo-QA Agent (Chainlit UI)             │
  ──────────────────────► │  namespace photo-qa-agent (ambient mesh)  │
                          │                                           │
                          │  Layer 1 — label the latest question only │
                          │    📐 bge-base-en (BAAI/bge-base-en-v1.5) │
                          │    🧬 qwen3-embedding-0-6b (optional)     │
                          │    embed it, take the nearest of ~46      │
                          │    example requests across 5 categories   │
                          │                     │                     │
                          │  Layer 2 — category → model (fixed map)   │
                          └─────────────────────┼─────────────────────┘
                                                │  LiteLLM (litellm.litellm.svc:4000)
     ┌──────────────────────┬───────────────────┼──────────────────┬──────────────────┐
     ▼                      ▼                   ▼                  ▼                  ▼
 SCENE_UNDERSTANDING       OCR              GROUNDING          RETRIEVAL           GENERAL
    qwen3-vl-2b         internvl3-2b       qwen3-vl-2b    qwen3-vl-embedding-2b    qwen3-vl-2b
                                                         (→ qwen3-vl-2b if absent)
```

Each reply opens with a **router card** — which classifier ran, the category, the
similarity score of every category, the model chosen and how long the decision took —
and the answer streams underneath it, followed by its timings and the host's CPU and
memory use during the turn.

**Why classify in the app instead of in the model gateway?** Classifying in the app
keeps every decision visible (the router card's category, per-category scores and
latency), lets you switch encoders per chat to compare them, keeps the per-category
fallback chain (`CATEGORY_MODELS`), and needs no router configuration on the
platform. Only the current question is classified, so a follow-up of a different kind
goes to a different model. The classifier is a small nearest-example module,
`src/category_router.py`. See [docs/implementation.md](docs/implementation.md).

**Choosing the classifier.** Both classifiers match the question against the same
example requests; they differ only in the encoder, so switching between them (⚙ or
`router bge|qwen`) is a clean comparison. bge is a 110M-parameter English encoder and
the cheaper of the two; Qwen3-Embedding-0.6B is larger and multilingual. Ask the same
question on each and compare the router card's Similarity row and decision latency.

---

## 2. Prerequisites

The following Intel® Agent Toolkit components must be running **before** deploying this
use case. See the [Toolkit Manager setup guide](../../docs/toolkit-manager-setup.md).

| Component | Namespace | Switch (`env/<env>/config.agent-toolkit.yaml`) |
|---|---|---|
| Kubernetes, Istio, Envoy Gateway | — / `envoy-gateway-system` | installed by `./es_auto_installer.sh install agent-toolkit` |
| LiteLLM | `litellm` | always installed by Intel® Inference Toolkit |
| Embedding model `bge-base-en` (Layer 1, default) | — | add `"bge-base-en"` to `llm_services_autodeploy_models` |
| Vision-language / other encoder models | — | see the table below |
| LiteLLM access from this namespace | — | add `photo-qa-agent` to `litellm_allowed_namespaces` |

Redis, Agent Sandbox, KubeRay and Langfuse are **not** used by this blueprint.

The app addresses every model **by its LiteLLM model name**. The defaults are the
names the commands below create:

| Role | LiteLLM name (default) | Source model | Served by |
|---|---|---|---|
| Layer 1 encoder (default) | `bge-base-en` | `BAAI/bge-base-en-v1.5` | Inference Toolkit catalog — `llm_services_autodeploy_models` |
| Scene, grounding, general, retrieval | `qwen3-vl-2b` | `Qwen/Qwen3-VL-2B-Instruct` | `model-manager` (below) |
| OCR | `internvl3-2b` | `OpenGVLab/InternVL3-2B-Instruct` | `model-manager` (below) |
| Layer 1 encoder *(optional)* | `qwen3-embedding-0-6b` | `Qwen/Qwen3-Embedding-0.6B` | `model-manager` — see [docs/deployment.md](docs/deployment.md#optional-the-second-layer-1-encoder) |
| Retrieval embeddings *(optional)* | `qwen3-vl-embedding-2b` | `Qwen/Qwen3-VL-Embedding-2B` | not covered here; without it `RETRIEVAL` is answered by `qwen3-vl-2b` |

A missing model is not fatal: the welcome card marks it 🔴, a category whose model is
absent falls back to the next one served, and a missing encoder only disables its own
classifier. `bge-base-en` plus `qwen3-vl-2b` is enough to start.

### Serve the vision models

The vision-language models are not in the Inference Toolkit catalog, so deploy them by
Hugging Face id with Toolkit Manager's `model-manager`, which also registers them in
LiteLLM. From your enterprise-ai-solutions checkout:

```bash
# Scene / grounding / general (required)
ES_ENV=local ./model-manager deploy --id Qwen/Qwen3-VL-2B-Instruct --name qwen3-vl-2b \
  --category vlm --arg "--max-model-len=16384" --env VLLM_CPU_SGL_KERNEL=0 \
  --wait --wait-timeout 1800

# OCR (recommended; without it OCR questions go to qwen3-vl-2b)
ES_ENV=local ./model-manager deploy --id OpenGVLab/InternVL3-2B-Instruct --name internvl3-2b \
  --category vlm --arg "--max-model-len=16384" --arg "--trust-remote-code" \
  --env VLLM_CPU_SGL_KERNEL=0 --wait --wait-timeout 1800
```

The extra flags:

- `--env VLLM_CPU_SGL_KERNEL=0` — runs the vision models without vLLM's AMX SGL kernel,
  as the model catalog does for its own vision-capable model.
- `--max-model-len=16384` — a context length that fits the CPU KV cache of the `vlm`
  category.
- `--trust-remote-code` — InternVL3 ships custom model code.

Each `vlm` deployment requests 16 cores and 48 Gi by default (the `vlm` category in the
model catalog); pass `--cpu` / `--memory` to fit a smaller node. Model pods need a CPU
with Intel® AMX. Check with `kubectl get llminferenceservice -n llm-inference` and
wait until `READY` is `True`. More in [docs/deployment.md](docs/deployment.md).

Registered your models under different names? Remap them with `EMBEDDING_MODEL`,
`QWEN_EMBEDDING_MODEL`, `CATEGORY_MODELS` and `VLM_BACKENDS` (see
[Configuration](#4-configuration)).

You also need:

- `kubectl` + `helm` with access to the cluster (`env/<env>/kubeconfig.yaml` in your
  Toolkit Manager checkout), and `nerdctl` (or `docker`) to build the image — or a
  pre-built image and `SKIP_BUILD=true`.
- **Docker mode only:** Docker Engine + Docker Compose v2.

Verify the prerequisites:

```bash
./es_auto_installer.sh validate agent-toolkit     # from the enterprise-ai-solutions checkout
kubectl get pods -n litellm
kubectl get pods,gateway -n envoy-gateway-system
```

---

## 3. Quick Start

### Option A — Kubernetes (Cluster)

```bash
# From the repo root
cp config.env config.local.env          # optional: CLUSTER_URL, OPENAI_API_KEY, model remaps
set -a && source config.local.env && set +a
./deploy-usecase.sh photo-qa-agent
```

Or using the use case's own deploy script:

```bash
cd usecases/photo-qa-agent
./deploy.sh
```

**What the deploy does:**
1. Builds the image (into the containerd `k8s.io` namespace via `nerdctl`)
2. Creates the `photo-qa-agent` namespace and labels it
   `istio.io/dataplane-mode=ambient` + Pod Security `restricted`; warns if it is
   not in `litellm_allowed_namespaces` (opt-in `PATCH_LITELLM_AUTHZ=true` patches
   the `litellm-ingress` policy directly as a stop-gap)
3. Auto-discovers `CLUSTER_URL` (from `eg-gateway`) and the LiteLLM key
   (`litellm/litellm-master-key`; a virtual key is recommended — set
   `LLM_API_KEY`/`OPENAI_API_KEY`)
4. Generates a sign-in password for the UI (user `demo`) unless `UI_PASSWORD` is set,
   and keeps it across redeploys
5. Exposes the UI via an HTTPRoute on `eg-gateway` with a 900 s request timeout (TLS is
   terminated at the gateway — no TLS secret needed)
6. Runs `helm upgrade --install photo-qa-agent` and prints the URL and password

**Expected output:**
```
[OK]    Photo-QA Agent deployed — namespace: photo-qa-agent

[INFO]  Access the Photo-QA Agent:
[INFO]    https://photo-qa-agent.solutions.ai   (health: /health)
[INFO]    Sign in as 'demo' with the generated password:
[INFO]    3f9c…
```

To use the external URL, add `<eg-gateway-ip> photo-qa-agent.<base_domain_name>`
to `/etc/hosts` and trust `env/local/logs/ai-solutions-ca.crt` — see
[toolkit-manager-setup.md](../../docs/toolkit-manager-setup.md#3-reach-the-gateway-hostnames--ca).
The route ships an empty SecurityPolicy (`httpRoute.bypassGatewayAuth: true`) so the
gateway does not demand a LiteLLM key from the browser; the Chainlit sign-in protects
the UI instead.

Or locally:

```bash
kubectl port-forward -n photo-qa-agent svc/photo-qa-agent 8084:8084
#   → http://localhost:8084
```

### Option B — Docker Compose (Local Dev)

```bash
export LITELLM_URL=https://litellm.<base_domain_name>/v1   # LiteLLM through eg-gateway
export LITELLM_API_KEY=<litellm-key>

cd usecases/photo-qa-agent
# in config/agent-config.env: VERIFY_SSL=false (the gateway's certificate is
# self-signed by default), and UI_PASSWORD=<password> to require sign-in
docker compose up --build -d
# or, from the repo root:  ./deploy-usecase.sh photo-qa-agent --mode docker
#   → http://localhost:8084
```

The `litellm.<base_domain_name>` host must resolve to the `eg-gateway` IP from the
Docker host (e.g. via `/etc/hosts`). In Docker mode `VERIFY_SSL`, `UI_PASSWORD` and
`CHAINLIT_AUTH_SECRET` are read only from `config/agent-config.env`; the UI is open
unless `UI_PASSWORD` is set there. That file is committed — keep a password you put
in it out of your commits.

Then open the UI, attach an image (📎), and ask about it; follow-up questions keep
using it. Type `help` for the command list. No sample images are shipped.

---

## 4. Configuration

All settings are environment variables (Docker: `config/agent-config.env`; Kubernetes:
ConfigMap + Secret rendered from `helm-chart/values.yaml`, with `deploy.sh` also reading
`config/agent-config.env` as defaults). Secrets never go in the ConfigMap.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_BASE_URL` | `http://litellm.litellm.svc.cluster.local:4000/v1` | LiteLLM `/v1` endpoint (alias `OPENAI_BASE_URL`) |
| `LLM_API_KEY` | discovered (`litellm-master-key`) | LiteLLM key **(required)** (alias `OPENAI_API_KEY`) |
| `VERIFY_SSL` | `true` | TLS verification for an `https` endpoint; `false` only for the gateway's self-signed certificate on a trusted network |
| `REQUEST_TIMEOUT` | `900` | Seconds per answer (CPU vision is slow) |
| `EMBEDDING_MODEL` | `bge-base-en` | 📐 encoder (shared with the root `config.env`) |
| `QWEN_EMBEDDING_MODEL` | `qwen3-embedding-0-6b` | 🧬 encoder (optional) |
| `DEFAULT_ROUTER` | `bge` | `bge` \| `qwen` — classifier a new chat starts on |
| `EMBED_THRESHOLD` / `QWEN_EMBED_THRESHOLD` | `0.5` / `0.5` | Cosine floor per encoder; below it the question falls back to keyword matching |
| `QWEN_EMBED_QUERY_PREFIX` | *(empty)* | Instruction prepended to the question for Qwen3-Embedding only (`\n` allowed) |
| `CLASSIFIER_TIMEOUT` | `10` | Seconds per question embedding |
| `EMBED_FIT_TIMEOUT` | `120` | Seconds to embed the example corpus (once per encoder per process) |
| `CATEGORY_MODELS` | *(built-in map above)* | `CATEGORY=model\|fallback;…` — overrides per category |
| `VLM_BACKENDS` | the two 2B VLMs | Chat models tried when none of a category's models is served |
| `EMBED_BACKENDS` | `qwen3-vl-embedding-2b` | Models answered via `/v1/embeddings` (retrieval) |
| `MAX_TOKENS` / `TEMPERATURE` | `512` / `0.2` | Answer generation |
| `IMAGE_MAX_PX` | `1024` | Long-side downscale before upload; `0` disables |
| `KEEP_IMAGE_TURNS` | `1` | Recent turns that keep their image in history |
| `MAX_HISTORY_MESSAGES` | `12` | Conversation window sent to the model |
| `VLLM_METRICS_URLS` | *(empty)* | `name=http://host:port/metrics,…` scraped by `metrics` |
| `MACHINE_SPECS` | *(auto)* | Free text replacing the detected hardware description |
| `UI_PASSWORD` | generated (K8s) / empty (Docker) | Sign-in password for `UI_USERNAME` (`demo`); empty = open UI |
| `UI_AUTH` | `true` | Kubernetes deploy only: `false` deploys an open UI with no sign-in |
| `CHAINLIT_AUTH_SECRET` | *(generated)* | Signs sign-in cookies; `deploy.sh` generates and keeps one |
| `PORT` | `8084` | Listen port |
| `NO_PROXY` | cluster CIDRs | Bypass the corporate proxy for in-cluster traffic |

Deploy-only variables: `CLUSTER_URL`, `NAMESPACE`, `INGRESS_HOST`, `PATCH_LITELLM_AUTHZ`,
`SKIP_BUILD`, `CONTAINER_TOOL`, `AGENT_IMAGE` (see the header of `deploy.sh`).

Helm mirrors these under `agent.*`: `agent.llm.*`, `agent.router.*`,
`agent.categoryModels`, `agent.generation.*`, `agent.telemetry.*`, `agent.ui.*`; the
route is under `httpRoute.*`.

**Example:** answer retrieval questions in chat instead of returning an embedding, and
send OCR to Qwen3-VL when InternVL3 is not deployed:

```bash
export CATEGORY_MODELS="RETRIEVAL=qwen3-vl-2b;OCR=internvl3-2b|qwen3-vl-2b"
```

Exported variables apply to `deploy.sh` (Kubernetes) and to a local `python src/main.py`
run. In Docker mode, set them in `config/agent-config.env` instead: Compose passes only
that file's values to the container.

---

## 5. Interfaces

| Path | What |
|---|---|
| `/` | The chat UI (websocket) |
| `GET /health` | Liveness/readiness — `{"status":"ok"}`; always public |

```bash
curl -sk https://photo-qa-agent.<base_domain_name>/health     # {"status":"ok"}
```

Chat commands: `router bge|qwen` (switch Layer 1), `metrics` (host CPU per NUMA node, memory, vLLM queues, session
latency), `routes` (this session's routing tally), `models`, `specs`,
`probe [bge|qwen]` (time an encoder's two calls), `clear`, `help`.


### Data and privacy

- **Where uploads go:** each question and its image (base64, downscaled to
  `IMAGE_MAX_PX`) are sent through LiteLLM to the model that answers, and to the Layer 1
  encoder as text only. Served as described above, all of them run in the cluster.
- **What the app keeps:** uploads live in Chainlit's upload directory (an `emptyDir` in
  Kubernetes) only for the chat session, and the conversation only in the session's
  memory. Nothing is written to a database; a pod restart clears both.
- **What the platform keeps:** with Toolkit Manager's default LiteLLM mode, LiteLLM
  sends every request and response to the cluster's **Langfuse** for tracing — so
  questions and images are stored there — and caches responses in Redis for about
  10 minutes. Ask the platform operator before uploading personal or confidential
  images.

---

## 6. Running the Examples

```bash
pip install -r src/requirements.txt
export LLM_BASE_URL=https://litellm.<base_domain_name>/v1 LLM_API_KEY=<key> VERIFY_SSL=false

# Route three kinds of question about one image, and answer them:
python examples/example_client.py --image photo.jpg \
    "Describe this photo" "Read the text in it" "Where is the sign? Give a bounding box"

# Compare the two encoders' labels and scores without generating answers:
python examples/example_client.py --router bge  --classify-only
python examples/example_client.py --router qwen --classify-only

# curl: UI health, which models are registered, one call per encoder:
CURL_INSECURE=1 bash examples/example_client.sh https://photo-qa-agent.<base_domain_name>
```

`example_client.py` imports the app's own `src/layer1.py`, so its routing is exactly
the UI's.

---

## 7. Local Development

```bash
python3 -m venv .venv && source .venv/bin/activate      # Python 3.11 or newer
pip install -r src/requirements.txt

export LLM_BASE_URL=https://litellm.<base_domain_name>/v1 LLM_API_KEY=<key> VERIFY_SSL=false
export HOST=127.0.0.1   # tcsh/zsh export HOST as the machine name
python src/main.py      # → http://127.0.0.1:8084
```

The image is a lean `python:3.12-slim` — no torch, no transformers — because every
model is reached over HTTP. It runs as the numeric non-root user `10001` with a
read-only root filesystem (only `/tmp` and Chainlit's upload directory `/app/.files`
are writable) and a `/health` HEALTHCHECK.

---

## 8. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Welcome card: *Could not read …/models* | Wrong `LLM_BASE_URL` / `LLM_API_KEY`. In-cluster: the namespace may be missing from `litellm_allowed_namespaces` (the deploy warns; see below). From Docker: use `https://litellm.<base_domain_name>/v1` with `VERIFY_SSL=false`. |
| LiteLLM calls fail with `RBAC: access denied` / connection reset | `photo-qa-agent` is not in `litellm_allowed_namespaces`. Add it in `env/<env>/config.agent-toolkit.yaml` and re-run `./es_auto_installer.sh install agent-toolkit` (or redeploy with `PATCH_LITELLM_AUTHZ=true` as a stop-gap). |
| `CERTIFICATE_VERIFY_FAILED` | `https` endpoint with the gateway's self-signed cert — `VERIFY_SSL=false` on a trusted network, or reach LiteLLM in-cluster over `http`. |
| Card says *keyword fallback* with *could not embed the example corpus* | That encoder is not registered in LiteLLM (or not as `model_info.mode: embedding`). Run `probe bge` / `probe qwen`. For bge, check `bge-base-en` is in `llm_services_autodeploy_models`. |
| Card says *keyword fallback*, *best match … below the floor* | The question resembles no example closely enough. Read the card's Similarity row; lower that encoder's threshold if the right category wins under the floor. |
| First turn on an encoder is slow | It embeds the ~46 example requests once per process; later turns pay one short call. |
| *Request to `<model>` failed … model not found* | The category's model is not registered. Type `models`, or remap it with `CATEGORY_MODELS`. |
| Answer cut off after a few minutes through the gateway | The HTTPRoute request timeout is below the answer time. The chart sets `httpRoute.timeout: 900s`; raise it together with `REQUEST_TIMEOUT`. |
| Browser gets `401` before the UI loads | The route lost its empty SecurityPolicy, so `gateway-auth` demands a LiteLLM key. Keep `httpRoute.bypassGatewayAuth: true`. |
| Forgot the generated UI password | `kubectl get secret photo-qa-agent-secret -n photo-qa-agent -o jsonpath='{.data.UI_PASSWORD}' \| base64 -d` |
| Pod `ImagePullBackOff` | Image built with docker but the cluster uses containerd. Build with nerdctl (`--namespace k8s.io`), or push to a registry + `AGENT_IMAGE` + `SKIP_BUILD=true`. |
| Locally, nothing answers on `localhost:8084` | Your shell exports `HOST` as the machine name — `export HOST=127.0.0.1` (or `0.0.0.0`). |

More in [docs/deployment.md](docs/deployment.md).

---

## 9. What this deploys

- Chainlit app (`src/`); the Layer 1 classifier is `src/category_router.py`.
- Helm chart (`helm-chart/`): Deployment (Pod Security `restricted`, read-only root),
  Service, ConfigMap, Secret, ServiceAccount (no API token), HTTPRoute on `eg-gateway`
  and an empty route-level SecurityPolicy. Config/secret checksums roll pods on change.
- `deploy.sh` for Kubernetes; `docker-compose.yml` for local dev; example clients in
  `examples/`.
