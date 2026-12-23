# Knowledge Assistant

A conversational knowledge assistant built on
[Intel® Agent Toolkit](https://github.com/intel/enterprise-agent-toolkit/tree/release-2.0.0), installed by
[Toolkit Manager](https://github.com/intel/enterprise-ai-solutions/tree/release-1.2). It answers
natural-language questions ("how much PTO do I get?", "how do I fix a VPN
certificate error?", "what's the latest news on RAG?") by grounding its answers
in two sources, each exposed through a **Model Context Protocol (MCP)** server:

1. An **internal knowledge base**: retrieval-augmented (RAG) search over the
   Agent Toolkit's shared **PostgreSQL + pgvector** database of internal
   documents (policies, runbooks, product docs, onboarding material), embedded
   through LiteLLM.
2. The **public web**: live search via the official **Brave Search MCP server**.

Both MCP servers run as **sidecar containers** in the agent's pod, and the agent
connects to each as a remote MCP client over loopback. Redis (memory) and
pgvector (vector store) are the toolkit's shared services; the assistant
consumes them rather than deploying its own.

Model calls go to the toolkit's **hybrid router** (`MODEL_NAME=hybrid-router`), a
virtual model on LiteLLM that scores each prompt's complexity and routes it to a
model of matching size. The recommended setup sends **simple** queries (lookups,
short factual questions) to the small, fast **`qwen3-4b`** and **complex** ones
(multi-step reasoning, comparisons, long synthesis) to the larger
**`qwen3-30b-a3b`**. See [Model routing](#model-routing-hybrid-router).

> ⚠️ **Demo only.** The internal knowledge base in [data.py](./src/mcp_server/data.py)
> is 100% synthetic sample content: no real company data, no PII, no confidential
> material. You can add your own files (PDF, Word, Markdown, text, HTML); see
> [Adding your own documents](#4-adding-your-own-documents) and
> [Security & limitations](#security--limitations).

---

## 1. Overview

```
                    ┌──────────────────────────────── Pod ────────────────────────────────┐
                    │ ┌───────────────────────┐        ┌───────────────────┐              │
  user (NL query)   │ │ knowledge-assistant   │  MCP   │ knowledge-mcp     │ vectors      │
  ────────────────► │ │ (Agent Framework      │ ─────► │ (FastMCP, RAG)    │─────────┐    │
  DevUI :8090       │ │  + DevUI, :8090)      │loopback│ :8000 /mcp        │         │    │
  /v1/responses     │ │                       │        └───────────────────┘         │    │
                    │ │                       │        ┌───────────────────┐         │    │
                    │ │                       │  MCP   │ brave-mcp         │         │    │
                    │ │                       │ ─────► │ (Brave Search)    │         │    │
                    │ │                       │loopback│ :8080 /mcp        │         │    │
                    │ │                       │        └─────────┬─────────┘         │    │
                    │ └──┬──────────────────┬─┘                  │                   │    │
                    └────┼──────────────────┼────────────────────┼───────────────────┼────┘
             model calls │           memory │         web search │                   │
                         ▼                  ▼                    ▼                   ▼
             ┌───────────────────────┐ ┌──────────┐  ┌───────────────────────┐ ┌───────────┐
             │ LiteLLM               │ │ Redis    │  │ api.search.brave.com  │ │ pgvector  │
             │ litellm.litellm:4000  │ │ (shared, │  │ (public internet,     │ │ (agentdb, │
             │ chat + /v1/embeddings │ │  memory) │  │  BRAVE_API_KEY)       │ │  shared)  │
             └───────────────────────┘ └──────────┘  └───────────────────────┘ └───────────┘
             LiteLLM, Redis, pgvector: Intel Agent / Inference Toolkit shared services
```

- **Agent** (`src/agent.py`, `src/main.py`): a Microsoft Agent Framework agent
  served through DevUI on port `8090`. It exposes both MCP servers' tools to the
  LLM and keeps optional text-only conversation memory in the shared Redis.
- **Hybrid router** (on LiteLLM, not in the pod): the agent calls the virtual
  model `hybrid-router`. A rules-based classifier scores each prompt (no extra
  model call) as `SIMPLE`, `MEDIUM`, `COMPLEX` or `REASONING`, and LiteLLM
  forwards it to that tier's model: `qwen3-4b` for simple prompts,
  `qwen3-30b-a3b` for complex ones. Nothing in this chart changes when you tune
  the tiers.
- **Knowledge MCP server** (`src/mcp_server/`): a FastMCP server exposing RAG
  tools over Streamable HTTP on port `8000`, backed by the toolkit's shared
  **PostgreSQL + pgvector** store (`src/mcp_server/vectorstore.py`). On startup it
  chunks the synthetic sample documents (`src/mcp_server/data.py`) plus any files
  in the docs folder (`src/mcp_server/loader.py`), embeds them through LiteLLM's
  `/v1/embeddings` endpoint, and stores the vectors in the shared database (table
  `knowledge_chunks`). Queries are embedded the same way and ranked by cosine
  distance. Each start embeds only new or changed documents and deletes the ones
  that were removed.
- **pgvector (shared)**: the Agent Toolkit's PostgreSQL 16 + pgvector service
  (`pgvector.pgvector.svc.cluster.local:5432`, database `agentdb`). It is an
  external dependency, like Redis; the chart does **not** deploy a database.
- **Brave Search MCP server**: the official
  [`@brave/brave-search-mcp-server`](https://github.com/brave/brave-search-mcp-server)
  over Streamable HTTP on port `8080` (`src/Dockerfile.brave`). It provides web,
  news, and image search and needs a Brave Search API key.
- **Topology**: both MCP servers are **sidecars** in the agent's pod, reached at
  `http://localhost:8000/mcp` and `http://localhost:8080/mcp`. See
  [Topology](#topology-sidecars) for the rationale and alternatives.

### Internal knowledge tools (knowledge MCP)

| Tool | Purpose |
|---|---|
| `search_knowledge(query, top_k?, collection?)` | Semantic (vector) search over the internal docs; returns ranked passages with sources |
| `get_document(doc_id)` | Full text + metadata for one document (e.g. `HR-001` or `hr/benefits-guide.pdf`); very long documents are truncated |
| `list_documents(collection?)` | List document metadata, optionally by collection |
| `list_collections()` | List collections (the sample ones plus one per docs subfolder) and their doc counts |

### Web search tools (Brave Search MCP)

`brave_web_search`, `brave_news_search`, `brave_image_search`,
`brave_video_search`, `brave_local_search`, `brave_summarizer`, and more. See the
[Brave Search MCP docs](https://github.com/brave/brave-search-mcp-server).

Demo collections: `hr`, `it`, `security`, `product`, `onboarding` (10 sample
documents such as `HR-001` PTO Policy, `IT-001` VPN Runbook, `PROD-001` product
overview). Your own files add to these collections or create new ones; see
[Adding your own documents](#4-adding-your-own-documents).

---

## 2. Prerequisites

- A running **Intel® Agent Toolkit** (installed with Toolkit Manager) with
  **LiteLLM** reachable and these switches in `env/<env>/config.agent-toolkit.yaml`.
  See the [Toolkit Manager setup guide](../../docs/toolkit-manager-setup.md).

  | Switch / setting | Needed for |
  |---|---|
  | `"qwen3-4b"` and `"qwen3-30b-a3b"` in `llm_services_autodeploy_models` | the small and large chat models behind the router |
  | `hybrid_router_enabled: true` plus the tier lists below | the `hybrid-router` model the agent calls (`MODEL_NAME`) |
  | `"bge-base-en"` added to `llm_services_autodeploy_models` | document and query embeddings (`EMBEDDING_MODEL`) |
  | `pgvector_enabled: true` (the agent-toolkit default) | the vector store; credentials in secret `pgvector/pgvector-credentials` (key `DATABASE_URL`) |
  | `redis_stack_enabled: true` | conversation memory (optional; `ENABLE_MEMORY=false` skips it) |
  | `knowledge-assistant` in `litellm_allowed_namespaces` | LLM and embedding calls (both sidecars call LiteLLM from this namespace) |

  After changing the config, re-run `./es_auto_installer.sh install agent-toolkit`.
  `deploy.sh` labels the namespace for the Istio ambient mesh and Pod Security
  `restricted`, and warns if it isn't allowed to call LiteLLM yet
  (`PATCH_LITELLM_AUTHZ=true` patches the policy as a stop-gap).
- The **hybrid router** set up to route between the two Qwen3 models; see
  [Model routing](#model-routing-hybrid-router) below.
- A **Brave Search API key** for web search, from
  [api-dashboard.search.brave.com](https://api-dashboard.search.brave.com/).
  Optional: set `ENABLE_WEB_SEARCH=false` (or leave the key empty) to run
  internal-knowledge-only. The Brave sidecar is the only container that leaves
  the cluster; if the cluster reaches the internet through a proxy, export
  `http_proxy`/`https_proxy` before deploying.
- `kubectl` + `helm` for cluster deploy, or Docker + Docker Compose for local dev
  (the compose stack bundles its own pgvector + Redis).
- The `knowledge-assistant`, `knowledge-mcp`, and `knowledge-brave-mcp` container
  images. `deploy.sh` builds them into the cluster's containerd, or set
  `SKIP_BUILD=true` and point at a registry (see below).

### Model routing (hybrid router)

The hybrid router creates one virtual model, `hybrid-router`, that the agent
calls. By default every tier points at a single model, so set the tier lists to
send simple prompts to `qwen3-4b` and complex ones to `qwen3-30b-a3b`. In
`env/<env>/config.agent-toolkit.yaml` (or `config.inference.yaml`):

```yaml
llm_services_autodeploy_models: ["qwen3-4b", "qwen3-30b-a3b", "bge-base-en"]

hybrid_router_enabled: true
hybrid_router_default_model: qwen3-4b          # fallback
hybrid_router_tier_candidates:
  SIMPLE:    ["qwen3-4b"]
  MEDIUM:    ["qwen3-4b", "qwen3-30b-a3b"]     # the router learns which is faster
  COMPLEX:   ["qwen3-30b-a3b"]
  REASONING: ["qwen3-30b-a3b"]
```

Then run `./toolkit_manager.sh install agent-toolkit -- -e litellm_reconcile=true`. 
A LiteLLM release that is already running keeps its old router settings until you 
also set `litellm_reconcile: true` for that install.

- **Both models must support tool calling.** Whichever model the router picks
  has to call the MCP tools; if one is served without a tool-call parser, queries
  routed to it are answered in plain text without searching. The Qwen3
  Instruct-2507 models support tool calling.
- **Tiers come from prompt complexity**, scored by length, code, reasoning
  markers and multi-step patterns. A short "how many PTO days do I get?" lands
  in `SIMPLE`; "compare the remote-work and expense policies and draft a summary
  for new hires" lands in `COMPLEX`. Tune the cut-offs with
  `hybrid_router_tier_boundaries` (defaults `0.15`, `0.35`, `0.60`).
- **See which model answered** in the LiteLLM logs
  (`kubectl logs -n litellm deploy/litellm -c litellm -f`, one
  `tier=... -> <model>` line per request) or in the Langfuse trace.

Without the router, set `MODEL_NAME` to a single tool-calling model such as
`qwen3-30b-a3b`; nothing else in this use case changes.

---

## 3. Quick Start

`deploy.sh` builds the three images (agent, knowledge MCP, Brave MCP) into the
cluster's containerd, prepares the namespace, and installs the Helm chart with an
HTTPRoute on `eg-gateway` (which terminates TLS). It auto-discovers the base
domain, the LiteLLM URL and key, the Redis URL, the pgvector `DATABASE_URL` and the
Langfuse keys, and prompts only for what it can't find.

### Step 1: Set the configuration

From the repo root, copy the shared config and fill in your values:

```bash
cp config.env config.local.env
$EDITOR config.local.env
```

| Variable | Required | Value |
|---|---|---|
| `MODEL_NAME` or `KNOWLEDGE_MODEL_NAME` | yes | `hybrid-router` (see [Model routing](#model-routing-hybrid-router)), or one tool-calling model. `KNOWLEDGE_MODEL_NAME` applies to this use case only and wins over `MODEL_NAME`. |
| `BRAVE_API_KEY` | for web search | Your Brave Search API key. Leave empty for internal-knowledge-only. |
| `CLUSTER_URL` | no | Base domain, e.g. `inteltoolkits.ai` (auto-discovered from `eg-gateway`) |
| `OPENAI_API_KEY` | no | LiteLLM key (defaults to the master key; a virtual key is recommended) |

Optional settings, exported in the same shell:

```bash
export ENABLE_WEB_SEARCH=false        # no Brave sidecar, even with a key set
export DOCS_PERSISTENCE=true          # keep documents on a PVC (see section 4)
# Use prebuilt images instead of building:
export SKIP_BUILD=true AGENT_IMAGE=myregistry/knowledge-assistant:1.0 \
       MCP_IMAGE=myregistry/knowledge-mcp:1.0 BRAVE_IMAGE=myregistry/knowledge-brave-mcp:1.0
```

Then load the config:

```bash
set -a && source config.local.env && set +a
```

### Step 2: Add your documents (optional)

Put your files in `usecases/knowledge-assistant/src/docs/<collection>/`; they are
baked into the knowledge MCP image at build time. See
[Adding your own documents](#4-adding-your-own-documents).

### Step 3: Deploy

From the repo root:

```bash
./deploy-usecase.sh knowledge-assistant --mode kubernetes
```

Or run the use case's script directly (same result):

```bash
cd usecases/knowledge-assistant && ./deploy.sh
```

### Step 4: Open the DevUI

```bash
# Via the gateway (add "<eg-gateway-ip> knowledge-assistant.<base_domain_name>" to
# /etc/hosts and trust env/local/logs/ai-solutions-ca.crt, or accept the self-signed cert):
#   https://knowledge-assistant.inteltoolkits.ai

# Or locally:
kubectl port-forward -n knowledge-assistant svc/knowledge-assistant 8090:8090
#   → http://localhost:8090   (enter the DevUI token printed by deploy.sh)
```

The first start takes a minute or two: the `knowledge-mcp` sidecar only opens its
port once it has embedded the documents (see [What happens on startup](#what-happens-on-startup)).

### Try it: example prompts

```text
How many PTO days do full-time employees get, and how much can I carry over?
I can't connect to the VPN and I get a certificate error. What should I do?
What are the support tiers and uptime SLAs for the Acme Analytics Platform?
Search the web for the latest news on retrieval-augmented generation.
```

**Healthy response:** the assistant calls `search_knowledge` and answers with the
policy details, citing the source by title and id (e.g. "Paid Time Off (PTO)
Policy (HR-001)"). The last prompt calls a Brave tool and includes links. If it
answers without calling tools, the model that answered probably doesn't support
tool calling; check which one the router picked (see
[Model routing](#model-routing-hybrid-router)).

> **TLS is handled by the gateway.** `eg-gateway` terminates TLS for
> `*.<base_domain_name>` with its wildcard secret `gateway-tls`. The chart's HTTPRoute
> ships an empty route-level SecurityPolicy (`httpRoute.bypassGatewayAuth: true`)
> so the gateway does not demand a LiteLLM key; the DevUI token protects the app.

---

## 4. Adding your own documents

The knowledge MCP server loads every file in its **docs folder**, extracts the text,
splits it into chunks, embeds them, and serves them through the same tools as the
sample documents (`search_knowledge`, `get_document`, `list_documents`,
`list_collections`).

### Folder layout

Each **first-level subfolder is a collection**. Deeper subfolders are allowed and
stay part of their top-level collection. Files directly in the docs folder go into
the `general` collection.

```
usecases/knowledge-assistant/src/docs/
├── hr/
│   ├── benefits-guide.pdf        → collection "hr", doc_id "hr/benefits-guide.pdf"
│   └── parental-leave.md
├── it/
│   └── runbooks/
│       └── vpn-setup.docx        → collection "it", doc_id "it/runbooks/vpn-setup.docx"
├── engineering/                  → new collections are just new folders
│   └── release-process.txt
└── company-faq.html              → collection "general"
```

| Type | Extensions | Notes |
|---|---|---|
| PDF | `.pdf` | Text layer only. Scanned PDFs (images of text) have none and are skipped, because there is no OCR. |
| Word | `.docx` | Paragraphs and tables. Old binary `.doc` isn't supported; save it as `.docx` first. |
| Text | `.txt`, `.md`, `.markdown`, `.rst`, `.csv` | Read as UTF-8. |
| HTML | `.html`, `.htm` | Visible text only; scripts and styles are dropped. |

- **Title:** the PDF or Word document title if set, else the first `# Heading` of a
  Markdown/text file, else the file name (`benefits-guide.pdf` → "Benefits Guide").
- **Document id:** the file's path inside the docs folder, e.g.
  `hr/benefits-guide.pdf`. The agent cites documents by title and id.
- **Skipped files:** hidden files and folders (starting with `.`), unsupported
  extensions, and files that can't be read. Each is logged with a warning; one bad
  file never stops the server from starting.

> **Keep private documents out of git.** `src/docs/` has a `.gitignore` that
> ignores everything in it, so files you add there aren't committed by accident.

### Kubernetes: bake the files into the image (default)

`deploy.sh` copies `src/docs/` into the knowledge MCP image when it builds it.

```bash
cd usecases/knowledge-assistant
mkdir -p src/docs/hr src/docs/it
cp ~/policies/*.pdf src/docs/hr/
cp ~/runbooks/*.docx src/docs/it/

./deploy.sh            # rebuilds the image with the new files and redeploys
```

Repeat this whenever the documents change. Deploying with `SKIP_BUILD=true` keeps
the old image, so new files are only picked up after a rebuild.

### Kubernetes: keep the files on a volume (no rebuild)

To add documents without rebuilding, store them on a PersistentVolumeClaim
mounted at `/app/docs`. This needs a StorageClass in the cluster
(`kubectl get storageclass`). The volume **replaces** the baked-in `src/docs/`
files, so copy all your documents onto it.

```bash
# 1. Deploy with the docs volume.
DOCS_PERSISTENCE=true DOCS_STORAGE_CLASS="" ./deploy.sh   # empty = the cluster's default StorageClass

# 2. Copy files in. A whole local folder becomes a new collection; single files
#    go into an existing one.
POD=$(kubectl get pod -n knowledge-assistant \
  -l app.kubernetes.io/instance=knowledge-assistant -o jsonpath='{.items[0].metadata.name}')
kubectl cp ./my-docs/hr "${POD}:/app/docs/hr" -n knowledge-assistant -c knowledge-mcp
kubectl cp ./new-policy.pdf "${POD}:/app/docs/hr/new-policy.pdf" -n knowledge-assistant -c knowledge-mcp
kubectl exec -n knowledge-assistant "${POD}" -c knowledge-mcp -- ls -R /app/docs   # check

# 3. Restart the pod so the server loads and embeds the new files.
kubectl rollout restart deployment/knowledge-assistant -n knowledge-assistant
kubectl rollout status  deployment/knowledge-assistant -n knowledge-assistant
```

To remove a document, delete it from the volume and restart:

```bash
kubectl exec -n knowledge-assistant "${POD}" -c knowledge-mcp -- rm /app/docs/hr/old-policy.pdf
kubectl rollout restart deployment/knowledge-assistant -n knowledge-assistant
```

The PVC (`knowledge-assistant-docs`) is kept on `helm uninstall`, so your files
survive a reinstall. Delete it with `kubectl delete pvc` when you no longer need
it. With the volume enabled, the deployment uses the `Recreate` strategy, so the
pod is briefly unavailable during a restart. The pod's `fsGroup` (10001) makes
copied files readable by the knowledge MCP server.

### Docker Compose

Compose mounts `./src/docs` into the container, so no rebuild is needed:

```bash
cp ~/policies/*.pdf src/docs/hr/
docker compose restart knowledge-mcp
```

### What happens on startup

The server compares the files with what is already stored in pgvector, using a
content hash per document:

- **New or changed** documents are embedded and stored.
- **Deleted** documents are removed from the vector store.
- **Unchanged** documents are skipped, so a restart doesn't re-embed everything.

The MCP port only opens once this sync is done, so the first start after adding a
lot of documents takes longer. Watch progress with:

```bash
kubectl logs -n knowledge-assistant deploy/knowledge-assistant -c knowledge-mcp -f
#   Loaded 42 document(s) from /app/docs.
#   Embedded hr/benefits-guide.pdf (18 chunks).
#   KnowledgeIndex synced: 42 document(s) embedded (610 chunks), 0 removed, 10 unchanged.
```

Kubernetes allows the sync up to 15 minutes (`mcp.knowledge.startupProbe` in
`values.yaml`), and `deploy.sh` waits up to 10 minutes for the pod (`HELM_TIMEOUT`).
Raise both for very large document sets.

To serve **only your documents**, drop the 10 synthetic samples with
`INCLUDE_SAMPLE_DOCS=false` (exported before `deploy.sh` / `docker compose up`).
Their embeddings are deleted on the next start.

---

## 5. Configuration

All configuration is read from environment variables, wired through the Helm
`configmap.yaml` (plain config) and `secret.yaml` (API keys, the Redis URL and the
pgvector credentials).

### Agent container

| Variable | Default | Description |
|---|---|---|
| `OPENAI_BASE_URL` | `http://litellm.litellm.svc.cluster.local:4000/v1` | LiteLLM OpenAI-compatible URL (auto-discovered) |
| `OPENAI_API_KEY` | — (required) | LiteLLM key (falls back to `litellm-master-key`; a virtual key is recommended) |
| `MODEL_NAME` | — (required) | Model the agent calls in LiteLLM. Recommended: `hybrid-router` (routes to `qwen3-4b` / `qwen3-30b-a3b`); a single model such as `qwen3-30b-a3b` also works. **Every model it can reach must support tool calling.** `deploy.sh` takes `KNOWLEDGE_MODEL_NAME` first when set. |
| `KNOWLEDGE_MCP_URL` | `http://localhost:8000/mcp` | Internal knowledge MCP endpoint (loopback in sidecar mode) |
| `BRAVE_MCP_URL` | `http://localhost:8080/mcp` | Brave Search MCP endpoint (loopback in sidecar mode) |
| `ENABLE_WEB_SEARCH` | `true` | Set `false` to disable the web-search tools (internal knowledge only) |
| `REDIS_URL` | in-cluster redis | Redis URL for conversation memory. **Must include credentials** (`redis://default:<password>@…`); the shared Redis requires auth. `deploy.sh` auto-discovers it from `redis-stack-server-credentials` and stores it in the chart Secret. |
| `REDIS_PASSWORD` | — | Optional: injected into a credential-less `REDIS_URL` as the `default` user (for setups that keep the password separate) |
| `ENABLE_MEMORY` | `true` | Set `false` to disable Redis memory |
| `DEVUI_HOST` | `0.0.0.0` | Host DevUI binds to |
| `DEVUI_AUTH_TOKEN` | auto-generated | DevUI login token |
| `AUTO_OPEN_BROWSER` | `false` | Whether DevUI opens a browser |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | — | Optional observability (auto-discovered from `langfuse-secrets`); see the [Observability guide](../../docs/observability-langfuse.md) |

### Knowledge MCP container

| Variable | Default | Description |
|---|---|---|
| `MCP_HOST` | `0.0.0.0` | Interface the FastMCP server binds to |
| `MCP_PORT` | `8000` | Port for the Streamable HTTP transport |
| `OPENAI_BASE_URL` | in-cluster LiteLLM | LiteLLM base URL used for `/v1/embeddings` |
| `OPENAI_API_KEY` | — (required) | LiteLLM key for embeddings |
| `EMBEDDING_MODEL` | `bge-base-en` | Embedding model served by LiteLLM (Inference Toolkit catalog name for `BAAI/bge-base-en-v1.5`) |
| `EMBED_BATCH` | `16` | Chunks embedded per LiteLLM request during the startup sync |
| `DOCS_DIR` | `/app/docs` | Folder your own documents are loaded from (one subfolder per collection) |
| `INCLUDE_SAMPLE_DOCS` | `true` | Set `false` to serve only your own documents and drop the 10 synthetic samples |
| `CHUNK_SIZE` | `1000` | Target chunk length, in characters, for loaded files |
| `CHUNK_OVERLAP` | `150` | Characters repeated between consecutive chunks when a long passage is split |
| `MAX_DOCUMENT_CHARS` | `20000` | Most characters of body text `get_document` returns; longer documents are truncated |
| `PGVECTOR_URL` | — (from Secret) | Full connection URL for the shared pgvector (the toolkit's `DATABASE_URL`, auto-discovered). Overrides the discrete `PG*` vars when set. |
| `PGHOST` | `pgvector.pgvector.svc.cluster.local` | Shared pgvector host (used when `PGVECTOR_URL` is unset) |
| `PGPORT` | `5432` | pgvector port |
| `PGDATABASE` | `agentdb` | pgvector database name |
| `PGUSER` | `agentuser` | pgvector user |
| `PGPASSWORD` | — (from Secret) | pgvector password |

The knowledge MCP server reuses the agent's `OPENAI_BASE_URL` / `OPENAI_API_KEY`
for embeddings and connects to the **shared** pgvector; the chart deploys no
database. Point it at your own Postgres (with the `vector` extension) by
overriding `PGVECTOR_URL` or the `pgvector.*` Helm values.

### Brave Search MCP container

| Variable | Default | Description |
|---|---|---|
| `BRAVE_API_KEY` | — (required if web search enabled) | Brave Search API key |
| `BRAVE_MCP_TRANSPORT` | `http` | Transport mode (must be `http` for the sidecar) |
| `BRAVE_MCP_HOST` | `0.0.0.0` | Interface the server binds to (must be `0.0.0.0` in a container) |
| `BRAVE_MCP_PORT` | `8080` | Port for the Streamable HTTP transport |
| `http_proxy` / `https_proxy` / `no_proxy` | — | Outbound proxy for `api.search.brave.com` (`mcp.brave.httpProxy`/`httpsProxy`; `deploy.sh` passes your shell's values). The chart also sets `NODE_USE_ENV_PROXY=1`. |

### deploy.sh-only variables

| Variable | Default | Description |
|---|---|---|
| `KNOWLEDGE_MODEL_NAME` | — | Overrides `MODEL_NAME` for this use case only |
| `PGVECTOR_NAMESPACE` | `pgvector` | Namespace of the `pgvector-credentials` secret |
| `DOCS_PERSISTENCE` / `DOCS_STORAGE_CLASS` | `false` / cluster default | Keep the documents on a PVC instead of in the image |
| `HELM_TIMEOUT` | `10m` | How long `helm --wait` waits for the pod |
| `AGENT_IMAGE` / `MCP_IMAGE` / `BRAVE_IMAGE` | `knowledge-assistant:latest` / `knowledge-mcp:latest` / `knowledge-brave-mcp:latest` | Image refs |
| `SKIP_BUILD` / `CONTAINER_TOOL` | `false` / auto | Skip the image build / force `nerdctl` or `docker` |

---

## 6. API Reference

The agent is served by **Agent Framework DevUI**, which exposes the **OpenAI
Responses API** (`POST /v1/responses`), not `/v1/chat/completions`. Send natural
language; the LLM decides which MCP tools (internal search or web search) to
call. All routes except `/health` require `Authorization: Bearer <DEVUI_AUTH_TOKEN>`
(the token `deploy.sh` prints).

```bash
AGENT=http://localhost:8090
TOKEN=<DEVUI_AUTH_TOKEN>

# Health (JSON, no auth)
curl -s "$AGENT/health"
# {"status":"healthy","entities_count":1,"framework":"agent_framework"}

# Discover the entity id
EID=$(curl -s "$AGENT/v1/entities" -H "Authorization: Bearer $TOKEN" \
  | python3 -c "import sys,json;print(json.load(sys.stdin)['entities'][0]['id'])")

# Ask a question — triggers an internal knowledge-base search
curl -s -X POST "$AGENT/v1/responses" \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d "{\"input\":\"How many PTO days do full-time employees get?\",\"metadata\":{\"entity_id\":\"$EID\"}}"
```

---

## 7. Running Examples

All clients take the DevUI token via `DEVUI_AUTH_TOKEN` (printed by `deploy.sh`).

```bash
export DEVUI_AUTH_TOKEN=<token>

# Python (standard library only — no extra deps): internal-knowledge and web-search queries
AGENT_URL=http://localhost:8090 python3 examples/knowledge_client.py

# curl-based equivalents
./examples/knowledge_client.sh http://localhost:8090
```

---

## 8. Local Development

The compose stack bundles its own pgvector + Redis, so it runs without the Agent
Toolkit's shared services. It still needs a LiteLLM gateway for chat and
embeddings.

```bash
export LITELLM_URL=https://litellm.solutions.ai/v1   # https://litellm.<base_domain_name>/v1
export LITELLM_API_KEY=sk-your-litellm-key          # LiteLLM virtual key
export MODEL_NAME=hybrid-router                     # or one tool-calling model, e.g. qwen3-30b-a3b
export EMBEDDING_MODEL=bge-base-en                  # must be served by LiteLLM
export BRAVE_API_KEY=your-brave-search-api-key      # for web search

docker compose up --build
#   pgvector             → :5432  (bundled Postgres vector store — dev only)
#   knowledge-mcp        → :8000  (internal RAG MCP server; embeds corpus on startup)
#   brave-mcp            → :8080  (Brave Search MCP server)
#   knowledge-assistant  → :8090  (agent + DevUI)
#   redis-stack          → :6379
```

`OPENAI_BASE_URL` / `OPENAI_API_KEY` work as fallbacks for `LITELLM_URL` /
`LITELLM_API_KEY`. From the repo root, `./deploy-usecase.sh knowledge-assistant --mode docker`
runs the same stack with the shared `config.local.env`.

> The `knowledge-mcp` container embeds the whole corpus through LiteLLM on first
> start, so it stays "starting" until Postgres is up and seeding completes. The
> compose Postgres volume is persistent, so later starts only embed new or changed
> documents. `./src/docs` is mounted into the container; after adding files, run
> `docker compose restart knowledge-mcp`.

You can also run the knowledge MCP server on its own for tool debugging. It needs
a reachable Postgres with the `vector` extension (the bundled compose one, or the
toolkit's shared pgvector via `PGVECTOR_URL`) and the LiteLLM embeddings endpoint:

```bash
cd src
export OPENAI_BASE_URL=https://litellm.solutions.ai/v1 OPENAI_API_KEY=sk-your-key
export EMBEDDING_MODEL=bge-base-en
export PGHOST=localhost PGPORT=5432 PGDATABASE=knowledge PGUSER=knowledge PGPASSWORD=knowledge
MCP_PORT=8000 python -m mcp_server.server
```

---

## 9. Uninstall

### Kubernetes

Remove the Helm release, then the namespace:

```bash
helm uninstall knowledge-assistant -n knowledge-assistant
kubectl delete namespace knowledge-assistant
```

> **Documents volume.** With `DOCS_PERSISTENCE=true`, the `knowledge-assistant-docs`
> PVC is annotated `helm.sh/resource-policy: keep`, so `helm uninstall` leaves it
> in place and a reinstall picks your documents back up. Deleting the namespace
> removes it. To uninstall but keep the documents, run only the `helm uninstall` step.

The shared Agent Toolkit services (LiteLLM, Redis, pgvector) are not touched. To
also clear the data this use case wrote to them:

```bash
# Embedded document chunks in the shared pgvector database
PG_POD=$(kubectl get pod -n pgvector -o name | head -1)
kubectl exec -n pgvector "${PG_POD}" -- \
  psql -U agentuser -d agentdb -c 'DROP TABLE IF EXISTS knowledge_chunks;'

# Conversation memory in the shared Redis (index + its documents)
REDISCLI_AUTH=$(kubectl get secret redis-stack-server-credentials -n redis \
  -o jsonpath='{.data.REDIS_PASSWORD}' | base64 -d)
kubectl exec -n redis statefulset/redis-stack-server -- \
  env REDISCLI_AUTH="${REDISCLI_AUTH}" redis-cli FT.DROPINDEX knowledge_agent_memory DD
unset REDISCLI_AUTH
```

Only do this if no other deployment uses the same data: `knowledge_chunks` holds
every document this use case embedded. Finally, remove the locally built images
if you no longer need them:

```bash
sudo nerdctl --namespace k8s.io rmi knowledge-assistant:latest knowledge-mcp:latest knowledge-brave-mcp:latest
# or, with Docker: docker rmi knowledge-assistant:latest knowledge-mcp:latest knowledge-brave-mcp:latest
```

### Docker Compose

From `usecases/knowledge-assistant/`:

```bash
docker compose down      # stop and remove the containers
docker compose down -v   # ...and also delete the bundled pgvector and Redis data volumes
```

---

## 10. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Agent replies but never searches the knowledge base | The model that answered doesn't support tool/function calling. With the router, check the LiteLLM log line (`tier=... -> <model>`) and make sure every model in `hybrid_router_tier_candidates` is a tool-capable instruct model. |
| `model not found` / `400` for `hybrid-router` | The router isn't installed. Set `hybrid_router_enabled: true`, deploy `qwen3-4b` and `qwen3-30b-a3b`, and re-run the install (with `litellm_reconcile: true` if LiteLLM was already running). Or set `MODEL_NAME` to a single model. |
| Every query goes to the same model | The tier lists still point every tier at the default model. Set `hybrid_router_tier_candidates` as in [Model routing](#model-routing-hybrid-router) and re-install with `litellm_reconcile: true`. |
| Startup log: "Could not resolve an MCP Streamable-HTTP tool class" | The Agent Framework MCP client class name differs in your installed version. Run `python -c "import agent_framework; print([n for n in dir(agent_framework) if 'MCP' in n.upper()])"` and update `_resolve_mcp_tool_class()` / pin the version in `requirements.txt`. |
| LLM or embedding calls fail with `RBAC: access denied` / connection reset | Namespace not allowed to reach LiteLLM. Add `knowledge-assistant` to `litellm_allowed_namespaces` and re-run `./es_auto_installer.sh install agent-toolkit` (or redeploy with `PATCH_LITELLM_AUTHZ=true`). |
| `knowledge-mcp` never becomes Ready | It blocks on startup until pgvector is reachable and the corpus is embedded. Check `kubectl logs -n knowledge-assistant deploy/knowledge-assistant -c knowledge-mcp` for "Waiting for Postgres" (pgvector not reachable: check `pgvector_enabled`, `kubectl get pods -n pgvector`, and `PGVECTOR_URL`) or embedding errors. |
| `deploy.sh` warns it can't read `pgvector-credentials` | The shared pgvector isn't deployed or its secret is elsewhere. Set `pgvector_enabled: true` and re-install the agent-toolkit, set `PGVECTOR_NAMESPACE`, or pass `PGVECTOR_URL` explicitly. |
| Startup log: embeddings HTTP 400 / model not found | `EMBEDDING_MODEL` isn't served by LiteLLM. Add `"bge-base-en"` to `llm_services_autodeploy_models` and re-install, or set `EMBEDDING_MODEL` to an embedding model you serve. |
| `deploy.sh` fails with `context deadline exceeded` after adding many documents | Embedding the new files took longer than helm waited. The pod usually keeps going and becomes Ready; check the `knowledge-mcp` logs. Raise `HELM_TIMEOUT` (and `mcp.knowledge.startupProbe.failureThreshold` if the container gets restarted). |
| Web search never happens / Brave errors | Confirm `BRAVE_API_KEY` is set and valid, `ENABLE_WEB_SEARCH=true`, and the `brave-mcp` container is Ready. |
| Web search tool call hangs or returns "fetch failed" | The `brave-mcp` sidecar can't reach `api.search.brave.com`, usually because outbound traffic must go through a corporate proxy. Export `http_proxy`/`https_proxy` before running `deploy.sh` (or set `mcp.brave.httpProxy`/`httpsProxy`); the chart passes them with `NODE_USE_ENV_PROXY=1`, which needs Node >= 22.21 in the Brave image (`kubectl exec ... -c brave-mcp -- node -v`). |
| Image build fails at `load metadata for docker.io/...` with `failed to fetch anonymous token ... i/o timeout` | The build can't reach Docker Hub through your proxy. `deploy.sh` runs `scripts/ensure-image-builder.sh` to pre-stage base images and passes your `http_proxy`/`https_proxy` through `sudo` to nerdctl, so export them first. If buildkitd itself has no proxy, add `/etc/systemd/system/buildkit.service.d/http-proxy.conf` with `Environment="HTTP_PROXY=..."`, `HTTPS_PROXY` and `NO_PROXY`, then `systemctl daemon-reload && systemctl restart buildkit`. |
| Agent can't reach an MCP server | Confirm the sidecar container is Ready and the URL is `http://localhost:8000/mcp` / `http://localhost:8080/mcp` (sidecar) or the compose DNS name. Ensure `no_proxy` includes the MCP hosts. |
| Internal search returns nothing relevant | The demo corpus is small (10 docs). Ask about PTO, remote work, expenses, VPN, passwords/MFA, data classification, incidents, the Acme Analytics product, or onboarding, or [add your own documents](#4-adding-your-own-documents). |
| A file I added doesn't show up in `list_documents` | Check the `knowledge-mcp` logs for a "Skipping …" line: unsupported type, unreadable file, or no extractable text (scanned PDFs need OCR first). With the default baked-in docs, the image must be rebuilt (`./deploy.sh` without `SKIP_BUILD`); with `DOCS_PERSISTENCE=true` or Compose, restart the pod/container. |
| `401 Missing or invalid Authorization header` | DevUI requires `Authorization: Bearer <DEVUI_AUTH_TOKEN>` on all `/v1/*` routes. Pass the token `deploy.sh` printed. |
| Agent run fails instantly with `Authentication required.` | Redis needs auth. Set `REDIS_URL` to the authenticated URL from `redis-stack-server-credentials` (or set `ENABLE_MEMORY=false`). After a password rotation, redeploy so the Secret gets the new URL. |
| `401` from the gateway on `https://knowledge-assistant.<base>` | The gateway-wide `gateway-auth` policy applies. Keep `httpRoute.bypassGatewayAuth=true` so the route-level SecurityPolicy is installed. |
| `/health` | Returns JSON `{"status":"healthy",...}` with 200 (no auth). Kubernetes liveness/readiness use a TCP check on 8090. |

---

## Topology (sidecars)

Both MCP servers run as additional containers in the agent's pod. The knowledge
server holds a read-only corpus synced on start, so there is no scaling or
availability reason to run it separately, and co-location removes a Service,
cross-pod DNS, and a network hop. The Brave server is a thin stateless proxy to
the Brave Search API, so it co-locates cleanly too.

The vector store is **not** a sidecar: the chart consumes the Agent Toolkit's
shared pgvector as an external dependency, like the shared Redis. Point it
elsewhere by overriding `PGVECTOR_URL` (or the discrete `pgvector.*` Helm values)
with any Postgres that has the `vector` extension.

| | Sidecars (this usecase) | Separate deployments |
|---|---|---|
| Networking | loopback, no Service | needs Service + in-cluster DNS |
| Scaling | scales 1:1 with the agent | independent; can front many agents |
| Reuse | this agent only | reusable by other clients |
| Complexity | one chart, one pod | multiple deployments |

To run an MCP server standalone instead, deploy its image separately and point
`KNOWLEDGE_MCP_URL` / `BRAVE_MCP_URL` at its Service DNS.

---

## Security & limitations

- **Synthetic sample data by default.** Out of the box the knowledge base is a set
  of fake documents embedded into the shared pgvector (`agentdb`, table
  `knowledge_chunks`) on process start. It is read-only: there are no mutating
  tools, and documents are added through the docs folder, not through chat.
- **Your documents are readable by every user.** Files added to the docs folder are
  stored in plain text in the shared pgvector and returned to anyone who has the
  DevUI token. There is no per-document access control, so only add documents that
  everyone with access may read. With the default baked-in docs, the files are also
  inside the knowledge MCP image, so keep that image in a private registry. For
  production, connect a real document store with permissions in place of the docs
  folder, and point the chart at your own managed Postgres via `PGVECTOR_URL` if you
  don't want to share the toolkit's.
- **No authentication / authorization on the MCP servers.** Any caller with pod
  access can query any document or run web searches. This is intentional for a
  demo. A production version would require per-user auth and would scope
  retrieval to what the authenticated principal is allowed to see.
- **The Brave HTTP endpoint is unauthenticated** and is only ever bound to pod
  loopback / the compose network, never exposed via a Service or HTTPRoute. Keep it
  that way. Your `BRAVE_API_KEY` is stored in a Kubernetes Secret.
- **Web results are external content.** Treat anything returned by web search as
  untrusted input; the agent should attribute it and not blindly act on it.
