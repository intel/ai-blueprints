# Deployment

The Photo-QA Agent runs on **Intel® Agent Toolkit**, installed by Toolkit Manager
(see [toolkit-manager-setup.md](../../../docs/toolkit-manager-setup.md)). It deploys no
models; everything below is about making the right model names available in LiteLLM,
then deploying the app.

## 1. Check the models

Every model the app uses must be registered in LiteLLM under the name the app asks
for. List them (external URL through `eg-gateway`; `-k` for the default self-signed
certificate):

```bash
curl -sk https://litellm.<base_domain_name>/v1/models -H "Authorization: Bearer $LLM_API_KEY" \
  | python3 -c 'import json,sys; print("\n".join(m["id"] for m in json.load(sys.stdin)["data"]))'
```

You need `bge-base-en` (Layer 1) and `qwen3-vl-2b`; `internvl3-2b` is recommended for
OCR. Different names? Set `EMBEDDING_MODEL`, `QWEN_EMBEDDING_MODEL`,
`CATEGORY_MODELS` and `VLM_BACKENDS` to match.

### `bge-base-en` from the Inference Toolkit catalog

`bge-base-en` (`BAAI/bge-base-en-v1.5`) is in the Inference Toolkit catalog but is not
deployed by default. In your enterprise-ai-solutions checkout, add it to
`llm_services_autodeploy_models` in `env/<env>/config.agent-toolkit.yaml` and re-run:

```bash
./es_auto_installer.sh install agent-toolkit
```

### The vision-language models

Deploy `qwen3-vl-2b` and `internvl3-2b` with `model-manager` as shown in the README,
[Serve the vision models](../README.md#serve-the-vision-models) — including
`--env VLLM_CPU_SGL_KERNEL=0` and `--max-model-len=16384`, without which vLLM does not
start. Then check:

```bash
kubectl get llminferenceservice,pods -n llm-inference
# a model that does not become ready:
kubectl describe pods -n llm-inference -l app.kubernetes.io/name=qwen3-vl-2b | sed -n '/^Events:/,$p'
kubectl logs -n llm-inference <qwen3-vl-2b-kserve-pod> -c main --previous --tail=60
```

`Insufficient cpu` / `memory` in the Events means the node is full: each `vlm`
deployment requests 16 cores and 48 Gi unless you pass `--cpu` / `--memory`. To change
settings, `ES_ENV=local ./model-manager undeploy <name> --wait` and deploy again; the
weights stay on the model PVC.

### Optional: the second Layer 1 encoder

`qwen3-embedding-0-6b` (`Qwen/Qwen3-Embedding-0.6B`) is the 🧬 classifier, for
comparing encoders. Without it the UI marks it 🔴 and bge does the routing.

```bash
ES_ENV=local ./model-manager deploy --id Qwen/Qwen3-Embedding-0.6B --name qwen3-embedding-0-6b \
  --category embed --arg "--max-model-len=8192" --arg "--runner=pooling" \
  --env VLLM_CPU_KVCACHE_SPACE=2 --wait --wait-timeout 1800
```

- `--runner=pooling` — Qwen3-Embedding is a decoder architecture; this runs it as an
  embedding model.
- `--env VLLM_CPU_KVCACHE_SPACE=2` — a 2 GB KV cache, which fits the `embed`
  category's 16 Gi container and covers the 8k context.

### Models served outside the cluster

A model served by `vllm serve` elsewhere (CPU build) can be added to LiteLLM by hand
with the master key (`kubectl get secret -n litellm litellm-master-key -o
jsonpath='{.data.master_key}' | base64 -d`). Register it under the name the app expects;
encoders need `model_info.mode: embedding`:

```bash
# On the serving node
vllm serve Qwen/Qwen3-Embedding-0.6B --served-model-name qwen3-embedding-0-6b \
  --runner pooling --host 0.0.0.0 --port 8002 --dtype bfloat16   # float32 without AVX512-BF16/AMX

# Register it in LiteLLM
curl -sk -X POST https://litellm.<base_domain_name>/model/new \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'Content-Type: application/json' \
  -d '{"model_name": "qwen3-embedding-0-6b",
       "litellm_params": {"model": "hosted_vllm/qwen3-embedding-0-6b",
                          "api_base": "http://<serving-node>:8002/v1", "api_key": "none"},
       "model_info": {"mode": "embedding"}}'
```

Vision-language models are registered the same way, without `model_info.mode` (chat
is the default). The LiteLLM pod must be able to reach `<serving-node>:<port>`.
Confirm with `examples/example_client.sh` (step 3) or the `probe qwen` chat command.

> Models added through `/model/new` live in LiteLLM's database, not in Toolkit
> Manager's configuration. Re-check them after reinstalling the Inference Toolkit.

## 2. Allow the namespace to call LiteLLM

LiteLLM only admits mesh callers from `litellm_allowed_namespaces`. Add
`photo-qa-agent` there (`env/<env>/config.agent-toolkit.yaml`) and re-run
`./es_auto_installer.sh install agent-toolkit`. `deploy.sh` warns when it is missing;
`PATCH_LITELLM_AUTHZ=true` patches the policy directly as a temporary fix.

## 3. Deploy

```bash
# Kubernetes (in-cluster LiteLLM, route at photo-qa-agent.<base_domain_name>)
./deploy.sh                                     # or: ../../deploy-usecase.sh photo-qa-agent

# Docker (LiteLLM through the gateway; VERIFY_SSL=false and UI_PASSWORD go in
# config/agent-config.env)
LITELLM_URL=https://litellm.<base_domain_name>/v1 LITELLM_API_KEY=<key> \
  docker compose up --build -d
```

Useful extras:

| Need | Set |
|---|---|
| A LiteLLM virtual key instead of the master key | `LLM_API_KEY=<virtual-key>` (or `OPENAI_API_KEY`) |
| Your own sign-in password | `UI_PASSWORD=<password>` (user `UI_USERNAME`, default `demo`) |
| No sign-in (lab network only) | `UI_AUTH=false` |
| A different hostname | `INGRESS_HOST=<host>.<base_domain_name>` — not `inference.`, `keycloak.` or `grafana.` |
| Pre-built image | `AGENT_IMAGE=<registry>/photo-qa-agent:<tag> SKIP_BUILD=true` |
| Start chats on Qwen3-Embedding | `DEFAULT_ROUTER=qwen` |
| vLLM queue/KV stats in `metrics` | `VLLM_METRICS_URLS=vl=http://<svc>:<port>/metrics,…` |

## 4. Verify

```bash
kubectl -n photo-qa-agent get pods,httproute,securitypolicy
curl -sk https://photo-qa-agent.<base_domain_name>/health     # {"status":"ok"}
# or without the gateway:
kubectl -n photo-qa-agent port-forward svc/photo-qa-agent 8084:8084
curl -s http://localhost:8084/health
```

Open the UI, sign in, and check the welcome card: every model you expect should be
🟢. Then ask the same image a scene question and a text-reading question and watch the
router card change model. The first turn on each encoder pays a one-off warm-up.

## 5. Scale and limits

- Keep `agent.replicaCount: 1` — a Chainlit chat lives in one process over a
  websocket, and the HTTPRoute has no session affinity.
- The pod itself is light (no inference); the answer time is the VLM's on CPU, which is
  why the route allows 900 s per request (`httpRoute.timeout`).
- Uploaded images live in an `emptyDir` (`/app/.files`, 512 Mi) and are lost on
  restart, like the chat itself.
- `metrics` reads the **node's** CPU from `/proc`, but lists only the container's own
  processes. Pod and node tables need `kubectl`, which the image does not ship and the
  pod has no API token for — run the app on a deploy node (see README, *Local
  Development*) for those.

## Uninstall

```bash
helm uninstall photo-qa-agent -n photo-qa-agent
kubectl delete namespace photo-qa-agent
# Docker:
docker compose down
```
