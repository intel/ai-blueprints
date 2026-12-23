# Deploying FineTuning-as-a-Service

This guide installs FineTuning-as-a-Service on a cluster where Toolkit Manager
has already installed the `inference` layer (Intel® Inference Toolkit).

- [1. Check the platform](#1-check-the-platform)
- [2. GPUs for training](#2-gpus-for-training)
  - [2a. GPU nodes in this cluster](#2a-gpu-nodes-in-this-cluster)
  - [2b. Separate GPU cluster](#2b-separate-gpu-cluster)
- [3. Configure](#3-configure)
- [4. Deploy](#4-deploy)
- [5. Verify](#5-verify)
- [Troubleshooting](#troubleshooting)

## 1. Check the platform

FineTuning-as-a-Service runs on what Toolkit Manager installs, as it is. It
installs no platform component and changes none. A few settings it needs are
not Toolkit Manager's defaults, so the operator sets them in the Toolkit Manager
environment (`env/<name>/` in its checkout), at platform install time or later
with the component installs below.

### Platform settings this blueprint needs

| Needed for | Toolkit Manager setting | File in `env/<name>/` | Default |
|---|---|---|---|
| LiteLLM: semantic router, model registration, Q&A generation | `auth_type: "litellm_vkey"`, or `litellm_enabled: true` | `config.inference.yaml` | off |
| Langfuse: trace import | `langfuse_enabled: true` (comes with LiteLLM) | `config.inference.yaml` | on with LiteLLM |
| LiteLLM admits the API and Data Prep | `finetuning-api` and `dataprep` in `litellm_allowed_namespaces` | `config.inference.yaml`, or `config.agent-toolkit.yaml` when that layer is installed (its list replaces the inference one) | not listed |
| Sign-in: Keycloak, realm `platform` | `keycloak_enabled: true` | `global_config.yaml` | on |
| Databases: three in the shared PostgreSQL | three entries in `postgresql_databases` | `global_config.yaml` | not listed |
| Datasets and trained adapters: an S3 user and bucket in the shared object store | one entry in `object_store_consumers` | `global_config.yaml` | not listed |
| A registry the image builds push to | `kubernetes_registry_enabled: true` (read only when Toolkit Manager creates the cluster), or `finetune_registry` in `finetune-config.cfg` | `global_config.yaml` | off |
| GPUs in this cluster (local training) | the NVIDIA GPU Operator, installed only with `rack_scale_enabled: true` and NVIDIA GPUs; otherwise train on a separate GPU cluster ([2b](#2b-separate-gpu-cluster)) | `global_config.yaml` | off |
| Model store for served models, on a multi-node cluster | a `ReadWriteMany` storage class (every deployed model mounts the one store). The deploy picks `ReadWriteMany`, or `ReadWriteOnce` on `local-path`, like the platform's own model store; `finetune_model_store_access_mode` overrides it | `finetune-config.cfg` (`finetune_model_store_class`) | default class |
| A chat model for Q&A generation | `./model-manager deploy <model>` (or `llm_services_autodeploy_models`) | — | none |
| The semantic router's embedding model | nothing: the deploy runs `./model-manager deploy bge-base-en` when it is not served (or list it in `llm_services_autodeploy_models`) | `config.inference.yaml` | not deployed |
| Gated base models | `HF_TOKEN` when running `./model-manager deploy` (Secret `llm-inference/hf-token`) | — | none |
| *Optional:* importing LiteLLM traffic from Langfuse as training data | a one-line change in the Toolkit Manager checkout, not a setting: see [Langfuse trace import: LiteLLM message logging](#langfuse-trace-import-litellm-message-logging) | `ext/*/roles/litellm/tasks/install.yaml` | messages redacted |

Either routing mode works, and the default TLS mode (`selfsigned`) is fine.
`litellm_route_timeout` (default 600 s) already covers long uploads.

**`config.inference.yaml`** (with the `agent-toolkit` layer, put
`litellm_allowed_namespaces` in `config.agent-toolkit.yaml` instead, keeping
the entries it already has):

```yaml
auth_type: "litellm_vkey"          # LiteLLM and Langfuse (or litellm_enabled: true)

# Who may call LiteLLM in-cluster (Istio policy litellm-ingress): the
# platform's own entries, plus this use case's API and Data Prep.
litellm_allowed_namespaces:
  - envoy-gateway-system
  - litellm
  - model-manager
  - finetuning-api
  - dataprep
```

**`global_config.yaml`**: this use case's databases and S3 user.

Toolkit Manager has no setting for extra entries, so each list is written out
whole: copy the default entries from `roles/postgresql/defaults/main.yaml` and
`roles/object_store/defaults/main.yaml` of **your** checkout (shown here from
Toolkit Manager `main` of 26 November 2026), then add this use case's. After a
Toolkit Manager upgrade, compare them again: a default entry left out is a
platform service without its database or bucket.

```yaml
postgresql_databases:
  # Toolkit Manager's own entries (copied from roles/postgresql/defaults/main.yaml)
  - name: keycloak
    user: keycloak
  - name: litellm
    user: litellm
    enabled: "{{ auth_type | default('jwt') == 'litellm_vkey' or litellm_enabled | default(false) | bool }}"
  - name: langfuse
    user: langfuse
    enabled: "{{ (auth_type | default('jwt') == 'litellm_vkey' or litellm_enabled | default(false) | bool) and langfuse_enabled | default(true) | bool }}"
  # FineTuning-as-a-Service: each gets Secret <name>-db-secret in its namespace
  - {name: finetuning-dataprep, user: finetuning-dataprep, target_namespace: dataprep}
  - {name: finetuning-api, user: finetuning-api, target_namespace: finetuning-api}
  - {name: finetuning-engine, user: finetuning-engine, target_namespace: finetuning-engine}

object_store_consumers:
  # Toolkit Manager's own entries (copied from roles/object_store/defaults/main.yaml)
  - name: loki
    access_key: "{{ object_store_loki_access_key }}"
    secret_key: "{{ object_store_loki_secret_key }}"
    buckets: "{{ object_store_loki_buckets }}"
  - name: tempo
    access_key: "{{ object_store_tempo_access_key }}"
    secret_key: "{{ object_store_tempo_secret_key }}"
    buckets: "{{ object_store_tempo_buckets }}"
  - name: langfuse
    access_key: "{{ object_store_langfuse_access_key }}"
    secret_key: "{{ object_store_langfuse_secret_key }}"
    buckets: "{{ object_store_langfuse_buckets }}"
  # FineTuning-as-a-Service. Choose the secret key once (e.g. openssl rand -hex 24)
  # and put the same value in finetune-config.cfg as finetune_object_store_secret_key:
  # the platform's credentials Secret lists only its own consumers.
  - name: finetuning
    access_key: finetuning
    secret_key: "<your secret key>"
    buckets: [finetuning-dataprep]
```

Then apply them, from the Toolkit Manager checkout:

```bash
./toolkit_manager.sh install litellm --env <name>      # LiteLLM settings
./toolkit_manager.sh install postgresql --env <name>   # the three databases
./toolkit_manager.sh install seaweedfs --env <name>    # the S3 user and bucket (rolls the shared store)
TKM_ENV=<name> ./model-manager deploy <chat model>     # if no chat model is served yet
```

On a new platform, set them before `./toolkit_manager.sh install inference`
instead. Older checkouts call the installer `./es_auto_installer.sh`; it takes
the same commands. With `enforce_pss: true` (the default), the PostgreSQL
install labels `dataprep`, `finetuning-api` and `finetuning-engine` Pod
Security `restricted`; every pod this use case runs there meets it.

The deploy checks each of these and stops with a message naming the setting
when one is missing.

Then, from the machine you will deploy from:

```bash
kubectl -n envoy-gateway-system get gateway eg-gateway   # the base domain (https-apex listener)
kubectl -n keycloak get statefulset keycloak             # Keycloak
kubectl -n keycloak get keycloakrealmimport platform-realm  # the platform realm (#61)
kubectl get crd llminferenceservices.serving.kserve.io   # KServe, which serves the models
kubectl -n litellm get deploy litellm                    # LiteLLM
kubectl -n langfuse get deploy langfuse-web              # Langfuse
kubectl -n dataprep get secret finetuning-dataprep-db-secret             # the three databases
kubectl -n finetuning-api get secret finetuning-api-db-secret
kubectl -n finetuning-engine get secret finetuning-engine-db-secret
kubectl -n monitoring get secret object-store-credentials                # the object store
kubectl get storageclass local-path
kubectl -n kube-system get svc registry                  # in-cluster registry
```

FineTuning-as-a-Service needs no model of its own to install. The semantic
router's embedding model is the platform's catalog model `bge-base-en`: the run
uses it when it is served already, and otherwise deploys it with `model-manager`
from the Toolkit Manager checkout (`toolkit_manager_dir`, default
`~/toolkit-manager`, and `toolkit_manager_env` in `finetune-config.cfg`). Base models for training are pulled by the GPU
cluster, and for serving into the model store (`finetuning-model-store`,
200 GiB by default) the first time each is deployed. Models are served on the
inference toolkit catalog's default vLLM CPU runtime (`vllm-openai-cpu`
0.28.0).

If the registry is missing, set `finetune_registry` to a registry the cluster
can pull from and that the in-cluster BuildKit jobs can push to.

Either routing mode works: the deploy publishes the use case with Toolkit
Manager's gateway role, on `finetuning-as-a-service.<base domain>` in the
default subdomain mode, or under `/finetuning-as-a-service` on the apex host in
path mode (not tested yet). Below, `<host>` is that host.

### Langfuse trace import: LiteLLM message logging

*Optional. Everything else works without it.*

The platform's LiteLLM sends every request to Langfuse, but with the prompts
and replies replaced by `redacted-by-litellm` (`turn_off_message_logging: true`,
added to Toolkit Manager's inference layer as hardening). Such traces hold no
conversation, so the **Import from Langfuse** page skips them and says why.
Toolkit Manager has no setting for this, so to import LiteLLM traffic, change
the one line in the Toolkit Manager checkout **before** installing (or
re-applying) LiteLLM:

```bash
cd <toolkit-manager checkout>
f=$(ls ext/*/roles/litellm/tasks/install.yaml)   # ext/enterprise.ai-inference/ on main, ext/inference-toolkit/ on release-2.0
sed -i 's/turn_off_message_logging: true/turn_off_message_logging: false/' "$f"
grep -n turn_off_message_logging "$f"            # must show: false
./toolkit_manager.sh install litellm --env <name>
```

On a platform where LiteLLM is **already installed**, that install leaves the
running release alone unless `litellm_reconcile: true` is set in
`env/<name>/config.inference.yaml` (default `false`). Set it, run the install,
then set it back (or remove it). The upgrade restarts LiteLLM.

**Then re-apply Langfuse.** The LiteLLM upgrade drops the Langfuse keys that
the Langfuse install had added to it (`envFrom: langfuse-api-keys`). Without
them LiteLLM sends its traces to Langfuse's public cloud
(`https://cloud.langfuse.com`, refused there with 401) instead of the
platform's Langfuse, and with message logging on, those requests carry the
prompts. Re-running the Langfuse install puts the keys back:

```bash
./toolkit_manager.sh install langfuse --env <name>
```

Check all three:

```bash
kubectl -n litellm get configmap litellm-config -o yaml | grep turn_off_message_logging   # false
kubectl -n litellm get deploy litellm -o jsonpath='{.spec.template.spec.containers[0].envFrom}'; echo   # lists langfuse-api-keys
kubectl -n litellm logs deploy/litellm --since=10m | grep -c cloud.langfuse.com   # 0
```

Before you do it:

- **Privacy.** It records the prompts and replies of *all* traffic through
  LiteLLM in Langfuse, not only this use case's. It undoes part of the
  platform's hardening ([intel/enterprise-inference#77](https://github.com/intel/enterprise-inference/pull/77)),
  so it is the operator's decision.
- **Upgrades.** Toolkit Manager never resets an existing checkout on install,
  so the change stays. `./toolkit_manager.sh init <layer> --upgrade` moves the
  checkout to a newer revision: make the change again after every upgrade, and
  check it with the `grep` above.
- Applications that send their own traces to Langfuse (with its SDK) are not
  affected: their traces import without this change.

This use case reads Langfuse version 4 (events-only mode) through
`/api/public/v2/observations`. That version serves no score list, so the
import page's score filter is unavailable there; the annotation-queue filter
works.

### What the platform must get right

FineTuning-as-a-Service uses the platform's LiteLLM, Langfuse and Envoy Gateway
as they are. Some of their settings decide whether it works, and they are the
platform's to change:

| Setting | Why it matters | Check |
|---|---|---|
| A request timeout on LiteLLM's route | Toolkit Manager sets it from `litellm_route_timeout` (default 600 s). A shorter one cuts off long chat replies. | `kubectl -n litellm get backendtrafficpolicy -o yaml \| grep -A2 timeout` |
| Langfuse's ClickHouse memory | When ClickHouse is OOM-killed, every trace query fails and the *Import from Langfuse* page answers 502 ("Langfuse is failing"). | `kubectl -n langfuse get pods` shows no restarts |
| LiteLLM replicas | Applying a semantic route restarts LiteLLM (see [implementation](implementation.md#semantic-routing)); with one replica the gateway is down for every client for 1–2 minutes. | `kubectl -n litellm get deploy litellm` |

Models the platform registers in LiteLLM without a `mode` count as chat models,
so they can be a router's fallback.

## 2. GPUs for training

The engine has no GPU itself: it turns each training request into one
Kubernetes Job on a GPU node. `finetune_train_mode: auto` (the default) uses a
separate GPU cluster when `finetune_train_kubeconfig` is set, and this cluster's
GPU nodes otherwise. With neither, the deploy stops and says why;
`finetune_engine_enabled: false` installs everything except training.

### 2a. GPU nodes in this cluster

Nothing to prepare beyond GPU nodes with the NVIDIA GPU Operator. The deploy:

- finds the GPU nodes by the GPU Operator's label `nvidia.com/gpu.present=true`;
- creates the training namespace (`finetune_train_namespace`, default `ftaas`)
  in the mesh with Pod Security `baseline`, and the engine's Role there plus a
  ClusterRole to read nodes;
- creates the shared work volume on `ceph-filesystem`
  (`finetune_train_pvc_storage_class`), and stops if that class is missing;
- points the training pod at Data Prep's in-cluster Service and gives it the
  proxy of the shell running the deploy.

To cap how many GPUs training may take, add a ResourceQuota to the namespace
(example below); the engine reads it and never runs more jobs at once than it
allows.

### 2b. Separate GPU cluster

For testing, or when the GPUs live in another cluster. The engine creates the
Jobs there with a kubeconfig, and the training pod comes back to this cluster's
Files API through the ingress. The GPU cluster's administrator prepares:

1. **A namespace** (default `ftaas`) with a GPU quota. The engine reads the
   quota and runs no more jobs at once than it allows, so a shared cluster with
   one free GPU gets one job at a time instead of jobs stuck `Pending`:

   ```yaml
   apiVersion: v1
   kind: ResourceQuota
   metadata: {name: ftaas-quota, namespace: ftaas}
   spec:
     hard: {requests.nvidia.com/gpu: "1", requests.cpu: "32", requests.memory: 256Gi, pods: "20"}
   ```

   Each training pod asks for 1 GPU, 8–16 CPU and 48–96 GiB of memory
   (`finetune_engine_train_*` in `vars/finetune-plugin-vars.yml`); a LimitRange
   there must not cap pods below that. Training pods need nothing privileged,
   so the namespace can enforce Pod Security `baseline`
   (`pod-security.kubernetes.io/enforce=baseline`); `restricted` does not work,
   the training image runs as root. GPU nodes need the label
   `nvidia.com/gpu.present=true` (the NVIDIA GPU Operator sets it).
2. **A kubeconfig** for a ServiceAccount there with exactly these rights. Keep
   it mode 0600; it is copied into a Secret and never passed on a command line.
   Its `server:` must be reachable from this cluster's pods.

   ```yaml
   apiVersion: rbac.authorization.k8s.io/v1
   kind: Role
   metadata: {name: ftaas-engine, namespace: ftaas}
   rules:
   - apiGroups: ["batch"]
     resources: ["jobs"]
     verbs: ["create", "get", "list", "watch", "delete"]
   - apiGroups: [""]
     resources: ["pods", "pods/log"]
     verbs: ["get", "list", "watch"]
   - apiGroups: [""]
     resources: ["pods/exec"]          # cancelling a job, reading its result file
     verbs: ["create", "get"]          # get: exec over websockets (recent Kubernetes)
   - apiGroups: [""]
     resources: ["configmaps", "secrets"]
     verbs: ["create", "get", "list", "delete"]
   - apiGroups: [""]
     resources: ["persistentvolumeclaims"]
     verbs: ["create", "get"]
   - apiGroups: [""]
     resources: ["resourcequotas", "limitranges", "events"]
     verbs: ["get", "list"]
   ---
   apiVersion: rbac.authorization.k8s.io/v1
   kind: ClusterRole
   metadata: {name: ftaas-engine-nodes}
   rules:
   - apiGroups: [""]
     resources: ["nodes"]               # GPU model and memory, from the node labels
     verbs: ["get", "list"]
   ```

   Bind both to the ServiceAccount. Check with
   `kubectl --kubeconfig <file> -n ftaas auth can-i create pods --subresource=exec`
   (`auth can-i create pods/exec` tests a pod *named* `exec` and says no).
3. **A ReadWriteMany storage class** for the shared work volume (default
   `ceph-filesystem`; `finetune_train_pvc_storage_class`). It holds the
   Hugging Face cache, so later runs skip the base-model download.
4. **Network, in both directions:**
   - The training pod fetches its dataset from, and uploads the model to, this
     cluster's Files API at `https://<host>/finetuning-as-a-service/v1/files`.
     Those requests carry no browser session. The pod presents a per-job token
     the Fine-Tuning API signed for the job's owner, good only for that job's
     files and its model upload; nothing about its address needs configuring.
   - The GPU cluster's DNS has no record for this cluster's host, so the pod
     resolves it to `finetune_files_api_ip` itself. Use the address the ingress
     is reachable on from there. On a single-node cluster that is the node's own
     address, and it changes if the node is rebuilt.
   - GPU nodes usually reach Hugging Face through a proxy:
     `finetune_train_https_proxy`, and `finetune_train_no_proxy` **must** list
     `<host>` and `finetune_files_api_ip` by name and address. A CIDR
     alone does not cover the host name the pod connects to.
   - Test from a pod on a GPU node, with the host name rather than the bare
     address: the gateway picks its certificate by name (SNI) and drops a TLS
     connection that names none, which looks like a firewall but is not.

     ```bash
     curl -k --noproxy '*' --resolve <host>:443:<finetune_files_api_ip> \
       https://<host>/finetuning-as-a-service/dataprep/health      # {"status":"healthy"}
     ```
   - The training image is pinned by digest (`finetune_engine_train_image`,
     about 14 GB). Pre-pull it on the GPU nodes, or the first job spends its
     time downloading it.
5. **TLS:** the ingress certificate is typically self-signed, so
   `finetune_files_api_tls_verify` defaults to `"false"`. Set it to a CA bundle
   path inside the training image once the certificate comes from a CA.

## 3. Configure

```bash
cd usecases/finetuning-as-a-service
cp finetune-config.cfg.example finetune-config.cfg
```

Set `finetune_object_store_secret_key` to the secret key you chose for the
`finetuning` entry of `object_store_consumers` (step 1), and fill in the
training block (step 2) if it applies. Set `toolkit_manager_dir` and
`toolkit_manager_env` when the checkout is not `~/toolkit-manager` or has more
than one environment. Every other key can stay as shipped. Keep values quoted: an unquoted empty value
becomes YAML null.

## 4. Deploy

```bash
./deploy.sh --dry-run    # validates the config and playbooks, changes nothing
./deploy.sh
```

The run, in order:

1. Reads the platform's settings from the cluster and resolves the secrets
   (generated on the first run, then reused).
2. Lets containerd on this node pull from the in-cluster registry over HTTP.
   This writes one file under `/etc/containerd/certs.d` with sudo, once; pass
   `-K` if sudo asks for a password.
3. Builds the five images in-cluster with BuildKit.
4. Publishes the serving profile and creates the model store in
   `finetuning-models`.
5. Converges its two clients (with Toolkit Manager's Keycloak helper) and the group `finetuning-users` in the
   `platform` realm of the shared Keycloak that Toolkit Manager
   installed. The run stops if that Keycloak or the realm is missing; it never
   installs either.
6. Deploys Data Prep, the embedding model (with `model-manager`, when needed), the
   engine, the API and the UI.
7. Publishes its routes on the platform gateway, with the sign-in policy, and
   checks that an unsigned-in browser is sent to the `platform` realm.

A first install takes 20–40 minutes, mostly image builds and the embedding
model download. A full re-run rebuilds the images (fast, from the BuildKit
cache) and upgrades every release in place; `--tags <component>` redeploys just
one, and `--skip-tags build` skips the builds.

From the repository root, `./deploy-usecase.sh finetuning-as-a-service` runs the
same script.

## 5. Verify

```bash
H=finetuning-as-a-service.$(kubectl -n envoy-gateway-system get gateway eg-gateway \
  -o 'jsonpath={.spec.listeners[?(@.name=="https-apex")].hostname}')   # path mode: drop the prefix

# Unauthenticated: the UI redirects to the login, the APIs refuse.
curl -sk -o /dev/null -w '%{http_code}\n' --noproxy '*' "https://$H/finetuning-as-a-service/ui"        # 302
curl -sk -o /dev/null -w '%{http_code}\n' --noproxy '*' "https://$H/finetuning-as-a-service/v1/models"  # 401

# The engine answers and the API can get a token for it (engine enabled only).
kubectl -n finetuning-api exec deploy/finetuning-service -- \
  sh -c 'curl -s -o /dev/null -w "%{http_code}\n" "$NVIDIA_API_URL/docs"'                  # 200

# The routes and their sign-in policy are accepted by the gateway.
kubectl -n finetuning-api get httproute,securitypolicy

# The serving profile is published, and the embedding model is Ready
# (model-manager registers it with LiteLLM).
kubectl -n finetuning-models get configmap finetuning-serving
kubectl -n llm-inference get llminferenceservice bge-base-en
```

Then sign in at `https://<host>/finetuning-as-a-service/ui`, upload a small JSONL
dataset (`{"messages":[{"role":"user",...},{"role":"assistant",...}]}` per
line), start a job on a small base model, and deploy the result. The job page
shows each phase (downloading, preparing, training with step counts,
uploading the LoRA adapter), and the deployed model appears in LiteLLM's model
list once it answers. The first deployment of a base model downloads it from
Hugging Face through the site proxy into the model store; later ones start from
there.

## Upgrading an install that used APISIX

Earlier versions signed people in with an APISIX gateway of their own, against
a realm `finetuning`, and served models with a vLLM chart of their own. A run
of this version moves the install over and removes those:

- The routes move to the platform gateway (`--tags routes`), and the APISIX
  release and namespace `auth-apisix` are removed at the end of the run.
- People sign in through the `platform` realm. Their accounts in the realm
  `finetuning` do not move with them: add each person to the group
  `finetuning-users` in the `platform` realm (or federate the directory there).
  Jobs, files and models stay with the user name they were created under, so
  use the same user names. The realm `finetuning` is left alone; delete it in
  the Keycloak admin console once nobody needs it.
- The router's encoder is now the platform's `bge-base-en`. Remove the old
  release `vllm-bge-embedding` and its volume by hand
  (`helm uninstall vllm-bge-embedding -n finetuning-models --no-hooks`).
- Models deployed from the UI by the old version are Helm releases; remove them
  with Undeploy before the upgrade, or with `helm uninstall <release> -n
  finetuning-models` after it, and deploy them again.

## Troubleshooting

**The run stops at "no GPU nodes to train on"** — this cluster has no node
labelled `nvidia.com/gpu.present=true` and `finetune_train_kubeconfig` is empty.
With GPU nodes in this cluster, check `kubectl get nodes -L nvidia.com/gpu.present` and the GPU
Operator (`kubectl -n gpu-operator get pods`). Otherwise use
[2b](#2b-separate-gpu-cluster), or set `finetune_engine_enabled: false`.

**The run stops at `Validate Required Configuration`** — one of the engine URL,
token URL or client id is blank. The shipped values point at the bundled engine
and the shared Keycloak; restore them unless you use an external engine.

**`containerd` task fails with `sudo: a password is required`** — re-run with `-K`.

**Training jobs fail at file download or upload.** The pod reaches the Files API
through this cluster's ingress, so check:

- **Wrong address.** A stale `finetune_files_api_ip` and an untrusted
  certificate raise the same `CERTIFICATE_VERIFY_FAILED`, because the old host
  usually still answers with some other certificate. Look at the subject:
  `openssl s_client -connect <ip>:443 -servername <host> </dev/null | openssl x509 -noout -subject`.
  Anything other than the platform's certificate for the base domain means
  wrong address.
- **401.** Data Prep rejected the job token: it expired (the job outlived
  `DATAPREP_JOB_TOKEN_TTL`, default 8 days), or the API and Data Prep hold
  different `files_job_token_secret` values. `kubectl logs -n dataprep
  deploy/data-prep-backend | grep "job token"` says which.
- **403.** The token is valid but the request is outside the job's scope, e.g.
  a file that is not the job's training or validation file.
- **403 on upload only.** The upload went through the proxy: add the host and
  address to `finetune_train_no_proxy`.

**The engine is unreachable from the API.** `kubectl logs -n finetuning-api
deploy/finetuning-service` and the curl in [Verify](#5-verify). The config keys
map to the pod's `NVIDIA_API_URL`, `NVIDIA_KEYCLOAK_TOKEN_URL`,
`NVIDIA_KEYCLOAK_CLIENT_ID` and `NVIDIA_KEYCLOAK_CLIENT_SECRET`.

**Training jobs stay `pending` or the engine logs `Forbidden`.** The GPU
cluster's kubeconfig lacks a right from [step 2b](#2b-separate-gpu-cluster).
Without `resourcequotas` the engine assumes the node's full GPU count and jobs
wait `Pending` for GPUs the quota does not grant; without `pods/exec`, cancel
does nothing.

**The deployment page says "Could Not Read Deployment Status" (timeout).** The
API reaches the Kubernetes API server on its real port, 6443 by default, not
the `kubernetes` Service's 443: NetworkPolicies see the endpoint after the
Service address is translated. Set `networkPolicy.egress.apiServerPorts` in
the API chart if your API server listens elsewhere.

**A model deployment fails pulling its init image.** The adapter is fetched
with the Data Prep image from `finetune_registry` (`fetch.image` in the serving
profile), so the inference namespace must be able to pull from that registry.

**A model deployment stops at "Download the base model".** The
`fetch-base-model` init container downloads it from Hugging Face through the
proxy of the shell that ran the deploy (`proxy` in the serving profile). Its
log says why: `kubectl -n finetuning-models logs <pod> -c fetch-base-model`.
`Disk quota exceeded` or `No space left` means the model store is full; delete
base models nobody serves from it, or give `finetune_model_store_size` more.

**A deployed model is slow (about 2 tokens/s).** vLLM binds its CPU threads to
the cores the NRI balloon gives the pod (`finetune_serving_balloon`, the same
policy as the platform's models). Without the platform's NRI balloons
DaemonSet the pod has no cores of its own and vLLM's automatic binding can end
up on none: check `kubectl -n kube-system get ds nri-resource-policy-balloons`
and the `OpenMP thread binding` lines of the model's log. A 3B model on 12
cores gives roughly 8 tokens/s.

**Chat replies stop after about 15 seconds, and those requests are missing from
LiteLLM's Logs.** The platform's LiteLLM route has no request timeout, see
[What the platform must get right](#what-the-platform-must-get-right). Envoy's
access log shows `UT` / `response_timeout` at 15000 ms. LiteLLM logs a streamed
reply only once it completes, which a cut stream never does.

**LiteLLM restarts every few minutes after a semantic route was applied.** The
router embeds its utterances when LiteLLM starts. If the embedding model does
not answer through LiteLLM, those calls hang and the liveness probe kills the
pod. The API now checks the encoder before it applies a route; for an older
setup, check that the embedding model's `api_base` in LiteLLM is a full
`*.svc.cluster.local` name (a short `<service>.<namespace>` name goes to the
proxy).

**"No other chat model is deployed" on the routing panel.** A router needs a
second chat model to send unmatched prompts to. Any LiteLLM model whose
`model_info.mode` is `chat` or unset counts; embedding models and routers do
not.

**Import from Langfuse answers 502.** Langfuse itself failed; the message says
"Langfuse is failing". Check `kubectl -n langfuse get pods`, usually its
ClickHouse.

**A deployed model cannot be removed** (stuck `Removing`) —
`kubectl -n finetuning-models get llminferenceservice`; its Deployment and
Service go with it. If LiteLLM still lists the model, delete it in LiteLLM's UI.

**PVCs `Pending`** — `kubectl get sc` should list `local-path`; check
`kubectl get pods -n local-path-storage`.

**Proxy errors from your own curl** — quote it: `--noproxy '*'`. Unquoted, the
shell expands the `*` and the request goes to the proxy.
