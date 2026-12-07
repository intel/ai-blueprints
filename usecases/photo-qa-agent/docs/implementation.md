# Implementation

## The problem this app solves

No single small vision-language model is best at every kind of image question:
one describes scenes well, another reads text more reliably, another returns usable
bounding boxes. This app works out what *kind* of question each turn asks and sends
it to the model that fits, through one OpenAI-compatible endpoint (on Intel® Agent
Toolkit, LiteLLM from Intel® Inference Toolkit), addressing each model **by its
LiteLLM name**.

Two choices shape it:

1. **Only the latest question is classified.** A chat resends its history every
   turn; classifying that whole history would let the first question decide the
   label for the rest of the conversation. Classifying the current question alone
   is what sends "describe this" and "read the text on it", asked about the same
   image, to different models.
2. **The routing runs in the app, not in the model gateway.** Gateway-side routers
   exist (LiteLLM has a semantic `auto_router`), but running Layer 1 here
   - shows every decision on the router card: category, per-category similarity,
     decision latency and the model chosen;
   - lets each chat switch encoders, so the two classifiers can be compared on the
     same question;
   - keeps a fallback chain per category (`CATEGORY_MODELS`: the first model LiteLLM
     actually serves wins);
   - needs no router configuration on the platform — the blueprint only consumes
     LiteLLM.

## Turn flow (`src/app.py`)

1. Commands (`router`, `metrics`, `probe`, …) are handled and return.
2. Uploaded images become base64 data URIs, downscaled to `IMAGE_MAX_PX` — vLLM
   pods need no egress, and CPU prefill scales with pixels. Follow-up questions
   reuse the most recent image through the history (`KEEP_IMAGE_TURNS`).
3. **Layer 1** (`layer1.classify`) labels the question text.
4. **Layer 2** (`layer1.pick_backend`) maps the category to the first of its
   `CATEGORY_MODELS` LiteLLM lists; failing that, the first served `VLM_BACKENDS`
   model. Nothing between label and model is random.
5. The router card is posted. A retrieval model (`EMBED_BACKENDS`) returns the query
   embedding; any other model gets the history (`gateway.trim_history` keeps only the
   newest `KEEP_IMAGE_TURNS` images) and streams its answer under the card.
6. Timings (TTFT, total, tokens, decode rate) and the host's CPU/memory over the turn
   are appended, and the turn is recorded for `routes` / `metrics`.

The stream is drained by a background task from the moment response headers arrive,
so updating the card does not inflate the measured time-to-first-token.

## Layer 1 (`src/layer1.py`)

Two embedding classifiers, chosen per chat session:

| Key | Encoder | Notes |
|---|---|---|
| `bge` (default) | `bge-base-en` (`BAAI/bge-base-en-v1.5`) | 110M parameters, English, 768-d |
| `qwen` | `qwen3-embedding-0-6b` (`Qwen/Qwen3-Embedding-0.6B`) | 0.6B parameters, multilingual; optional |

Both use the same `CategoryRouter` (`src/category_router.py`) over the same example
questions; only the encoder differs:

- **Warm-up, once per encoder per process:** the 46 example questions (8–10 per
  category, `CATEGORIES` in `category_router.py`) are embedded in one batch
  (`EMBED_FIT_TIMEOUT`).
- **Per question:** one embedding call (`CLASSIFIER_TIMEOUT`); each category scores as
  its single closest example by cosine similarity (1-NN), and the best category wins.
- **No signal:** a best score under the encoder's threshold (`EMBED_THRESHOLD`,
  `QWEN_EMBED_THRESHOLD`), or any error, falls through to keyword matching (the
  category with the most keyword hits, only when it strictly leads), then to
  `GENERAL`. Layer 1 never fails a turn.

The router card shows every category's score, which is the tool for tuning a
threshold: encoders spread cosine scores differently, so a floor that suits bge need
not suit Qwen3-Embedding. `QWEN_EMBED_QUERY_PREFIX` optionally adds Qwen3-Embedding's
instruction prefix to the question (not to the examples).

## The classifier (`src/category_router.py`)

Pure Python, no numpy: about 46 dot products of 768 floats per question. To change
what a category means, edit its `examples` (what is embedded) and `keywords` (the
offline fallback) in `CATEGORIES`; adding a category also needs a `CATEGORY_MODELS`
entry. After changing examples, check the thresholds again with the router card's
Similarity row.

## Modules

| File | Role |
|---|---|
| `main.py` | Entry point: sets Chainlit's app root and bind address, runs Chainlit |
| `app.py` | Chainlit handlers: session, commands, the turn |
| `config.py` | Every setting, from the environment |
| `layer1.py` | The two classifiers, `classify` (embedding calls), `pick_backend` |
| `category_router.py` | Categories, example questions, keywords; nearest-example scoring |
| `gateway.py` | OpenAI client for LiteLLM, image prep, history trimming, streaming, retrieval turn, encoder probe |
| `telemetry.py` | `/proc` + sysfs host stats, vLLM `/metrics` scraping, optional `kubectl top`, machine description |
| `ui.py` | Markdown renderers (pure functions) |

## Security notes

- The LiteLLM key lives only in the Kubernetes Secret (or your shell environment for
  Docker); `config/agent-config.env` is committed and holds no key. Prefer a LiteLLM
  virtual key to the master key `deploy.sh` falls back to.
- TLS verification is on by default; `VERIFY_SSL=false` is an explicit opt-out.
- Uploads are limited to images, 4 files, 25 MB (`src/.chainlit/config.toml`).
- Uploads and the conversation stay in the session only (an `emptyDir` and process
  memory). On the platform side, LiteLLM's default Langfuse tracing records every
  request, images included — see the README, *Data and privacy*.
- The HTTPRoute opts out of the gateway's LiteLLM-key check (browsers cannot send
  one), so the Chainlit sign-in is the UI's only access control. `deploy.sh` therefore
  generates a `UI_PASSWORD` unless one is given; `UI_AUTH=false` removes it, after
  which anyone who reaches the hostname spends LiteLLM capacity.
- The pod runs under Pod Security `restricted` (UID/GID 10001, all capabilities
  dropped, seccomp `RuntimeDefault`) with a read-only root filesystem, and its
  ServiceAccount mounts no API token.
