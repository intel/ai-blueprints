# 📷 Photo-QA Agent
### on Intel® Agent Toolkit

Ask questions about a photo — describe it, read its text, locate objects in it —
answered entirely on **Intel® Xeon® CPUs** through LiteLLM (Intel® Inference Toolkit).

Each turn, **Layer 1** labels only your latest question with one of five
categories — `SCENE_UNDERSTANDING`, `OCR`, `GROUNDING`, `RETRIEVAL`, `GENERAL` —
and the category picks the model that answers:

| Stage | Model | Runs on |
| --- | --- | --- |
| Classify (📐 embeddings, default) | `bge-base-en` (BAAI/bge-base-en-v1.5) | Xeon CPU |
| …or classify (🧬 embeddings) | `qwen3-embedding-0-6b` (Qwen3-Embedding-0.6B) | Xeon CPU |
| Scene, grounding, general | `qwen3-vl-2b` (Qwen3-VL-2B-Instruct) | Xeon CPU |
| OCR | `internvl3-2b` (InternVL3-2B-Instruct) | Xeon CPU |
| Retrieval | `qwen3-vl-embedding-2b` (Qwen3-VL-Embedding-2B) | Xeon CPU |

**The point of the demo:** keep the same image, change the question, and watch
the serving model change underneath you. Every turn prints the routing decision
first — which classifier, which category, how it was decided, how long it took —
and the answer streams underneath it.

Attach an image (📎), ask something, then ask something of a
different kind. Type `help` for the command list.
