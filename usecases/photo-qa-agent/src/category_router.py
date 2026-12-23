# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Layer 1 category classifier: which kind of image question is this?

A small nearest-example classifier, pure Python (no numpy):

* every category has a handful of example questions; they are embedded once
  per encoder (`embedding_corpus` -> `fit_embedding_index`);
* a question is embedded and scored against every example by cosine
  similarity; a category scores as its single closest example (1-NN);
* below `embedding_similarity_threshold` the match counts as no signal, and
  the caller falls back to `classify_keywords`, then to `fallback_category`.

The embedding calls themselves live in layer1.py, which owns the LiteLLM
client; this module only holds the examples and does the arithmetic.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

FALLBACK_CATEGORY = "GENERAL"

# category -> {"description", "keywords", "examples"}
# Keywords: a single word matches as a whole word, a phrase as a substring.
CATEGORIES: Dict[str, Dict[str, object]] = {
    "SCENE_UNDERSTANDING": {
        "description": "Describe the scene, people, objects, activity or mood in the image.",
        "keywords": ["describe", "scene", "happening", "how many", "count", "what is in",
                     "who is", "doing", "caption", "summarize the image", "mood", "setting"],
        "examples": [
            "What is going on in this photo?",
            "Give me a short description of this picture",
            "How many people can you see here?",
            "Count the cars parked along the street",
            "What are the people in the image doing?",
            "Write a one-line caption for this image",
            "What kind of place was this taken in?",
            "List the objects lying on the desk",
            "Is anyone in this photo wearing a safety helmet?",
            "What is the overall mood of this picture?",
        ],
    },
    "OCR": {
        "description": "Read, transcribe or extract text, numbers or tables shown in the image.",
        "keywords": ["read", "text", "ocr", "transcribe", "written", "says", "receipt", "invoice",
                     "total", "label", "sign", "handwriting", "extract the", "serial number"],
        "examples": [
            "What does the text on this sign say?",
            "Transcribe everything written on this page",
            "Read the total amount from this receipt",
            "Extract the invoice number and the date",
            "What is printed on the product label?",
            "Copy the table in this screenshot as plain text",
            "Can you read the handwriting in this note?",
            "Pull out the phone number shown on the flyer",
            "What serial number is engraved on the device?",
            "Turn the menu in this photo into a list of dishes and prices",
        ],
    },
    "GROUNDING": {
        "description": "Locate objects: positions, bounding boxes, coordinates or spatial relations.",
        "keywords": ["where", "locate", "bounding box", "bbox", "coordinates", "position",
                     "point to", "left of", "right of", "next to", "find the", "highlight"],
        "examples": [
            "Where is the forklift in this picture?",
            "Draw a bounding box around every person",
            "Give me the coordinates of the red car",
            "Locate the fire extinguisher in the image",
            "What is to the left of the blue door?",
            "Point to the open window",
            "Find all the traffic lights and give their positions",
            "Which shelf is the cardboard box on?",
            "Mark where the crack in the wall is",
            "Return the box for the laptop as x1, y1, x2, y2",
        ],
    },
    "RETRIEVAL": {
        "description": "Turn the image into a search embedding, or find similar images.",
        "keywords": ["embed", "embedding", "vector", "index", "similar images", "search index",
                     "retrieval", "find similar", "look alike", "duplicate"],
        "examples": [
            "Create an embedding of this image for our search index",
            "Index this photo so we can search for it later",
            "Give me a vector representation of this picture",
            "Find images that look like this one",
            "Add this product shot to the visual search catalogue",
            "Is this image a near-duplicate of something we already store?",
            "Encode this image for similarity search",
            "Store this picture in the retrieval database",
        ],
    },
    "GENERAL": {
        "description": "Anything else: greetings, follow-ups, general knowledge, how-to questions.",
        "keywords": ["hello", "hi", "thanks", "thank you", "explain", "why", "help",
                     "what can you do"],
        "examples": [
            "Hello, what can you help me with?",
            "Thanks, that was useful",
            "Explain how solar panels generate electricity",
            "Why is the sky blue?",
            "Can you say that again in simpler words?",
            "What should I check before buying a used car?",
            "Tell me a fun fact about bees",
            "How do I write a polite reminder email?",
        ],
    },
}


@dataclass
class CategoryRouterConfig:
    """Per-encoder settings. Attribute names are the ones layer1.py and gateway.py read."""

    embedding_model: str
    embedding_similarity_threshold: float = 0.5
    # Prepended to the question (not the examples), e.g. an instruction prefix
    # for instruction-tuned encoders. Empty = symmetric matching.
    embedding_query_prefix: str = ""
    fallback_category: str = FALLBACK_CATEGORY
    max_prompt_chars: int = 800


@dataclass
class Verdict:
    """Result of one embedding classification."""

    category: Optional[str]  # None when the best score is below the threshold
    best: str                # top-scoring category, even when rejected
    score: float


def _unit(vector: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm > 0 else [0.0] * len(vector)


@dataclass
class ExampleIndex:
    """Unit-length example vectors per category; score = best cosine per category."""

    labels: List[str]
    vectors: Dict[str, List[List[float]]] = field(default_factory=dict)

    def fit(self, vectors: Sequence[Sequence[float]]) -> None:
        if len(vectors) != len(self.labels):
            raise ValueError(f"got {len(vectors)} vectors for {len(self.labels)} examples")
        grouped: Dict[str, List[List[float]]] = {}
        for label, vec in zip(self.labels, vectors):
            grouped.setdefault(label, []).append(_unit(vec))
        self.vectors = grouped

    @property
    def ready(self) -> bool:
        return bool(self.vectors)

    def scores(self, vector: Sequence[float]) -> Dict[str, float]:
        q = _unit(vector)
        return {label: max(sum(a * b for a, b in zip(q, v)) for v in vecs)
                for label, vecs in self.vectors.items()}


def _keyword_pattern(keyword: str) -> "re.Pattern[str]":
    kw = keyword.lower()
    return re.compile(re.escape(kw) if " " in kw else rf"\b{re.escape(kw)}\b")


class CategoryRouter:
    """Layer 1 for one encoder: the example corpus, its index and the keyword fallback."""

    def __init__(self, config: CategoryRouterConfig,
                 categories: Optional[Dict[str, Dict[str, object]]] = None) -> None:
        self.config = config
        self.categories = categories or CATEGORIES
        pairs: List[Tuple[str, str]] = [
            (name, str(ex)) for name, spec in self.categories.items()
            for ex in spec.get("examples", [])  # type: ignore[union-attr]
        ]
        self._texts = [text for _, text in pairs]
        self.embedding_index = ExampleIndex(labels=[label for label, _ in pairs])
        self._keywords = {
            name: [_keyword_pattern(str(k)) for k in spec.get("keywords", [])]  # type: ignore[union-attr]
            for name, spec in self.categories.items()
        }

    @property
    def category_names(self) -> List[str]:
        return sorted(self.categories)

    @property
    def embedding_corpus(self) -> List[str]:
        """Example questions to embed once, in the order fit_embedding_index expects."""
        return list(self._texts)

    @property
    def embedding_ready(self) -> bool:
        return self.embedding_index.ready

    def fit_embedding_index(self, vectors: Sequence[Sequence[float]]) -> None:
        self.embedding_index.fit(vectors)

    def build_embedding_input(self, question: str) -> str:
        text = (question or "").strip()
        if self.config.max_prompt_chars > 0:
            text = text[: self.config.max_prompt_chars]
        return f"{self.config.embedding_query_prefix}{text}"

    def classify_embedding(self, vector: Sequence[float]) -> Verdict:
        if not self.embedding_ready:
            raise ValueError("embedding index is not fitted")
        best, score = max(self.embedding_index.scores(vector).items(), key=lambda kv: kv[1])
        accepted = best if score >= self.config.embedding_similarity_threshold else None
        return Verdict(category=accepted, best=best, score=score)

    def classify_keywords(self, question: str) -> Optional[str]:
        """Category with the most keyword hits, only if it strictly leads; else None."""
        text = (question or "").lower()
        if not text:
            return None
        hits = sorted(((sum(1 for p in pats if p.search(text)), name)
                       for name, pats in self._keywords.items()), reverse=True)
        if not hits or hits[0][0] == 0 or (len(hits) > 1 and hits[1][0] == hits[0][0]):
            return None
        return hits[0][1]
