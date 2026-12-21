"""Find the knowledge base sections closest to a question, using an open embedding model."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import numpy as np

from .knowledge import Section
from .vector_store import VectorStore

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # 134 MB, 33M parameters, 384 dimensions
# google/embeddinggemma-2 also works (set EMBED_MODEL); it needs sentence-transformers[image,audio,video].


@dataclass(frozen=True)
class EmbedFormat:
    """How a model wants questions and sections written before embedding."""

    query_prefix: str
    document: Callable[[Section], str]
    load_kwargs: dict


def embed_format(model_name: str) -> EmbedFormat:
    name = model_name.lower()
    if "embeddinggemma" in name:
        # The model card's question-answering task prompt, and its titled-document format.
        # Text only: skip the vision and audio encoders (740M -> 270M parameters).
        return EmbedFormat(
            "task: question answering | query: ",
            lambda s: f"title: {s.title} | text: {s.body}",
            {
                "config_kwargs": {"vision_config": None, "audio_config": None},
                "model_kwargs": {"dtype": "float32"},
            },
        )
    if "bge" in name:
        # bge matches short questions to passages better with this prefix on the question only.
        return EmbedFormat(
            "Represent this sentence for searching relevant passages: ", lambda s: s.text, {}
        )
    return EmbedFormat("", lambda s: s.text, {})


# Small embedding models barely tell "built" from "contributed", and short general sections
# (the award, the profile) score high for any question. A light keyword boost fixes the ranking
# when the question names a company or how Rahul took part.
BOOST = 0.08
ROLE_WORDS = {
    "built": ("built", "build", "made", "created", "developed", "wrote"),
    "contributed": ("contributed", "contribute", "worked on", "helped"),
    "guided": ("guided", "guide", "led", "mentored"),
}


def _mentions(question: str, words) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", question) for w in words)


class Encoder(Protocol):
    def encode(self, sentences: Sequence[str], normalize_embeddings: bool = ...) -> np.ndarray: ...


@dataclass(frozen=True)
class Match:
    section: Section
    score: float


class Retriever:
    def __init__(
        self,
        sections: Sequence[Section],
        encoder: Encoder | None = None,
        model_name: str = DEFAULT_EMBED_MODEL,
        store: VectorStore | None = None,
    ) -> None:
        if not sections:
            raise ValueError("The knowledge base has no sections")
        self.format = embed_format(model_name)
        self.store = store or VectorStore()
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            # Always CPU, in float32 (EmbeddingGemma breaks in float16): on ZeroGPU a GPU exists only
            # inside @spaces.GPU calls, and retrieval runs outside them, so it uses no GPU quota.
            encoder = SentenceTransformer(model_name, device="cpu", **self.format.load_kwargs)
        self.encoder = encoder
        self.query_prefix = self.format.query_prefix
        documents = [self.format.document(s) for s in sections]
        fingerprint = _fingerprint(model_name, self.query_prefix, documents)
        # Embed the sections only when the stored vectors were made from something else.
        self.reused = self.store.fingerprint() == fingerprint
        if not self.reused:
            vectors = np.asarray(encoder.encode(documents, normalize_embeddings=True))
            self.store.rebuild(sections, vectors, fingerprint)
        self.sections = self.store.sections()

    def search(self, question: str, k: int = 5, spread: float = 0.15) -> list[Match]:
        """Return up to k sections, dropping any that score far below the best match."""
        query = np.asarray(
            self.encoder.encode([self.query_prefix + question], normalize_embeddings=True)
        )[0]
        similarities = self.store.similarities(query, k=len(self.sections))
        scores = np.array([similarities.get(i, -1.0) for i in range(len(self.sections))])
        scores += self._boosts(question.lower())
        order = np.argsort(-scores)[:k]
        best = float(scores[order[0]])
        return [
            Match(self.sections[i], float(scores[i]))
            for i in order
            if float(scores[i]) >= best - spread
        ]

    def _boosts(self, question: str) -> np.ndarray:
        boosts = np.zeros(len(self.sections))
        for i, section in enumerate(self.sections):
            if section.company and section.company.split()[0].lower() in question:
                boosts[i] += BOOST
            if section.role and _mentions(question, ROLE_WORDS[section.role]):
                boosts[i] += BOOST
        return boosts


def _fingerprint(model_name: str, query_prefix: str, documents: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for part in (model_name, query_prefix, *documents):
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()
