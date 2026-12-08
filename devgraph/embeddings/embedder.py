"""Local embedding models: BAAI/bge-small-en-v1.5 and deterministic offline hash fallback."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np

from devgraph.config import Settings

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize_code(text: str) -> list[str]:
    """Split identifiers (snake_case & camelCase) and words into normalized tokens."""
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text):
        lower = raw.lower()
        tokens.append(lower)
        # Add camelCase and snake_case sub-tokens for stronger semantic matching
        for snake_part in raw.split("_"):
            if not snake_part:
                continue
            for camel_part in CAMEL_SPLIT_RE.split(snake_part):
                cp = camel_part.lower()
                if len(cp) >= 2 and cp != lower:
                    tokens.append(cp)
    return tokens


class TextEmbedder(Protocol):
    dim: int

    def embed_text(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class LocalHashEmbedder:
    """Fast 384-dim signed feature-hashing embedder for zero-dependency offline execution."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed_text(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_code(text)
        if not tokens:
            return vec.tolist()

        # Unigrams + bigrams for phrase/symbol fidelity
        features: list[tuple[str, float]] = [(tok, 1.0) for tok in tokens]
        for i in range(len(tokens) - 1):
            features.append((f"{tokens[i]}::{tokens[i + 1]}", 0.7))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0 and math.isfinite(norm):
            vec /= norm
        return vec.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_text(t) for t in texts]


class BgeSmallEmbedder:
    """BAAI/bge-small-en-v1.5 local sentence-transformers embedder (384-dim)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 384) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.dim = dim
        self.model = SentenceTransformer(model_name)

    def embed_text(self, text: str) -> list[float]:
        vec = self.model.encode(text, normalize_embeddings=True)
        return vec.astype(np.float32).tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self.model.encode(texts, normalize_embeddings=True, batch_size=32)
        return [v.astype(np.float32).tolist() for v in vecs]


def create_embedder(settings: Settings) -> TextEmbedder:
    if settings.embedding_backend == "bge":
        try:
            return BgeSmallEmbedder(
                model_name=settings.embedding_model,
                dim=settings.embedding_dim,
            )
        except Exception:
            # Graceful fallback if sentence-transformers or weights are not installed
            return LocalHashEmbedder(dim=settings.embedding_dim)
    return LocalHashEmbedder(dim=settings.embedding_dim)
