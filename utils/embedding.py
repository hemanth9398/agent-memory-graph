from __future__ import annotations

import hashlib
import math
import struct
from abc import ABC, abstractmethod
from collections import OrderedDict


class EmbeddingBackend(ABC):
    """Abstract base class for embedding backends."""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Embed a single text string into a float vector."""
        ...

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of text strings into float vectors."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the dimensionality of the embedding vectors."""
        ...


class NoOpEmbedding(EmbeddingBackend):
    """Generates deterministic pseudo-embeddings from text using SHA256.

    Useful for testing and development without a real embedding model.
    """

    def __init__(self, dimension: int = 64) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> list[float]:
        """Produce a deterministic, unit-length float vector from text."""
        # Generate enough hash bytes to fill the requested dimension.
        # Each float needs 4 bytes from the hash; chain SHA256 digests
        # with an incrementing counter to produce arbitrarily many bytes.
        needed_bytes = self._dimension * 4
        raw = b""
        counter = 0
        while len(raw) < needed_bytes:
            raw += hashlib.sha256(f"{text}:{counter}".encode("utf-8")).digest()
            counter += 1
        raw = raw[:needed_bytes]

        # Unpack bytes into floats in the range (-1, 1)
        vector: list[float] = []
        for i in range(self._dimension):
            chunk = raw[i * 4 : (i + 1) * 4]
            # Interpret 4 bytes as an unsigned 32-bit int, map to (-1, 1)
            (value,) = struct.unpack(">I", chunk)
            vector.append((value / 0xFFFFFFFF) * 2.0 - 1.0)

        # Normalize to unit length
        magnitude = math.sqrt(sum(x * x for x in vector))
        if magnitude > 0.0:
            vector = [x / magnitude for x in vector]

        return vector

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts by calling embed on each."""
        return [self.embed(t) for t in texts]


class CachedEmbedding(EmbeddingBackend):
    """Wraps any EmbeddingBackend with an LRU-like dict cache."""

    def __init__(self, backend: EmbeddingBackend, max_cache: int = 10000) -> None:
        self._backend = backend
        self._max_cache = max_cache
        self._cache: OrderedDict[str, list[float]] = OrderedDict()

    @property
    def dimension(self) -> int:
        return self._backend.dimension

    def _get_or_compute(self, text: str) -> list[float]:
        if text in self._cache:
            # Move to end (most recently used)
            self._cache.move_to_end(text)
            return self._cache[text]

        result = self._backend.embed(text)

        # Evict oldest entries if cache is full
        while len(self._cache) >= self._max_cache:
            self._cache.popitem(last=False)

        self._cache[text] = result
        return result

    def embed(self, text: str) -> list[float]:
        """Embed with caching — returns cached result on hit."""
        return self._get_or_compute(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch, using cache where possible."""
        return [self._get_or_compute(t) for t in texts]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors.

    Returns 0.0 if either vector is zero-length.
    """
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))

    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0

    return dot / (mag_a * mag_b)
