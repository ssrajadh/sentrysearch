"""Query and retrieval logic."""

from __future__ import annotations

import numpy as np

from .embedder import embed_image, embed_query
from .highlights import _dedupe_indices, _normalize
from .store import SentryStore

# How many candidates per requested result to fetch when deduping.
_DEDUPE_POOL_FACTOR = 4


def _search_with_embedding(
    embedding: list[float],
    store: SentryStore,
    n_results: int,
    dedupe_threshold: float | None = None,
) -> list[dict]:
    if n_results <= 0:
        return []
    if dedupe_threshold is not None and dedupe_threshold >= 1:
        dedupe_threshold = None  # every cosine is <= 1, so nothing to drop
    include_embeddings = dedupe_threshold is not None
    # Dedupe drops results, so fetch a wider pool to still fill n_results.
    pool = n_results * _DEDUPE_POOL_FACTOR if include_embeddings else n_results
    hits = store.search(embedding, n_results=pool,
                        include_embeddings=include_embeddings)
    # Sort hits before building results and extracting embeddings so both arrays
    # stay index-aligned during greedy deduplication.
    hits = sorted(hits, key=lambda h: h["score"], reverse=True)
    results = [
        {
            "source_file": hit["source_file"],
            "start_time": hit["start_time"],
            "end_time": hit["end_time"],
            "similarity_score": hit["score"],
        }
        for hit in hits
    ]

    if dedupe_threshold is not None and len(results) > 1:
        embeddings = np.array([h["embedding"] for h in hits], dtype=np.float32)
        Xn = _normalize(embeddings)
        ranked = np.arange(len(results))
        kept = _dedupe_indices(ranked, Xn, dedupe_threshold, n_results)
        results = [results[i] for i in kept]

    return results[:n_results]


def search_footage(
    query: str,
    store: SentryStore,
    n_results: int = 5,
    verbose: bool = False,
    dedupe_threshold: float | None = None,
) -> list[dict]:
    """Search indexed footage with a natural language query.

    Args:
        query: Natural language search string.
        store: SentryStore instance to search against.
        n_results: Maximum number of results to return.
        verbose: If True, print debug info to stderr.
        dedupe_threshold: When set, drop results whose cosine similarity
            to a higher-ranked result exceeds this value (0-1).

    Returns:
        List of result dicts sorted by relevance (best first).
        Each dict contains: source_file, start_time, end_time, similarity_score.
    """
    return _search_with_embedding(
        embed_query(query, verbose=verbose), store, n_results,
        dedupe_threshold=dedupe_threshold,
    )


def search_footage_by_image(
    image_path: str,
    store: SentryStore,
    n_results: int = 5,
    verbose: bool = False,
    dedupe_threshold: float | None = None,
) -> list[dict]:
    """Search indexed footage using an image as the query."""
    return _search_with_embedding(
        embed_image(image_path, verbose=verbose), store, n_results,
        dedupe_threshold=dedupe_threshold,
    )
