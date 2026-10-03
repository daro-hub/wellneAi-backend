"""Query-side retrieval: fetch top_k candidates, keep only the ones above
a similarity threshold. `top_k=3` with no threshold (the old /ask
behavior) always returns the 3 nearest vectors, relevant or not — this is
what makes "I don't know" reachable at all.

RETRIEVAL_MIN_SCORE in app.domain.references is a placeholder until
scripts/tune_threshold.py has run against this corpus with a real labeled
eval set (needs OPENAI_API_KEY + a populated vector store — not available
yet in this environment). Treat the current value as provisional; the
mechanism below is what matters and is fully tested with synthetic
scores.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.domain import references as ref
from app.rag.pg_store import query_similar_chunks


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    metadata: dict
    score: float


def filter_by_threshold(
    matches: list,
    min_score: float = ref.RETRIEVAL_MIN_SCORE,
    keep_above_threshold: int = ref.RETRIEVAL_KEEP_ABOVE_THRESHOLD,
) -> list[RetrievedChunk]:
    """matches: objects with `.score` and `.metadata` (kept duck-typed so
    tests don't need a real database connection -- app.rag.pg_store
    produces this same shape from Postgres rows).
    Assumes matches arrive sorted by score descending (the `ORDER BY
    embedding <=> ...` contract in app.rag.pg_store.query_similar_chunks);
    does not re-sort.
    """
    kept: list[RetrievedChunk] = []
    for match in matches:
        if match.score < min_score:
            break  # sorted descending -- nothing after this clears the bar either
        metadata = match.metadata or {}
        text = metadata.get("text")
        if not text:
            continue
        kept.append(RetrievedChunk(text=text, metadata=metadata, score=match.score))
        if len(kept) >= keep_above_threshold:
            break
    return kept


def query_vector_for_text(openai_client, text: str, model: str, dimensions: int) -> list[float]:
    response = openai_client.embeddings.create(model=model, input=text, dimensions=dimensions)
    return response.data[0].embedding


def retrieve(
    conn,
    query_vector: list[float],
    namespace: str = "",
    top_k: int = ref.RETRIEVAL_TOP_K,
    min_score: float = ref.RETRIEVAL_MIN_SCORE,
    keep_above_threshold: int = ref.RETRIEVAL_KEEP_ABOVE_THRESHOLD,
) -> list[RetrievedChunk]:
    matches = query_similar_chunks(conn, query_vector, namespace=namespace, top_k=top_k)
    return filter_by_threshold(matches, min_score, keep_above_threshold)
