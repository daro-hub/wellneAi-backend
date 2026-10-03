"""Supabase/Postgres (pgvector) storage for RAG chunks -- replaces the
former Pinecone index. Schema lives in supabase/migrations/0001_rag_chunks.sql,
run once per Supabase project; this module only does DML (query/insert),
no DDL at request time.

query_similar_chunks returns the same duck-typed shape
(SimpleNamespace with .score/.metadata) that app.rag.retrieve.
filter_by_threshold already expects -- that function is pure and fully
tested against this shape, so switching the backing store needed no
changes there, only to what produces the "matches" list.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.rag.ingest import PreparedChunk

_SELECT_COLUMNS = (
    "text, doc_id, source_file, source_title, lang, page_start, page_end, url, "
    "1 - (embedding <=> %(query)s) as score"
)


def query_similar_chunks(
    conn,
    query_vector: list[float],
    namespace: str = "",
    top_k: int = 8,
) -> list[SimpleNamespace]:
    """Nearest neighbors by cosine similarity, scoped to one namespace.

    Returns rows already sorted by similarity descending (cosine
    *distance* ascending via <=>, pgvector's ANN operator) -- the same
    "sorted descending, stop at first miss" contract
    app.rag.retrieve.filter_by_threshold relies on.
    """
    with conn.cursor() as cur:
        cur.execute(
            f"""
            select {_SELECT_COLUMNS}
            from rag_chunks
            where namespace = %(namespace)s
            order by embedding <=> %(query)s
            limit %(top_k)s
            """,
            {"query": query_vector, "namespace": namespace, "top_k": top_k},
        )
        rows = cur.fetchall()
        columns = [desc[0] for desc in cur.description]

    matches = []
    for row in rows:
        record = dict(zip(columns, row, strict=True))
        score = record.pop("score")
        text = record.pop("text")
        metadata = {
            "text": text,
            "doc_id": record["doc_id"],
            "source_file": record["source_file"],
            "source_title": record["source_title"],
            "lang": record["lang"],
            "page_start": record["page_start"],
            "page_end": record["page_end"],
            "url": record["url"],
        }
        matches.append(SimpleNamespace(score=score, metadata=metadata))
    return matches


def upsert_chunks(conn, chunks: list[PreparedChunk], namespace: str, embeddings: list[list[float]]) -> int:
    """Insert chunks, overwriting any existing row with the same id.

    Content-addressed ids (app.rag.ids) make this idempotent the same way
    Pinecone's upsert was: re-running on unchanged text is a no-op (same
    id, same row, same values); edited text gets a new id instead of
    silently overwriting the old one's slot.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")

    rows = []
    for chunk, embedding in zip(chunks, embeddings, strict=True):
        m = chunk.metadata
        rows.append(
            (
                chunk.id,
                m["doc_id"],
                m["source_file"],
                m["source_title"],
                m["lang"],
                m["page_start"],
                m["page_end"],
                m["chunk_index"],
                m["char_start"],
                m["content_hash"],
                m.get("url"),
                namespace,
                chunk.text,
                embedding,
            )
        )

    with conn.cursor() as cur:
        cur.executemany(
            """
            insert into rag_chunks (
                id, doc_id, source_file, source_title, lang,
                page_start, page_end, chunk_index, char_start,
                content_hash, url, namespace, text, embedding
            )
            values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            on conflict (id) do update set
                text = excluded.text,
                embedding = excluded.embedding,
                page_start = excluded.page_start,
                page_end = excluded.page_end,
                content_hash = excluded.content_hash,
                url = excluded.url,
                indexed_at = now()
            """,
            rows,
        )
    conn.commit()
    return len(rows)


def delete_namespace(conn, namespace: str) -> int:
    """Deletes every row in a namespace. Destructive -- the CLI's
    --delete-existing flag is the only caller, same posture as the old
    Pinecone --delete-existing: opt-in, scoped to one namespace, never a
    silent default.
    """
    with conn.cursor() as cur:
        cur.execute("delete from rag_chunks where namespace = %(namespace)s", {"namespace": namespace})
        deleted = cur.rowcount
    conn.commit()
    return deleted


def count_namespace(conn, namespace: str) -> int:
    with conn.cursor() as cur:
        cur.execute("select count(*) from rag_chunks where namespace = %(namespace)s", {"namespace": namespace})
        return cur.fetchone()[0]
