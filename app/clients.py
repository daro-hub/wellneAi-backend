"""Lazily-constructed OpenAI / Postgres (Supabase) clients.

The old main.py built clients at *import* time and `raise ValueError` if a
key was missing — on Render that's a boot loop with no diagnosable
startup error. These are built on first use instead, so the process
starts cleanly even with incomplete config, and the /ask route can return
a clean 503 with a clear message instead of the whole app failing to
boot.
"""

from __future__ import annotations

from functools import lru_cache

from app.config import get_settings


@lru_cache
def get_openai_client():
    from openai import OpenAI

    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured")
    return OpenAI(api_key=settings.openai_api_key)


@lru_cache
def get_pg_connection():
    """A single long-lived psycopg connection, cached like the old Pinecone
    index handle was -- fine at this project's scale (one operator, low
    request volume); a real connection pool would be the next step if
    that stopped being true.
    """
    import psycopg
    from pgvector.psycopg import register_vector

    settings = get_settings()
    if not settings.supabase_db_url:
        raise RuntimeError("SUPABASE_DB_URL is not configured")
    conn = psycopg.connect(settings.supabase_db_url, autocommit=False)
    register_vector(conn)
    return conn
