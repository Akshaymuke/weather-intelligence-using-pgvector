"""
Canonical Lakebase DDL for the weather document and vector tables.

Both the Flask app and the plain-Python ingestion script call these helpers,
so their schema assumptions remain in one place. All statements are idempotent
CREATE ... IF NOT EXISTS migrations.
"""

import os
import re

import lakebase

WEATHER_TABLE_NAME = os.environ.get("WEATHER_TABLE_NAME", "weather_documents")
WEATHER_EMBEDDINGS_TABLE_NAME = os.environ.get(
    "WEATHER_EMBEDDINGS_TABLE_NAME", "weather_embeddings"
)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_table_identifier(name: str) -> str:
    """Validate environment-provided table names before SQL interpolation."""
    if not _IDENTIFIER_RE.fullmatch(name):
        raise ValueError(f"Invalid SQL table identifier: {name!r}")
    return name


def ensure_weather_documents_table() -> None:
    """Create the raw normalized NWS document store and lookup indexes."""
    table_name = validate_table_identifier(WEATHER_TABLE_NAME)
    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    id TEXT PRIMARY KEY,
                    location TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    headline TEXT,
                    event TEXT,
                    narrative_text TEXT,
                    issued_at TIMESTAMPTZ,
                    effective_at TIMESTAMPTZ,
                    payload JSONB NOT NULL,
                    synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table_name}_location "
                f"ON {table_name} (location)"
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table_name}_source_type "
                f"ON {table_name} (source_type)"
            )
        conn.commit()


def ensure_weather_embeddings_table(embedding_dim: int = 384) -> None:
    """Create the pgvector store, foreign key, uniqueness constraint, and HNSW index."""
    if embedding_dim <= 0:
        raise ValueError("embedding_dim must be a positive integer")

    documents_table = validate_table_identifier(WEATHER_TABLE_NAME)
    embeddings_table = validate_table_identifier(WEATHER_EMBEDDINGS_TABLE_NAME)
    ensure_weather_documents_table()

    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {embeddings_table} (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL
                        REFERENCES {documents_table}(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    embedding VECTOR({embedding_dim}) NOT NULL,
                    model_name TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    UNIQUE (document_id, chunk_index)
                )
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{embeddings_table}_document_id "
                f"ON {embeddings_table} (document_id)"
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{embeddings_table}_embedding "
                f"ON {embeddings_table} USING hnsw (embedding vector_cosine_ops)"
            )
        conn.commit()
