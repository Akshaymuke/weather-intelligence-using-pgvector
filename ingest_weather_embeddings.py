"""
Plain-Python ingestion of weather_documents narratives into pgvector.

This mirrors the news embedding pipeline, but uses psycopg2 for both reads
and writes--there is no Spark or Spark JDBC dependency. It uses the same
384-dimensional sentence-transformers/all-MiniLM-L6-v2 model as the news
pipeline, so the resulting vectors share its cosine-distance conventions.

Run from the project root after the app has created weather_documents:
    python ingest_weather_embeddings.py

Dependencies: databricks-sdk, psycopg2-binary, sentence-transformers.
"""

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer

# Allow this file to run either as a project-root script or from notebooks/.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import lakebase  # noqa: E402
from weather_schema import ensure_weather_embeddings_table, validate_table_identifier  # noqa: E402

WEATHER_TABLE_NAME = os.environ.get("WEATHER_TABLE_NAME", "weather_documents")
EMBEDDINGS_TABLE_NAME = os.environ.get("WEATHER_EMBEDDINGS_TABLE_NAME", "weather_embeddings")
EMBEDDING_MODEL_NAME = os.environ.get(
    "WEATHER_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DIM = int(os.environ.get("WEATHER_EMBEDDING_DIM", "384"))
CHUNK_SIZE = int(os.environ.get("WEATHER_CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.environ.get("WEATHER_CHUNK_OVERLAP", "100"))
ENCODE_BATCH_SIZE = int(os.environ.get("WEATHER_ENCODE_BATCH_SIZE", "32"))
INSERT_PAGE_SIZE = int(os.environ.get("WEATHER_INSERT_PAGE_SIZE", "100"))


def _read_unembedded_documents() -> list[dict]:
    """Read only source documents with no row in weather_embeddings."""
    weather_table = validate_table_identifier(WEATHER_TABLE_NAME)
    embeddings_table = validate_table_identifier(EMBEDDINGS_TABLE_NAME)

    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT wd.id, wd.location, wd.source_type, wd.narrative_text
                FROM {weather_table} AS wd
                WHERE wd.narrative_text IS NOT NULL
                  AND TRIM(wd.narrative_text) <> ''
                  AND NOT EXISTS (
                      SELECT 1
                      FROM {embeddings_table} AS we
                      WHERE we.document_id = wd.id
                  )
                ORDER BY wd.synced_at DESC, wd.id
                """
            )
            return [dict(row) for row in cur.fetchall()]


def _sliding_window_chunks(text: str) -> list[str]:
    """Return one chunk for short text or overlapping windows for long text."""
    if CHUNK_SIZE <= 0 or not (0 <= CHUNK_OVERLAP < CHUNK_SIZE):
        raise ValueError(
            "Require CHUNK_SIZE > 0 and 0 <= WEATHER_CHUNK_OVERLAP < WEATHER_CHUNK_SIZE"
        )

    text = text.strip()
    if len(text) <= CHUNK_SIZE:
        return [text]

    step = CHUNK_SIZE - CHUNK_OVERLAP
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start : start + CHUNK_SIZE].strip()
        if chunk:
            chunks.append(chunk)
        # Stop before the final overlapping window duplicates the tail.
        if start + CHUNK_SIZE >= len(text):
            break
    return chunks


def _embedding_literal(vector: list[float]) -> str:
    """Serialize one vector as a PostgreSQL array literal for ::vector."""
    return "[" + ",".join(str(float(value)) for value in vector) + "]"


def main() -> None:
    ensure_weather_embeddings_table(EMBEDDING_DIM)
    documents = _read_unembedded_documents()

    if not documents:
        print("No unembedded weather documents found.")
        return

    print(f"Found {len(documents)} unembedded weather documents.")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    actual_dim = model.get_sentence_embedding_dimension()
    if actual_dim != EMBEDDING_DIM:
        raise ValueError(
            f"Model {EMBEDDING_MODEL_NAME} returns {actual_dim} dimensions, "
            f"but {EMBEDDINGS_TABLE_NAME} is configured for {EMBEDDING_DIM}"
        )

    # Build one deterministic row per document chunk. Short NWS narratives,
    # including most forecasts and simple alerts, produce exactly one chunk.
    chunk_rows = []
    for document in documents:
        document_id = document["id"]
        for chunk_index, chunk_text in enumerate(
            _sliding_window_chunks(document["narrative_text"])
        ):
            chunk_rows.append(
                {
                    "id": f"{document_id}:{chunk_index}",
                    "document_id": document_id,
                    "chunk_index": chunk_index,
                    "chunk_text": chunk_text,
                }
            )

    print(f"Created {len(chunk_rows)} chunks; encoding with {EMBEDDING_MODEL_NAME}.")
    weather_table = validate_table_identifier(WEATHER_TABLE_NAME)
    embeddings_table = validate_table_identifier(EMBEDDINGS_TABLE_NAME)
    inserted_or_updated = 0

    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            for offset in range(0, len(chunk_rows), ENCODE_BATCH_SIZE):
                batch = chunk_rows[offset : offset + ENCODE_BATCH_SIZE]
                vectors = model.encode(
                    [row["chunk_text"] for row in batch],
                    show_progress_bar=False,
                )
                created_at = datetime.now(timezone.utc)
                values = [
                    (
                        row["id"],
                        row["document_id"],
                        row["chunk_index"],
                        row["chunk_text"],
                        _embedding_literal(vector.tolist()),
                        EMBEDDING_MODEL_NAME,
                        created_at,
                    )
                    for row, vector in zip(batch, vectors)
                ]

                execute_values(
                    cur,
                    f"""
                    INSERT INTO {embeddings_table} (
                        id, document_id, chunk_index, chunk_text,
                        embedding, model_name, created_at
                    )
                    VALUES %s
                    ON CONFLICT (id) DO UPDATE
                        SET chunk_text = EXCLUDED.chunk_text,
                            embedding = EXCLUDED.embedding,
                            model_name = EXCLUDED.model_name,
                            created_at = EXCLUDED.created_at
                    """,
                    values,
                    template="(%s, %s, %s, %s, %s::vector, %s, %s)",
                    page_size=INSERT_PAGE_SIZE,
                )
                inserted_or_updated += len(values)
                print(
                    f"  Embedded and wrote {inserted_or_updated}/{len(chunk_rows)} chunks"
                )
        conn.commit()

    print(f"Done: {inserted_or_updated} chunk embeddings upserted into {embeddings_table}.")


if __name__ == "__main__":
    main()
