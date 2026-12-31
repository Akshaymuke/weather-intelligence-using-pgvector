"""
Benchmark HNSW vector search on an isolated copy of production embeddings.

The benchmark measures the same queries before and after adding an HNSW index.
It never drops or rewrites weather_embeddings or its production index.
"""
import os
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from psycopg2.extras import RealDictCursor
from sentence_transformers import SentenceTransformer

import lakebase

BENCHMARK_TABLE = os.environ.get("WEATHER_HNSW_BENCHMARK_TABLE", "weather_hnsw_benchmark")
SAMPLE_SIZE = int(os.environ.get("WEATHER_HNSW_SAMPLE_SIZE", "1000"))
QUERY_COUNT = int(os.environ.get("WEATHER_HNSW_QUERY_COUNT", "10"))
EMBEDDING_MODEL = os.environ.get("WEATHER_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

QUERIES = [
    "risk of flooding near rivers",
    "dense fog visibility advisory",
    "severe thunderstorm wind damage",
    "winter storm snow accumulation",
    "heat wave excessive heat warning",
    "coastal flood high tide",
    "tornado watch warning",
    "hurricane storm surge",
    "drought conditions forecast",
    "freezing rain ice accumulation",
]


def timed_search(cur, vector_literal, limit=5):
    start = time.perf_counter()
    cur.execute(
        f"""
        SELECT id, 1 - (embedding <=> %s::vector) AS similarity
        FROM {BENCHMARK_TABLE}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """,
        (vector_literal, vector_literal, limit),
    )
    cur.fetchall()
    return time.perf_counter() - start


def main():
    model = SentenceTransformer(EMBEDDING_MODEL)
    with lakebase.get_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            # This disposable table is the benchmark's no-index baseline.
            cur.execute(f"DROP TABLE IF EXISTS {BENCHMARK_TABLE}")
            cur.execute(
                f"""
                CREATE TABLE {BENCHMARK_TABLE} AS
                SELECT id, embedding FROM weather_embeddings LIMIT %s
                """,
                (SAMPLE_SIZE,),
            )
            conn.commit()

            vectors = model.encode(QUERIES[:QUERY_COUNT], show_progress_bar=False)
            literals = [
                "[" + ", ".join(str(float(value)) for value in vector) + "]"
                for vector in vectors
            ]
            without_index = [timed_search(cur, literal) for literal in literals]

            cur.execute(
                f"""
                CREATE INDEX {BENCHMARK_TABLE}_hnsw_idx
                ON {BENCHMARK_TABLE} USING hnsw (embedding vector_cosine_ops)
                """
            )
            conn.commit()

            # Warm the newly created index before the timed comparisons.
            timed_search(cur, literals[0])
            with_index = [timed_search(cur, literal) for literal in literals]

            print(f"Benchmark rows: {SAMPLE_SIZE}; queries: {QUERY_COUNT}")
            print(f"Without HNSW: avg={statistics.mean(without_index)*1000:.2f}ms "
                  f"p50={statistics.median(without_index)*1000:.2f}ms")
            print(f"With HNSW:    avg={statistics.mean(with_index)*1000:.2f}ms "
                  f"p50={statistics.median(with_index)*1000:.2f}ms")


if __name__ == "__main__":
    main()
