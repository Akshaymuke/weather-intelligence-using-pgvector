"""
Databricks App:
- Serves a small Flask API
- Reads/writes to Lakebase (Databricks-managed Postgres) via lakebase.py
- Pulls NWS weather alerts and forecast discussions via weather_client.py
  and syncs them into the weather_documents table.

Run locally:
    python app.py
"""

import json
import logging
import os
import requests
from threading import Lock

from databricks.sdk import WorkspaceClient
from flask import Flask, jsonify, render_template, request

import lakebase
from weather_schema import ensure_weather_documents_table, ensure_weather_embeddings_table
from weather_client import WeatherClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("weather-app")

app = Flask(__name__)
_w = WorkspaceClient()

WEATHER_LLM_MODEL = os.environ.get(
    "WEATHER_LLM_MODEL", "system.ai.qwen3-next-80b-a3b-instruct"
)

WEATHER_TABLE_NAME = os.environ.get("WEATHER_TABLE_NAME", "weather_documents")
WEATHER_EMBEDDINGS_TABLE_NAME = os.environ.get(
    "WEATHER_EMBEDDINGS_TABLE_NAME", "weather_embeddings"
)
WEATHER_EMBEDDING_MODEL = os.environ.get(
    "WEATHER_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
DEFAULT_WEATHER_LOCATIONS = [
    location.strip()
    for location in os.environ.get(
        "WEATHER_LOCATIONS", "Chicago, IL|Austin, TX"
    ).split("|")
    if location.strip()
]

# Idempotent schema setup belongs in process startup, not on every API request.
# Keep it after table-name configuration so environment overrides apply.
ensure_weather_documents_table()
ensure_weather_embeddings_table()


# Lazy, process-wide singleton: the model is initialized at most once per
# app process, not once per search request.
_weather_model = None
_weather_model_lock = Lock()


def _get_weather_model():
    """Return the shared sentence-transformer used by the search endpoint."""
    global _weather_model
    with _weather_model_lock:
        if _weather_model is None:
            # Import on first search, not at import time, so the web process
            # can start and serve health/sync even before model deps install.
            from sentence_transformers import SentenceTransformer

            _weather_model = SentenceTransformer(WEATHER_EMBEDDING_MODEL)
    return _weather_model


def _weather_vector_literal(vector) -> str:
    """Serialize a query embedding for pgvector's %s::vector cast."""
    return "[" + ", ".join(str(float(value)) for value in vector) + "]"


def _retrieve_matches(query_vector, top_k, source_type=None):
    """Retrieve chunks across both sources, optionally filtering source_type."""
    vector_literal = _weather_vector_literal(query_vector)
    source_filter = ""
    params = [vector_literal, vector_literal, top_k]
    if source_type:
        source_filter = "WHERE d.source_type = %s"
        params = [vector_literal, source_type, vector_literal, top_k]
    # Placeholders: SELECT vector, ORDER vector, optional source filter, LIMIT.

    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT d.id, d.location, d.source_type, d.headline, d.narrative_text,
                       e.chunk_text, 1 - (e.embedding <=> %s::vector) AS similarity
                FROM {WEATHER_EMBEDDINGS_TABLE_NAME} AS e
                JOIN {WEATHER_TABLE_NAME} AS d ON d.id = e.document_id
                {source_filter}
                ORDER BY e.embedding <=> %s::vector
                LIMIT %s
                """,
                tuple(params),
            )
            return cur.fetchall()


def _grounded_summary(query, matches):
    """Generate a short RAG summary; never synthesize beyond supplied chunks."""
    if not matches:
        return "No matching weather documents were found."

    context = "\n\n".join(
        f"SOURCE: {row['source_type']}\nLOCATION: {row['location']}\n"
        f"HEADLINE: {row['headline']}\nCONTENT: {row['chunk_text'][:1200]}"
        for row in matches[:5]
    )
    prompt = (
        "Using only the weather data below, summarize the key points relevant to "
        f"the query in 3-5 sentences. Cite locations and source types. "
        f"If information is missing, say so.\n\nQUERY: {query}\n\nDATA:\n{context}"
    )
    response = requests.post(
        f"{_w.config.host.rstrip('/')}/ai-gateway/mlflow/v1/chat/completions",
        headers={**_w.config.authenticate(), "Content-Type": "application/json"},
        json={
            "model": WEATHER_LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 350,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def _upsert_weather_documents(documents: list[dict]) -> int:
    """Upsert normalized documents using their stable ids."""
    count = 0
    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            for document in documents:
                cur.execute(
                    f"""
                    INSERT INTO {WEATHER_TABLE_NAME} (
                        id, location, source_type, headline, event,
                        narrative_text, issued_at, effective_at, payload, synced_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                    ON CONFLICT (id) DO UPDATE
                        SET location = EXCLUDED.location,
                            source_type = EXCLUDED.source_type,
                            headline = EXCLUDED.headline,
                            event = EXCLUDED.event,
                            narrative_text = EXCLUDED.narrative_text,
                            issued_at = EXCLUDED.issued_at,
                            effective_at = EXCLUDED.effective_at,
                            payload = EXCLUDED.payload,
                            synced_at = EXCLUDED.synced_at
                    """,
                    (
                        document["id"],
                        document["location"],
                        document["source_type"],
                        document["headline"],
                        document["event"],
                        document["narrative_text"],
                        document["issued_at"],
                        document["effective_at"],
                        json.dumps(document["payload"], default=str),
                    ),
                )
                count += 1
        conn.commit()
    return count


@app.route("/")
def index():
    """Serve the NWS sync and semantic-search UI."""
    return render_template("index.html")


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"})


@app.errorhandler(Exception)
def handle_exception(err):
    """Return JSON errors so API clients never receive an HTML error page."""
    logger.exception("Unhandled exception while processing request")
    status_code = getattr(err, "code", 500)
    if not isinstance(status_code, int):
        status_code = 500
    return jsonify({"error": str(err)}), status_code


@app.route("/weather/sync", methods=["POST"])
def sync_weather():
    """
    Fetch NWS active alerts and the latest Area Forecast Discussion for each
    location, then upsert normalized documents into Lakebase.

    Body: {"locations": ["Chicago, IL", "Austin, TX"], "limit": 50}
    Locations may also be 'lat,lon' strings or {'lat': ..., 'lon': ...} dicts.
    The limit applies to active alerts per location; one discussion is always
    fetched per location. If locations is omitted, WEATHER_LOCATIONS is used.
    """
    body = request.get_json(silent=True)
    if body is None:
        body = {}
    if not isinstance(body, dict):
        return jsonify({"error": "JSON body must be an object"}), 400

    locations = body.get("locations") or DEFAULT_WEATHER_LOCATIONS
    if isinstance(locations, str):
        locations = [locations]
    if not isinstance(locations, list) or not locations:
        return jsonify({"error": "locations must be a non-empty list"}), 400

    try:
        limit = int(body.get("limit", 50))
    except (TypeError, ValueError):
        return jsonify({"error": "limit must be an integer"}), 400
    if limit <= 0:
        return jsonify({"error": "limit must be a positive integer"}), 400

    client = WeatherClient()
    documents = []
    errors = []
    for location in locations:
        # Harvest each source independently so one discussion failure cannot
        # discard alerts that were successfully retrieved for the location.
        try:
            documents.extend(client.fetch_alert_documents(location, limit=limit))
        except Exception as exc:
            logger.exception("Failed to sync alerts for location: %s", location)
            errors.append({"location": str(location), "error": str(exc)})
        try:
            documents.append(client.fetch_forecast_document(location))
        except Exception as exc:
            logger.exception("Failed to sync forecast discussion for location: %s", location)
            errors.append({"location": str(location), "error": str(exc)})

    synced = _upsert_weather_documents(documents) if documents else 0
    return jsonify(
        {
            "synced": synced,
            "locations": [str(location) for location in locations],
            "errors": errors,
        }
    )


@app.route("/weather/search", methods=["POST"])
def search_weather():
    """
    Find the most similar NWS narrative chunks using pgvector cosine distance.

    Body: {"query": "risk of flooding near rivers", "top_k": 5}
    Invalid or missing queries return 400. top_k is clamped to 1-20.
    """
    body = request.get_json(silent=True)
    if body is None:
        body = {}
    if not isinstance(body, dict):
        return jsonify({"error": "JSON body must be an object"}), 400

    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        return jsonify({"error": "query must be a non-empty string"}), 400

    try:
        requested_top_k = int(body.get("top_k", 5))
    except (TypeError, ValueError):
        return jsonify({"error": "top_k must be an integer"}), 400
    top_k = max(1, min(20, requested_top_k))

    return _search_response(query, top_k, body.get("source_type"))


def _search_response(query, top_k, source_type=None):
    """Shared implementation for JSON POST and convenient GET search."""
    if source_type and source_type not in {"alert", "forecast"}:
        return jsonify({"error": "source_type must be 'alert' or 'forecast'"}), 400

    model = _get_weather_model()
    query_vector = model.encode(query.strip(), show_progress_bar=False).tolist()
    rows = _retrieve_matches(query_vector, top_k, source_type)

    matches = [
        {
            "id": row["id"],
            "location": row["location"],
            "source_type": row["source_type"],
            "headline": row["headline"],
            "chunk_text": row["chunk_text"],
            "similarity": float(row["similarity"]),
        }
        for row in rows
    ]
    return jsonify({"query": query.strip(), "top_k": top_k, "matches": matches})


@app.route("/weather/search", methods=["GET"])
def search_weather_get():
    """Convenience GET variant with a grounded LLM summary of the top chunks."""
    query = request.args.get("query", "")
    if not query.strip():
        return jsonify({"error": "query must be a non-empty string"}), 400
    try:
        top_k = int(request.args.get("top_k", 5))
    except ValueError:
        return jsonify({"error": "top_k must be an integer"}), 400
    top_k = max(1, min(20, top_k))
    source_type = request.args.get("source_type") or None
    if source_type and source_type not in {"alert", "forecast"}:
        return jsonify({"error": "source_type must be 'alert' or 'forecast'"}), 400

    model = _get_weather_model()
    query_vector = model.encode(query.strip(), show_progress_bar=False).tolist()
    rows = _retrieve_matches(query_vector, top_k, source_type)
    matches = [
        {
            "id": row["id"],
            "location": row["location"],
            "source_type": row["source_type"],
            "headline": row["headline"],
            "chunk_text": row["chunk_text"],
            "similarity": float(row["similarity"]),
        }
        for row in rows
    ]
    try:
        summary = _grounded_summary(query.strip(), rows)
        summary_error = None
    except Exception as exc:
        logger.exception("LLM summary failed")
        summary = None
        summary_error = str(exc)

    return jsonify(
        {
            "query": query.strip(),
            "top_k": top_k,
            "source_type": source_type,
            "summary": summary,
            "summary_error": summary_error,
            "matches": matches,
        }
    )


if __name__ == "__main__":
    host = os.getenv("FLASK_RUN_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_RUN_PORT", 8000))
    app.run(debug=True, host=host, port=port)
