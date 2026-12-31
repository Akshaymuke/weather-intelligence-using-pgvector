%md
# Weather intelligence pipeline

## Data source

The app uses the **U.S. National Weather Service API** (`api.weather.gov`) because it provides authoritative U.S. alerts and Area Forecast Discussions without requiring an API key. City/state inputs are geocoded with Open-Meteo's key-free endpoint, then resolved to NWS grid points. Alerts are queried by latitude/longitude; the latest `AFD` product is fetched from the location's forecast office. Raw response JSON is retained in `payload` for provenance.

## Schema and embeddings

- `weather_documents`: stable `id`, `location`, `source_type` (`alert` or `forecast`), `headline`, `event`, `narrative_text`, issue/effective timestamps, raw JSONB `payload`, and `synced_at`. Alert IDs use NWS identifiers; forecast IDs hash location, product ID, and issuance time.
- `weather_embeddings`: `id`, `document_id` foreign key with cascade delete, `chunk_index`, `chunk_text`, `embedding VECTOR(384)`, `model_name`, and `created_at`. A unique `(document_id, chunk_index)` constraint plus document and HNSW `vector_cosine_ops` indexes support incremental ingestion and cosine retrieval.
- Long text uses sliding windows of **800 characters with 100-character overlap** (700-character advance). Short NWS narratives produce one chunk. The model is **`sentence-transformers/all-MiniLM-L6-v2`**, producing **384 dimensions** compatible with the existing news pipeline.
- `weather_schema.py` contains the idempotent DDL for both tables. The app and ingestion script call it through the same psycopg2 `lakebase.get_connection()` pattern.

## Run end-to-end

From the project root:

1. Install dependencies:
   ```
   pip install databricks-sdk psycopg2-binary sentence-transformers requests flask sqlalchemy
   ```
2. Configure the existing `database/lakebase-url` secret with `python setup_secrets.py`, or set `LAKEBASE_SECRET_SCOPE` and `LAKEBASE_SECRET_KEY` for your environment.
3. Start the API:
   ```
   python app.py
   ```
4. Sync documents (the endpoint creates the document table):
   ```
   curl -X POST http://localhost:8000/weather/sync \
     -H "Content-Type: application/json" \
     -d '{"locations": ["Chicago, IL", "Austin, TX"], "limit": 50}'
   ```
5. Embed all documents without embeddings and create the vector table/index:
   ```
   python ingest_weather_embeddings.py
   ```
6. Search with cosine similarity:
   ```
   curl -X POST http://localhost:8000/weather/search \
     -H "Content-Type: application/json" \
     -d '{"query": "risk of flooding near rivers", "top_k": 5}'
   ```

The search endpoint validates non-empty queries, clamps `top_k` to 1–20, and returns an empty `matches` array when no vectors exist.

## Limitations and possible improvements

- Alerts currently prefer `description` over `instruction`; combining both would preserve all guidance.
- Only the latest Area Forecast Discussion per office is synced. Detailed gridpoint forecasts and full product history are not included.
- City/state geocoding depends on Open-Meteo availability and rates; a local gazetteer or cached coordinates would reduce that dependency.
- Ingestion skips documents that already have any embedding, so an updated alert narrative is not automatically re-embedded. A narrative hash or source `synced_at` comparison would detect stale vectors.
- Encoding is single-process and the search model is held in app memory. For larger corpora, use a model server, batching/parallel workers, and monitor HNSW recall versus build time.
- The pipeline has not been deployed or integration-tested in this environment; add automated tests and production app configuration before scheduling it.
