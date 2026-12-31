# weather-intelligence-using-pgvector

A Databricks app that syncs U.S. National Weather Service alerts and Area Forecast Discussions into Lakebase, embeds their narratives with pgvector, and provides semantic search with an optional grounded LLM summary.

## Features

- NWS document synchronization and incremental 384-dimensional embeddings.
- Cosine-similarity retrieval over alert and forecast chunks.
- `POST /weather/search` for JSON search results.
- `GET /weather/search?query=...&top_k=...` with a natural-language RAG summary of the top results.
- Web UI at `/` for synchronization, semantic search, AI summaries, and match details.

## Quick start

See [README_WEATHER.md](./README_WEATHER.md) for schema details, secrets, ingestion, API usage, and operational limitations.

```bash
pip install databricks-sdk psycopg2-binary sentence-transformers requests flask sqlalchemy
python app.py
```

Then open `http://localhost:8000/`, sync documents, and run `python ingest_weather_embeddings.py` to build embeddings. The AI Gateway model can be overridden with `WEATHER_LLM_MODEL`; summary failures are returned separately without suppressing search matches.