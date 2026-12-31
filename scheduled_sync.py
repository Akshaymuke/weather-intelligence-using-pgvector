"""
Scheduled NWS sync entry point for a Databricks Job.

Uses the same normalizers and id-based upsert as the Flask app. The model is
not needed for this task, so the job does not install sentence-transformers.
"""
import json
import os
import sys
from pathlib import Path

# Spark python-file tasks execute the source without defining __file__.
PROJECT_ROOT = Path("/Workspace/Users/aks.m9860@gmail.com/weather-intelligence-using-pgvector")
sys.path.insert(0, str(PROJECT_ROOT))

import lakebase
from weather_client import WeatherClient
from weather_schema import ensure_weather_documents_table

WEATHER_TABLE_NAME = os.environ.get("WEATHER_TABLE_NAME", "weather_documents")
DEFAULT_WEATHER_LOCATIONS = [
    location.strip()
    for location in os.environ.get("WEATHER_LOCATIONS", "Chicago, IL|Austin, TX").split("|")
    if location.strip()
]


def _upsert_weather_documents(documents: list[dict]) -> int:
    """Mirror the app's stable-id upsert without importing Flask."""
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


def main():
    ensure_weather_documents_table()
    client = WeatherClient()
    documents = []
    errors = []
    for location in DEFAULT_WEATHER_LOCATIONS:
        try:
            documents.extend(client.fetch_location_documents(location, limit=50))
        except Exception as exc:
            errors.append({"location": str(location), "error": str(exc)})

    synced = _upsert_weather_documents(documents) if documents else 0
    print(f"Upserted {synced} documents; errors: {errors}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
