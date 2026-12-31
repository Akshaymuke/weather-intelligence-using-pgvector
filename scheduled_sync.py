"""
Scheduled NWS sync entry point for a Databricks Job.

Uses the same normalizers and id-based upsert as the Flask app. The model is
not needed for this task, so the job does not install sentence-transformers.
"""
import sys
from pathlib import Path

# Spark python-file tasks execute the source without defining __file__.
PROJECT_ROOT = Path("/Workspace/Users/aks.m9860@gmail.com/weather-intelligence-using-pgvector")
sys.path.insert(0, str(PROJECT_ROOT))

from app import DEFAULT_WEATHER_LOCATIONS, _upsert_weather_documents
from weather_client import WeatherClient
from weather_schema import ensure_weather_documents_table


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
