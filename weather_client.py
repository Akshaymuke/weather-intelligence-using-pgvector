"""
Client for the U.S. National Weather Service API (api.weather.gov).

The NWS API does not require an API key. City/state inputs are geocoded
with Open-Meteo's key-free geocoding endpoint, then resolved to an NWS
grid point. Responses retain raw JSON payloads for provenance.
"""

import hashlib
import os
import re
from typing import Any

import requests

_BASE_URL = os.environ.get("WEATHER_API_BASE_URL", "https://api.weather.gov")
_GEOCODING_URL = os.environ.get(
    "WEATHER_GEOCODING_URL", "https://geocoding-api.open-meteo.com/v1/search"
)
_USER_AGENT = os.environ.get(
    "WEATHER_USER_AGENT", "weather-intelligence-using-pgvector/1.0"
)
_DEFAULT_TIMEOUT = 30


class WeatherClient:
    """Resolve locations and fetch normalized NWS alerts and discussions."""

    def __init__(
        self,
        base_url: str | None = None,
        geocoding_url: str | None = None,
        timeout: int = _DEFAULT_TIMEOUT,
        user_agent: str | None = None,
    ):
        self.base_url = (base_url or _BASE_URL).rstrip("/")
        self.geocoding_url = geocoding_url or _GEOCODING_URL
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": user_agent or _USER_AGENT,
                "Accept": "application/geo+json",
            }
        )

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = self._session.get(
            f"{self.base_url}{path}", params=params, timeout=self.timeout
        )
        resp.raise_for_status()
        return resp.json()

    def _geocode_city(self, city: str, state: str) -> dict[str, Any]:
        """Return latitude/longitude for a city and state abbreviation."""
        resp = self._session.get(
            self.geocoding_url,
            params={
                "name": f"{city}, {state.upper()}",
                "countryCode": "US",
                "count": 1,
                "format": "json",
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        if not results:
            raise ValueError(f"Could not geocode location: {city}, {state}")
        result = results[0]
        return {
            "lat": float(result["latitude"]),
            "lon": float(result["longitude"]),
            "location": f"{result.get('name', city)}, {state.upper()}",
        }

    def resolve_location(self, location: str | dict[str, Any]) -> dict[str, Any]:
        """
        Resolve 'City, ST', 'lat,lon', or {'lat': ..., 'lon': ...} input.

        The returned dictionary contains latitude, longitude, a display
        location, and the original user-supplied location.
        """
        if isinstance(location, dict):
            lat = float(location["lat"])
            lon = float(location["lon"])
            original = location.get("location") or f"{lat},{lon}"
        elif isinstance(location, str):
            original = location.strip()
            if not original:
                raise ValueError("Location cannot be empty")

            coordinate = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$", original)
            if coordinate:
                lat, lon = float(coordinate.group(1)), float(coordinate.group(2))
            else:
                city_state = original.split(",", 1)
                if len(city_state) != 2 or not all(part.strip() for part in city_state):
                    raise ValueError(
                        f"Unsupported location {original!r}; use 'City, ST' or 'lat,lon'"
                    )
                city, state = (part.strip() for part in city_state)
                geocoded = self._geocode_city(city, state)
                lat, lon = geocoded["lat"], geocoded["lon"]
        else:
            raise ValueError("Each location must be a string or a lat/lon dictionary")

        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"Invalid latitude/longitude: {lat},{lon}")

        return {"lat": lat, "lon": lon, "location": original}

    def get_grid_point(self, lat: float, lon: float) -> dict[str, Any]:
        """Resolve a coordinate to its NWS forecast office and grid point."""
        data = self.get(f"/points/{lat},{lon}")
        properties = data.get("properties", data)
        cwa = properties.get("cwa") or properties.get("gridId")
        if not cwa:
            raise ValueError(f"NWS did not return a grid point for {lat},{lon}")
        return {"properties": properties, "cwa": cwa.upper()}

    def get_active_alerts(self, lat: float, lon: float) -> list[dict[str, Any]]:
        """Return full GeoJSON features for alerts active at a coordinate."""
        data = self.get("/alerts/active", params={"point": f"{lat},{lon}"})
        return data.get("features", [])

    def get_latest_forecast_discussion(self, cwa: str) -> dict[str, Any]:
        """Return the latest Area Forecast Discussion for an NWS office."""
        return self.get(f"/products/types/AFD/locations/{cwa}/latest")

    def alert_document(
        self, feature: dict[str, Any], location: str
    ) -> dict[str, Any]:
        """Normalize one NWS alert feature into a weather_documents record."""
        properties = feature.get("properties", feature)
        alert_id = properties.get("id") or feature.get("id")
        if not alert_id:
            raise ValueError("Active alert is missing an id")

        issued_at = properties.get("sent") or properties.get("effective")
        effective_at = properties.get("effective") or properties.get("onset") or issued_at
        headline = properties.get("headline") or properties.get("event")
        event = properties.get("event") or properties.get("headline")
        narrative = properties.get("description") or properties.get("instruction")

        return {
            "id": f"nws-alert:{alert_id}",
            "location": location,
            "source_type": "alert",
            "headline": headline,
            "event": event,
            "narrative_text": narrative,
            "issued_at": issued_at,
            "effective_at": effective_at,
            "payload": feature,
        }

    def forecast_document(
        self, product: dict[str, Any], location: str
    ) -> dict[str, Any]:
        """Normalize one NWS Area Forecast Discussion into a document record."""
        product_id = product.get("id") or product.get("@id")
        issued_at = product.get("issuanceTime")
        if not product_id or not issued_at:
            raise ValueError("Forecast discussion is missing id or issuanceTime")

        # Include location so identical office products synced for different
        # input locations remain separate, as required for per-location ETL.
        stable_material = f"{location}|{product_id}|{issued_at}"
        document_id = hashlib.sha256(stable_material.encode("utf-8")).hexdigest()

        return {
            "id": f"nws-forecast:{document_id}",
            "location": location,
            "source_type": "forecast",
            "headline": product.get("productName") or "Area Forecast Discussion",
            "event": product.get("productCode") or "AFD",
            "narrative_text": product.get("productText"),
            "issued_at": issued_at,
            "effective_at": issued_at,
            "payload": product,
        }

    def _location_grid(self, location: str | dict[str, Any]) -> dict[str, Any]:
        """Resolve a location and its NWS grid/display metadata once."""
        resolved = self.resolve_location(location)
        lat, lon = resolved["lat"], resolved["lon"]
        grid = self.get_grid_point(lat, lon)
        properties = grid["properties"]

        relative = properties.get("relativeLocation", {}).get("properties", {})
        city = relative.get("city")
        state = relative.get("state")
        display_location = (
            f"{city}, {state}" if city and state else resolved["location"]
        )
        return {
            "lat": lat,
            "lon": lon,
            "cwa": grid["cwa"],
            "location": display_location,
        }

    def fetch_alert_documents(
        self, location: str | dict[str, Any], limit: int = 50
    ) -> list[dict[str, Any]]:
        """Fetch normalized active-alert documents for one location."""
        context = self._location_grid(location)
        return [
            self.alert_document(feature, context["location"])
            for feature in self.get_active_alerts(context["lat"], context["lon"])[:limit]
        ]

    def fetch_forecast_document(
        self, location: str | dict[str, Any]
    ) -> dict[str, Any]:
        """Fetch the latest normalized forecast discussion for one location."""
        context = self._location_grid(location)
        discussion = self.get_latest_forecast_discussion(context["cwa"])
        return self.forecast_document(discussion, context["location"])

    def fetch_location_documents(
        self, location: str | dict[str, Any], limit: int = 50
    ) -> list[dict[str, Any]]:
        """Fetch alerts and the latest forecast discussion for one location."""
        documents = self.fetch_alert_documents(location, limit=limit)
        documents.append(self.fetch_forecast_document(location))
        return documents
