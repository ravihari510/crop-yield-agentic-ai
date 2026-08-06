"""Open-Meteo API wrapper functions used by the Data Agent's ReAct loop."""
from __future__ import annotations

from datetime import date, timedelta

import requests

from config.settings import (
    DISTRICT_COORDINATES,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_FORECAST_URL,
)


def get_district_coordinates(district_name: str) -> dict:
    """Map a Sri Lankan district name to its centroid lat/lon.

    Matching is case-insensitive and tolerant of minor spacing differences
    (e.g. 'nuwaraeliya' -> 'Nuwara Eliya').
    """
    normalized = district_name.strip().lower().replace(" ", "")
    for name, (lat, lon) in DISTRICT_COORDINATES.items():
        if name.lower().replace(" ", "") == normalized:
            return {"district": name, "lat": lat, "lon": lon, "found": True}
    return {"district": district_name, "lat": None, "lon": None, "found": False}


def get_current_weather(lat: float, lon: float, timeout: int = 10) -> dict:
    """Fetch current + short-range forecast weather for a coordinate from Open-Meteo."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min",
        "forecast_days": 7,
        "timezone": "Asia/Colombo",
    }
    try:
        resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        current = data.get("current", {})
        daily = data.get("daily", {})
        return {
            "success": True,
            "temperature_c": current.get("temperature_2m"),
            "humidity_pct": current.get("relative_humidity_2m"),
            "precipitation_mm": current.get("precipitation"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "next_7d_precipitation_sum_mm": sum(
                v for v in daily.get("precipitation_sum", []) if v is not None
            ),
            "next_7d_temp_max_c": daily.get("temperature_2m_max"),
            "next_7d_temp_min_c": daily.get("temperature_2m_min"),
            "raw": data,
        }
    except requests.RequestException as exc:
        return {"success": False, "error": str(exc)}


def get_historical_weather(
    lat: float, lon: float, start_date: str | None = None, end_date: str | None = None,
    timeout: int = 10,
) -> dict:
    """Fetch historical daily weather (default: last 90 days) from Open-Meteo's archive API."""
    if end_date is None:
        end_date = (date.today() - timedelta(days=5)).isoformat()
    if start_date is None:
        start_date = (date.today() - timedelta(days=95)).isoformat()

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min",
        "timezone": "Asia/Colombo",
    }
    try:
        resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        daily = data.get("daily", {})
        precip = [v for v in daily.get("precipitation_sum", []) if v is not None]
        return {
            "success": True,
            "start_date": start_date,
            "end_date": end_date,
            "total_precipitation_mm": sum(precip) if precip else None,
            "avg_daily_precipitation_mm": (sum(precip) / len(precip)) if precip else None,
            "temp_max_c": daily.get("temperature_2m_max"),
            "temp_min_c": daily.get("temperature_2m_min"),
        }
    except requests.RequestException as exc:
        return {"success": False, "error": str(exc)}
