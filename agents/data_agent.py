"""Data Agent — ReAct (Reason + Act) pattern.

Reasons about what weather data it needs, calls Open-Meteo tools, observes the
result, and decides whether more calls are needed. The Thought/Action/Observation
trace is written to activity_log so the UI can display it.
"""
from __future__ import annotations

from agents.state import AgentMessage, AgentState
from agents.utils import log
from tools.weather import get_current_weather, get_district_coordinates, get_historical_weather

DEFAULT_DISTRICT = "Colombo"


def data_agent_node(state: AgentState) -> dict:
    activity_log = list(state.get("activity_log", []))
    district = state.get("district") or DEFAULT_DISTRICT
    if not state.get("district"):
        log(
            activity_log, "DataAgent",
            f"No district detected in query — defaulting to {DEFAULT_DISTRICT}.",
        )

    log(activity_log, "DataAgent", f"Thought: I need coordinates for '{district}'.")
    coords = get_district_coordinates(district)

    if not coords["found"]:
        log(activity_log, "DataAgent", f"Observation: '{district}' not recognised, defaulting to {DEFAULT_DISTRICT}.")
        district = DEFAULT_DISTRICT
        coords = get_district_coordinates(district)

    log(activity_log, "DataAgent", f"Action: get_district_coordinates('{district}')")
    log(activity_log, "DataAgent", f"Observation: lat={coords['lat']}, lon={coords['lon']}")

    log(activity_log, "DataAgent", "Thought: Now fetch current + 7-day forecast weather.")
    log(activity_log, "DataAgent", f"Action: get_current_weather({coords['lat']}, {coords['lon']})")
    current = get_current_weather(coords["lat"], coords["lon"])

    if current.get("success"):
        log(
            activity_log, "DataAgent",
            f"Observation: temp={current.get('temperature_c')}C, "
            f"humidity={current.get('humidity_pct')}%, "
            f"7d rainfall sum={current.get('next_7d_precipitation_sum_mm')}mm",
        )
    else:
        log(activity_log, "DataAgent", f"Observation: weather API error — {current.get('error')}")

    log(activity_log, "DataAgent", "Thought: Also fetching recent historical rainfall for trend context.")
    log(activity_log, "DataAgent", f"Action: get_historical_weather({coords['lat']}, {coords['lon']})")
    historical = get_historical_weather(coords["lat"], coords["lon"])

    if historical.get("success"):
        log(
            activity_log, "DataAgent",
            f"Observation: last-90-day avg daily rainfall = "
            f"{historical.get('avg_daily_precipitation_mm')}mm",
        )
    else:
        log(activity_log, "DataAgent", f"Observation: historical API error — {historical.get('error')}")

    log(activity_log, "DataAgent", "Thought: Data sufficient. Writing to shared state.")

    weather_data = {
        "district": district,
        "coordinates": {"lat": coords["lat"], "lon": coords["lon"]},
        "current": current,
        "historical": historical,
    }

    messages = list(state.get("agent_messages", []))
    messages.append(
        AgentMessage(
            sender="data",
            receiver="prediction" if state["intent"] == "prediction" else "critic",
            msg_type="result",
            content={"weather_data": weather_data},
        ).to_dict()
    )

    result: dict = {
        "district": district,
        "weather_data": weather_data,
        "agent_messages": messages,
        "activity_log": activity_log,
    }

    if state["intent"] == "data":
        # Pure data query — no prediction/RAG step follows, so the Data Agent
        # formats the final draft itself before handing off to the Critic.
        result["draft_response"] = _format_data_response(weather_data)

    return result


def _format_data_response(weather_data: dict) -> str:
    current = weather_data.get("current", {})
    historical = weather_data.get("historical", {})
    district = weather_data.get("district", "the requested district")

    if not current.get("success"):
        return f"Sorry, I couldn't fetch live weather data for {district} right now."

    lines = [
        f"**Weather data for {district}**",
        f"- Current temperature: {current.get('temperature_c')} C",
        f"- Current humidity: {current.get('humidity_pct')}%",
        f"- Current precipitation: {current.get('precipitation_mm')} mm",
        f"- Wind speed: {current.get('wind_speed_kmh')} km/h",
        f"- Next 7-day total rainfall: {current.get('next_7d_precipitation_sum_mm')} mm",
    ]
    if historical.get("success"):
        lines.append(
            f"- Last 90-day average daily rainfall: "
            f"{historical.get('avg_daily_precipitation_mm')} mm "
            f"({historical.get('start_date')} to {historical.get('end_date')})"
        )
    lines.append("\n*Source: Open-Meteo forecast and historical archive APIs.*")
    return "\n".join(lines)
