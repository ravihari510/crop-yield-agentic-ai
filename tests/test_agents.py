"""Smoke tests. Tests that need live LLM calls are skipped automatically when
GROQ_API_KEY isn't set, so `pytest` works out of the box without secrets."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.state import AgentMessage, initial_state
from agents.utils import extract_json
from tools.weather import get_district_coordinates

HAS_GROQ_KEY = bool(os.environ.get("GROQ_API_KEY"))


def test_initial_state_shape():
    state = initial_state("What is the rice yield in Anuradhapura?")
    assert state["user_query"] == "What is the rice yield in Anuradhapura?"
    assert state["intent"] == ""
    assert state["retry_count"] == 0
    assert state["agent_messages"] == []
    assert state["activity_log"] == []


def test_agent_message_to_dict():
    msg = AgentMessage(sender="orchestrator", receiver="data", msg_type="task", content={"a": 1})
    d = msg.to_dict()
    assert d["sender"] == "orchestrator"
    assert d["msg_type"] == "task"
    assert "timestamp" in d


def test_extract_json_plain():
    assert extract_json('{"intent": "prediction"}') == {"intent": "prediction"}


def test_extract_json_with_fences():
    text = '```json\n{"intent": "research", "needs_data": false}\n```'
    assert extract_json(text) == {"intent": "research", "needs_data": False}


def test_extract_json_with_commentary():
    text = 'Sure, here is the answer:\n{"approved": true, "feedback": "looks good"}\nHope that helps.'
    result = extract_json(text)
    assert result["approved"] is True


def test_extract_json_invalid_returns_empty():
    assert extract_json("not json at all") == {}


def test_district_coordinates_known():
    result = get_district_coordinates("Anuradhapura")
    assert result["found"] is True
    assert result["lat"] == pytest.approx(8.3114)


def test_district_coordinates_case_insensitive_and_spacing():
    result = get_district_coordinates("nuwara eliya")
    assert result["found"] is True
    result2 = get_district_coordinates("NuwaraEliya")
    assert result2["found"] is True


def test_district_coordinates_unknown():
    result = get_district_coordinates("Atlantis")
    assert result["found"] is False


def test_orchestrator_regex_fallback_prediction():
    from agents.orchestrator import _regex_fallback_extract

    parsed = _regex_fallback_extract("Predict the rice yield for Anuradhapura next season")
    assert parsed["intent"] == "prediction"
    assert parsed["district"] == "Anuradhapura"
    assert parsed["crop"] == "rice"
    assert parsed["needs_data"] is True


def test_orchestrator_regex_fallback_data():
    from agents.orchestrator import _regex_fallback_extract

    parsed = _regex_fallback_extract("What is the current rainfall in Galle?")
    assert parsed["intent"] == "data"


def test_orchestrator_regex_fallback_research():
    from agents.orchestrator import _regex_fallback_extract

    parsed = _regex_fallback_extract("What is the best fertiliser for paddy?")
    assert parsed["intent"] == "research"


def test_route_query_conditional_edges():
    from agents.orchestrator import route_query

    assert route_query({"intent": "prediction", "needs_data": True}) == "prediction_with_data"
    assert route_query({"intent": "prediction", "needs_data": False}) == "prediction"
    assert route_query({"intent": "data", "needs_data": False}) == "data"
    assert route_query({"intent": "research", "needs_data": False}) == "research"


def test_critic_decision_approved_ends():
    from agents.critic import critic_decision

    assert critic_decision({"critic_approved": True, "intent": "prediction"}) == "end"


def test_critic_decision_rejected_routes_to_originator():
    from agents.critic import critic_decision

    assert critic_decision({"critic_approved": False, "intent": "prediction"}) == "retry_prediction"
    assert critic_decision({"critic_approved": False, "intent": "research"}) == "retry_research"
    assert critic_decision({"critic_approved": False, "intent": "data"}) == "retry_data"


def test_weather_current_success_shape():
    with patch("tools.weather.requests.get") as mock_get:
        mock_get.return_value.raise_for_status = lambda: None
        mock_get.return_value.json = lambda: {
            "current": {
                "temperature_2m": 30.5, "relative_humidity_2m": 75,
                "precipitation": 0.0, "wind_speed_10m": 12.0,
            },
            "daily": {"precipitation_sum": [1.0, 2.0], "temperature_2m_max": [31], "temperature_2m_min": [24]},
        }
        from tools.weather import get_current_weather

        result = get_current_weather(8.3114, 80.4037)
        assert result["success"] is True
        assert result["temperature_c"] == 30.5
        assert result["next_7d_precipitation_sum_mm"] == 3.0


def test_weather_handles_request_exception():
    import requests

    with patch("tools.weather.requests.get", side_effect=requests.RequestException("timeout")):
        from tools.weather import get_current_weather

        result = get_current_weather(8.3114, 80.4037)
        assert result["success"] is False
        assert "timeout" in result["error"]


def test_data_agent_formats_data_response_without_llm():
    from agents.data_agent import _format_data_response

    weather_data = {
        "district": "Galle",
        "current": {
            "success": True, "temperature_c": 29.0, "humidity_pct": 80,
            "precipitation_mm": 1.2, "wind_speed_kmh": 10.0,
            "next_7d_precipitation_sum_mm": 40.0,
        },
        "historical": {"success": False},
    }
    text = _format_data_response(weather_data)
    assert "Galle" in text
    assert "29.0" in text


@pytest.mark.skipif(not HAS_GROQ_KEY, reason="GROQ_API_KEY not set — skipping graph build/LLM smoke test")
def test_workflow_compiles():
    from graph.workflow import build_workflow

    app = build_workflow()
    assert app is not None


def test_workflow_graph_structure_without_llm_calls():
    """The graph should compile even without API keys — node functions are only
    invoked when the graph runs, not at compile time."""
    from graph.workflow import build_workflow

    app = build_workflow()
    assert app is not None
