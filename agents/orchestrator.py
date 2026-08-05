"""Orchestrator Agent — Planning / Task-Decomposition pattern.

Classifies the user's query intent and (for prediction queries that need
weather context first) decomposes the task into: fetch data -> then predict.
Uses the fast/cheap Groq model since this is a lightweight classification task.
"""
from __future__ import annotations

from config.models import get_fast_model
from config.settings import DISTRICT_COORDINATES, SUPPORTED_CROPS
from agents.prompts import ORCHESTRATOR_SYSTEM_PROMPT
from agents.state import AgentMessage, AgentState
from agents.utils import extract_json, log

VALID_INTENTS = {"prediction", "data", "research"}


def _regex_fallback_extract(query: str) -> dict:
    """Used if the LLM call fails or returns unparsable JSON, so the graph
    never crashes on a routing failure."""
    lower = query.lower()
    district = next(
        (name for name in DISTRICT_COORDINATES if name.lower() in lower), None
    )
    crop = next((c for c in SUPPORTED_CROPS if c in lower), None)

    if any(w in lower for w in ["predict", "forecast", "expect", "yield", "harvest"]):
        intent = "prediction"
    elif any(w in lower for w in ["weather", "rainfall", "temperature", "humidity"]):
        intent = "data"
    else:
        intent = "research"

    return {
        "intent": intent,
        "needs_data": intent == "prediction",
        "district": district,
        "crop": crop,
    }


def orchestrator_node(state: AgentState) -> dict:
    query = state["user_query"]
    activity_log = list(state.get("activity_log", []))
    log(activity_log, "Orchestrator", f"Classifying query intent for: \"{query}\"")

    parsed = {}
    try:
        model = get_fast_model()
        response = model.invoke(
            [
                {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ]
        )
        parsed = extract_json(response.content)
    except Exception as exc:  # noqa: BLE001 - route failures must not crash the graph
        log(activity_log, "Orchestrator", f"LLM routing failed ({exc}), using keyword fallback.")

    if not parsed or parsed.get("intent") not in VALID_INTENTS:
        parsed = _regex_fallback_extract(query)

    intent = parsed.get("intent", "research")
    needs_data = bool(parsed.get("needs_data", False))
    district = parsed.get("district") or _regex_fallback_extract(query)["district"] or ""
    crop = parsed.get("crop") or _regex_fallback_extract(query)["crop"] or ""

    log(
        activity_log,
        "Orchestrator",
        f"intent={intent}, needs_data={needs_data}, district={district or 'n/a'}, crop={crop or 'n/a'}",
    )

    messages = list(state.get("agent_messages", []))
    messages.append(
        AgentMessage(
            sender="orchestrator",
            receiver="data" if needs_data or intent == "data" else intent,
            msg_type="task",
            content={"intent": intent, "district": district, "crop": crop, "query": query},
        ).to_dict()
    )

    return {
        "intent": intent,
        "needs_data": needs_data,
        "district": district,
        "crop": crop,
        "agent_messages": messages,
        "activity_log": activity_log,
        "retry_count": 0,
    }


def route_query(state: AgentState) -> str:
    """Conditional-edge function reading state['intent'] / needs_data."""
    if state["intent"] == "prediction" and state.get("needs_data"):
        return "prediction_with_data"
    if state["intent"] == "prediction":
        return "prediction"
    if state["intent"] == "data":
        return "data"
    return "research"
