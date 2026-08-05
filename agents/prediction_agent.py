"""Prediction Agent — RAG-enhanced reasoning.

Retrieves relevant agricultural documents, combines them with weather context,
and asks the strong reasoning model (Groq Llama 3.3 70B, falling back to
OpenRouter GPT-4o-mini) to produce a structured yield prediction.
"""
from __future__ import annotations

from config.models import get_reasoning_model_with_fallback
from config.settings import RETRIEVAL_K
from agents.prompts import PREDICTION_SYSTEM_PROMPT
from agents.state import AgentMessage, AgentState
from agents.utils import log
from rag.retriever import format_context, get_relevant_docs


def prediction_agent_node(state: AgentState) -> dict:
    activity_log = list(state.get("activity_log", []))
    query = state["user_query"]
    district = state.get("district", "")
    crop = state.get("crop", "")

    retrieval_query = " ".join(filter(None, [query, district, crop]))
    log(activity_log, "PredictionAgent", f"RAG retrieval for: \"{retrieval_query}\"")
    docs = get_relevant_docs(retrieval_query, k=RETRIEVAL_K)
    rag_context = format_context(docs)
    sources = sorted({d["source"] for d in docs})
    log(activity_log, "PredictionAgent", f"Retrieved {len(docs)} chunks from {len(sources)} source(s).")

    weather_data = state.get("weather_data", {})
    weather_summary = _summarize_weather(weather_data)

    user_content = (
        f"User question: {query}\n\n"
        f"District: {district or 'not specified'}\n"
        f"Crop: {crop or 'not specified'}\n\n"
        f"Weather context:\n{weather_summary}\n\n"
        f"Retrieved agricultural context:\n{rag_context}"
    )

    if state.get("critic_feedback") and state.get("retry_count", 0) > 0:
        user_content += (
            f"\n\nNOTE: Your previous draft was rejected by the Critic Agent with this "
            f"feedback — address it in this revision: {state['critic_feedback']}"
        )
        log(activity_log, "PredictionAgent", "Incorporating Critic feedback into revised draft.")

    log(activity_log, "PredictionAgent", "Generating prediction with reasoning model.")
    try:
        model = get_reasoning_model_with_fallback()
        response = model.invoke(
            [
                {"role": "system", "content": PREDICTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
        )
        draft = response.content
    except Exception as exc:  # noqa: BLE001
        draft = (
            "I was unable to generate a prediction because the reasoning model "
            f"could not be reached ({exc}). Please verify your GROQ_API_KEY / "
            "OPENROUTER_API_KEY and try again."
        )
        log(activity_log, "PredictionAgent", f"Model call failed: {exc}")

    messages = list(state.get("agent_messages", []))
    messages.append(
        AgentMessage(
            sender="prediction", receiver="critic", msg_type="result",
            content={"draft_response": draft, "sources": sources},
        ).to_dict()
    )

    return {
        "draft_response": draft,
        "rag_context": rag_context,
        "sources": sources,
        "agent_messages": messages,
        "activity_log": activity_log,
    }


def _summarize_weather(weather_data: dict) -> str:
    if not weather_data:
        return "No weather data available."
    current = weather_data.get("current", {})
    historical = weather_data.get("historical", {})
    if not current.get("success"):
        return "Weather data unavailable (API error)."
    return (
        f"District: {weather_data.get('district')}\n"
        f"Current temperature: {current.get('temperature_c')} C\n"
        f"Current humidity: {current.get('humidity_pct')}%\n"
        f"Next 7-day rainfall total: {current.get('next_7d_precipitation_sum_mm')} mm\n"
        f"Last 90-day avg daily rainfall: {historical.get('avg_daily_precipitation_mm')} mm"
    )
