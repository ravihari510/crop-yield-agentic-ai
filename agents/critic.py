"""Critic Agent — Reflection / Self-Critique pattern.

Reviews every draft response before it reaches the user. Can reject a response
and send it back to the originating agent for one retry (capped by
MAX_CRITIC_RETRIES) before it is force-approved with a disclaimer.
"""
from __future__ import annotations

from config.models import get_reasoning_model_with_fallback
from config.settings import MAX_CRITIC_RETRIES
from agents.prompts import CRITIC_SYSTEM_PROMPT
from agents.state import AgentMessage, AgentState
from agents.utils import extract_json, log

DISCLAIMER = (
    "\n\n---\n*Note: This response did not fully pass the automated quality review "
    "after a retry and is presented with reduced confidence. Please verify key "
    "figures independently.*"
)


def critic_node(state: AgentState) -> dict:
    activity_log = list(state.get("activity_log", []))
    draft = state.get("draft_response", "")
    query = state["user_query"]
    rag_context = state.get("rag_context", "")

    log(activity_log, "Critic", "Evaluating draft for grounding, completeness, and hallucinations.")

    verdict = {}
    try:
        model = get_reasoning_model_with_fallback()
        user_content = (
            f"Original query: {query}\n\nRetrieved context:\n{rag_context}\n\n"
            f"Draft response to review:\n{draft}"
        )
        response = model.invoke(
            [
                {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
        )
        verdict = extract_json(response.content)
    except Exception as exc:  # noqa: BLE001
        log(activity_log, "Critic", f"Critic model call failed ({exc}) — auto-approving draft.")
        verdict = {"approved": True, "feedback": "", "issues": []}

    if "approved" not in verdict:
        # Unparsable verdict — fail open so the graph always terminates.
        verdict = {"approved": True, "feedback": "", "issues": []}

    approved = bool(verdict.get("approved"))
    feedback = verdict.get("feedback", "")
    retry_count = state.get("retry_count", 0)

    messages = list(state.get("agent_messages", []))
    messages.append(
        AgentMessage(
            sender="critic", receiver=state["intent"], msg_type="approval" if approved else "feedback",
            content=verdict,
        ).to_dict()
    )

    if approved:
        log(activity_log, "Critic", "Approved. Sending final response to user.")
        return {
            "critic_approved": True,
            "critic_feedback": feedback,
            "final_response": draft,
            "agent_messages": messages,
            "activity_log": activity_log,
        }

    if retry_count < MAX_CRITIC_RETRIES:
        log(activity_log, "Critic", f"Rejected: {feedback or 'no reason given'}. Requesting one retry.")
        return {
            "critic_approved": False,
            "critic_feedback": feedback,
            "retry_count": retry_count + 1,
            "agent_messages": messages,
            "activity_log": activity_log,
        }

    log(activity_log, "Critic", "Rejected again after retry — forwarding to user with disclaimer.")
    return {
        "critic_approved": True,  # force end of the reflection loop
        "critic_feedback": feedback,
        "final_response": draft + DISCLAIMER,
        "agent_messages": messages,
        "activity_log": activity_log,
    }


def critic_decision(state: AgentState) -> str:
    """Conditional-edge function: end, or retry the originating worker agent."""
    if state.get("critic_approved"):
        return "end"
    if state["intent"] == "prediction":
        return "retry_prediction"
    if state["intent"] == "data":
        return "retry_data"
    return "retry_research"
