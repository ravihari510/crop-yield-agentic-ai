"""Assembles the LangGraph StateGraph wiring all 5 agents together."""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from agents.critic import critic_decision, critic_node
from agents.data_agent import data_agent_node
from agents.orchestrator import orchestrator_node, route_query
from agents.prediction_agent import prediction_agent_node
from agents.research_agent import research_agent_node
from agents.state import AgentState


def build_workflow():
    workflow = StateGraph(AgentState)

    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("data_agent", data_agent_node)
    workflow.add_node("prediction_agent", prediction_agent_node)
    workflow.add_node("research_agent", research_agent_node)
    workflow.add_node("critic", critic_node)

    workflow.set_entry_point("orchestrator")

    workflow.add_conditional_edges(
        "orchestrator",
        route_query,
        {
            "prediction_with_data": "data_agent",
            "prediction": "prediction_agent",
            "research": "research_agent",
            "data": "data_agent",
        },
    )

    workflow.add_conditional_edges(
        "data_agent",
        lambda s: "prediction_agent" if s["intent"] == "prediction" else "critic",
        {"prediction_agent": "prediction_agent", "critic": "critic"},
    )

    workflow.add_edge("prediction_agent", "critic")
    workflow.add_edge("research_agent", "critic")

    workflow.add_conditional_edges(
        "critic",
        critic_decision,
        {
            "end": END,
            "retry_prediction": "prediction_agent",
            "retry_research": "research_agent",
            "retry_data": "data_agent",
        },
    )

    return workflow.compile()


_compiled_app = None


def create_workflow():
    """Compile once and reuse — LangGraph apps are stateless/re-entrant per invoke()."""
    global _compiled_app
    if _compiled_app is None:
        _compiled_app = build_workflow()
    return _compiled_app
