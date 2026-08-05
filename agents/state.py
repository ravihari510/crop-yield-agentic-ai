"""Shared state schema that flows through the LangGraph StateGraph, and the
structured agent-to-agent message format described in the blueprint (Sec. 6)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    user_query: str
    intent: str  # 'prediction' | 'research' | 'data'
    needs_data: bool
    district: str
    crop: str
    weather_data: dict
    rag_context: str
    sources: list[str]
    agent_messages: list[dict]
    activity_log: list[str]
    draft_response: str
    critic_feedback: str
    critic_approved: bool
    retry_count: int
    final_response: str
    error: str


@dataclass
class AgentMessage:
    sender: str  # 'orchestrator' | 'data' | 'prediction' | 'research' | 'critic'
    receiver: str
    msg_type: str  # 'task' | 'result' | 'feedback' | 'approval'
    content: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "msg_type": self.msg_type,
            "content": self.content,
            "timestamp": self.timestamp,
        }


def initial_state(user_query: str) -> AgentState:
    return AgentState(
        user_query=user_query,
        intent="",
        needs_data=False,
        district="",
        crop="",
        weather_data={},
        rag_context="",
        sources=[],
        agent_messages=[],
        activity_log=[],
        draft_response="",
        critic_feedback="",
        critic_approved=False,
        retry_count=0,
        final_response="",
        error="",
    )
