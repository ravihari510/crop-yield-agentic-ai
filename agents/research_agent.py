"""Research Agent — pure RAG question-answering for general agricultural knowledge."""
from __future__ import annotations

from config.models import get_reasoning_model_with_fallback
from config.settings import RETRIEVAL_K
from agents.prompts import RESEARCH_SYSTEM_PROMPT
from agents.state import AgentMessage, AgentState
from agents.utils import log
from rag.retriever import format_context, get_relevant_docs


def research_agent_node(state: AgentState) -> dict:
    activity_log = list(state.get("activity_log", []))
    query = state["user_query"]

    log(activity_log, "ResearchAgent", f"RAG retrieval for: \"{query}\"")
    docs = get_relevant_docs(query, k=RETRIEVAL_K)
    rag_context = format_context(docs)
    sources = sorted({d["source"] for d in docs})
    log(activity_log, "ResearchAgent", f"Retrieved {len(docs)} chunks from {len(sources)} source(s).")

    user_content = f"User question: {query}\n\nRetrieved context:\n{rag_context}"
    if state.get("critic_feedback") and state.get("retry_count", 0) > 0:
        user_content += (
            f"\n\nNOTE: Your previous draft was rejected by the Critic Agent with this "
            f"feedback — address it in this revision: {state['critic_feedback']}"
        )
        log(activity_log, "ResearchAgent", "Incorporating Critic feedback into revised draft.")

    log(activity_log, "ResearchAgent", "Synthesising answer with reasoning model.")
    try:
        model = get_reasoning_model_with_fallback()
        response = model.invoke(
            [
                {"role": "system", "content": RESEARCH_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
        )
        draft = response.content
    except Exception as exc:  # noqa: BLE001
        draft = (
            "I was unable to generate an answer because the reasoning model "
            f"could not be reached ({exc}). Please verify your GROQ_API_KEY / "
            "OPENROUTER_API_KEY and try again."
        )
        log(activity_log, "ResearchAgent", f"Model call failed: {exc}")

    messages = list(state.get("agent_messages", []))
    messages.append(
        AgentMessage(
            sender="research", receiver="critic", msg_type="result",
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
