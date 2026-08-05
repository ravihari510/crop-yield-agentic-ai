"""Streamlit entry point for the Sri Lanka Crop Yield Prediction agentic AI system."""
from __future__ import annotations

import streamlit as st

from config.settings import CHROMA_PERSIST_DIR, DOCUMENTS_DIR
from graph.workflow import create_workflow
from agents.state import initial_state

st.set_page_config(page_title="CropYield AI", page_icon="🌾", layout="wide")


@st.cache_resource(show_spinner=False)
def get_workflow():
    return create_workflow()


def knowledge_base_ready() -> bool:
    try:
        from rag.retriever import get_vectorstore

        return get_vectorstore()._collection.count() > 0  # noqa: SLF001
    except Exception:
        return False


st.title("🌾 Sri Lanka Crop Yield Prediction System")
st.caption("Powered by Agentic AI with multi-source data fusion — weather, RAG knowledge base, and LLM reasoning.")
st.warning(
    "⚠️ Predictions are AI-generated estimates based on available data and general "
    "agricultural knowledge. They are **not** verified official forecasts.",
    icon="⚠️",
)

kb_ready = knowledge_base_ready()

with st.sidebar:
    st.header("System Status")
    st.write("Knowledge base:", "🟢 Ready" if kb_ready else "🔴 Not built")
    if not kb_ready:
        st.info(
            f"No documents are indexed yet. Add 20+ .txt/.pdf files to "
            f"`{DOCUMENTS_DIR}` then click below."
        )
        if st.button("Build knowledge base now"):
            with st.spinner("Ingesting documents and building ChromaDB index..."):
                try:
                    from rag.ingest import build_vectorstore

                    build_vectorstore()
                    st.cache_resource.clear()
                    st.success("Knowledge base built. Reload the page.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Ingestion failed: {exc}")

    st.divider()
    st.header("Agent Activity")
    activity_placeholder = st.container()

    st.divider()
    st.header("About")
    st.markdown(
        "**Agents:** Orchestrator, Data, Prediction, Research, Critic\n\n"
        "**Patterns:** ReAct, Planning/Task-Decomposition, Reflection/Self-Critique\n\n"
        "**Models:** Llama 3.1 8B (routing) + Llama 3.3 70B / GPT-4o-mini (reasoning)"
    )

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_activity_log" not in st.session_state:
    st.session_state.last_activity_log = []
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

with activity_placeholder:
    if st.session_state.last_activity_log:
        for entry in st.session_state.last_activity_log:
            st.markdown(f"- {entry}")
    else:
        st.caption("No activity yet — ask a question to see the agents work.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask about crop yields, weather, or farming practices in Sri Lanka..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agents working..."):
            try:
                workflow = get_workflow()
                result = workflow.invoke(initial_state(prompt))
                response = result.get("final_response") or result.get("draft_response") or (
                    "Sorry, I couldn't produce a response. Please try rephrasing your question."
                )
                sources = result.get("sources", [])
                activity_log = result.get("activity_log", [])

                st.markdown(response)
                if sources:
                    with st.expander("Sources"):
                        for src in sources:
                            st.markdown(f"- `{src}`")

                st.session_state.last_activity_log = activity_log
                st.session_state.last_sources = sources
            except Exception as exc:  # noqa: BLE001
                response = (
                    f"Something went wrong while processing your request: `{exc}`\n\n"
                    "Check that GROQ_API_KEY (and optionally OPENROUTER_API_KEY) are set "
                    "correctly in `.streamlit/secrets.toml`, and that the knowledge base has "
                    "been built."
                )
                st.error(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()
