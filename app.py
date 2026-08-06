"""Streamlit entry point for the Sri Lanka Crop Yield Prediction agentic AI system."""
from __future__ import annotations

import re

import streamlit as st

from config.settings import DOCUMENTS_DIR
from graph.workflow import create_workflow
from agents.state import initial_state

st.set_page_config(page_title="CropYield AI", page_icon="🌾", layout="wide")

AGENT_COLORS = {
    "Orchestrator": "blue",
    "DataAgent": "orange",
    "PredictionAgent": "green",
    "ResearchAgent": "violet",
    "Critic": "red",
}

EXAMPLES = [
    ("🌾  Predict a yield", "What is the predicted rice yield for Anuradhapura district next season given current weather patterns?"),
    ("☁️  Check the weather", "What is the current weather and rainfall forecast in Galle?"),
    ("📚  Ask a question", "What is the best fertiliser strategy for paddy cultivation?"),
]


@st.cache_resource(show_spinner=False)
def get_workflow():
    return create_workflow()


@st.cache_resource(show_spinner=False)
def get_kb_chunk_count() -> int:
    try:
        from rag.retriever import get_vectorstore

        return get_vectorstore()._collection.count()  # noqa: SLF001
    except Exception:
        return 0


def _format_activity_line(line: str) -> str:
    match = re.match(r"^\*\*(.+?)\*\*: (.*)$", line)
    if not match:
        return line
    agent, message = match.groups()
    color = AGENT_COLORS.get(agent, "gray")
    return f":{color}[**{agent}**]  {message}"


def _render_weather_metrics(weather_data: dict) -> None:
    current = weather_data.get("current", {})
    if not current.get("success"):
        return
    historical = weather_data.get("historical", {})
    st.caption(f"📍 Live weather — {weather_data.get('district', '')}")
    cols = st.columns(4)
    cols[0].metric("Temperature", f"{current.get('temperature_c')} °C")
    cols[1].metric("Humidity", f"{current.get('humidity_pct')}%")
    cols[2].metric("7-day rainfall", f"{current.get('next_7d_precipitation_sum_mm', 0):.1f} mm")
    if historical.get("success"):
        cols[3].metric("90-day avg rainfall", f"{historical.get('avg_daily_precipitation_mm', 0):.1f} mm/day")
    else:
        cols[3].metric("90-day avg rainfall", "—")


def _render_sources(sources: list[str]) -> None:
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        cols = st.columns(min(len(sources), 3) or 1)
        for i, src in enumerate(sources):
            name = src.replace("data/documents/", "").replace("data\\documents\\", "")
            cols[i % len(cols)].markdown(f":blue[`{name}`]")


st.title("🌾 Sri Lanka Crop Yield Prediction System")
st.caption("Powered by Agentic AI with multi-source data fusion — weather, RAG knowledge base, and LLM reasoning.")

badge_cols = st.columns(4)
badge_cols[0].markdown(":blue[**5** collaborating agents]")
badge_cols[1].markdown(":green[**2** model providers]")
badge_cols[2].markdown(":violet[**23** source documents]")
badge_cols[3].markdown(":orange[**25** districts covered]")

st.warning(
    "Predictions are AI-generated estimates based on available data and general "
    "agricultural knowledge. They are **not** verified official forecasts.",
    icon="⚠️",
)

kb_chunks = get_kb_chunk_count()
kb_ready = kb_chunks > 0

with st.sidebar:
    st.header("System Status")
    if kb_ready:
        st.markdown(f":green[🟢 **Knowledge base ready**]  \n{kb_chunks:,} chunks indexed")
    else:
        st.markdown(":red[🔴 **Knowledge base not built**]")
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
        ":blue[**Orchestrator**] routes · :orange[**DataAgent**] fetches weather (ReAct) · "
        ":green[**PredictionAgent**] forecasts (RAG) · :violet[**ResearchAgent**] answers (RAG) · "
        ":red[**Critic**] reviews (Reflection)\n\n"
        "**Models:** Llama 3.1 8B (routing, Groq) + Llama 3.3 70B (reasoning, Groq) "
        "with GPT-4o-mini (OpenRouter) as automatic fallback"
    )

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_activity_log" not in st.session_state:
    st.session_state.last_activity_log = []

with activity_placeholder:
    if st.session_state.last_activity_log:
        for entry in st.session_state.last_activity_log:
            st.markdown(_format_activity_line(entry))
    else:
        st.caption("No activity yet — ask a question to see the agents work.")

queued_prompt = None
if not st.session_state.messages:
    st.markdown("##### Try asking:")
    example_cols = st.columns(3)
    for col, (label, query) in zip(example_cols, EXAMPLES):
        if col.button(label, use_container_width=True):
            queued_prompt = query

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

typed_prompt = st.chat_input("Ask about crop yields, weather, or farming practices in Sri Lanka...")
prompt = typed_prompt or queued_prompt

if prompt:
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
                weather_data = result.get("weather_data", {})
                activity_log = result.get("activity_log", [])

                _render_weather_metrics(weather_data)
                st.markdown(response)
                _render_sources(sources)

                st.session_state.last_activity_log = activity_log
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
