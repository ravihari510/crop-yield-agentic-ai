# 🌾 Sri Lanka Crop Yield Prediction — Agentic AI System

An agentic AI application for predicting crop yields in Sri Lanka using
fragmented agricultural data, real-time weather information, and a
retrieval-augmented knowledge base — built for **IT41043: Intelligent
Systems (Agentic AI)**, Horizon Campus, Faculty of IT.

**Live Demo:** [crop-yield-agentic-ai.streamlit.app](https://crop-yield-agentic-ai-nzcu2eanbrkwhwcrbtywiy.streamlit.app/)

---

## 1. What it does

A user asks a question in the chat UI, e.g.:

> "What is the predicted rice yield for Anuradhapura district next season given current weather patterns?"

The system routes the query through a graph of five collaborating agents,
fetches live weather data, retrieves grounding context from a Sri Lanka
agriculture knowledge base, generates a draft answer, has that answer
critiqued for factual grounding, and returns a final response with source
citations.

See [`docs/SAMPLE_QUERIES.md`](docs/SAMPLE_QUERIES.md) for a full list of
example questions across all three intents, including edge cases and
queries the system correctly declines rather than hallucinating.

## 2. Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit UI]
    UI --> O[Orchestrator Agent<br/>Llama 3.1 8B - routing]
    O -->|intent=data| D[Data Agent<br/>ReAct + Open-Meteo]
    O -->|intent=prediction, needs_data| D
    O -->|intent=prediction| P[Prediction Agent<br/>RAG + Llama 3.3 70B]
    O -->|intent=research| R[Research Agent<br/>RAG + Llama 3.3 70B]
    D -->|intent=prediction| P
    D -->|intent=data| C[Critic Agent<br/>Reflection]
    P --> C
    R --> C
    C -->|approved| F[Final Response]
    C -->|rejected, retry_count < 1| P
    C -->|rejected, retry_count < 1| R
    C -->|rejected, retry_count < 1| D
    F --> UI
    UI --> U

    KB[(ChromaDB<br/>Sri Lanka Agriculture Corpus)] -.retrieval.-> P
    KB -.retrieval.-> R
    WA[(Open-Meteo API)] -.weather.-> D
```

## 3. Agentic Design Patterns Used

| Pattern | Agent | Code Location |
|---------|-------|----------------|
| ReAct (Reason + Act) | Data Agent | [`agents/data_agent.py`](agents/data_agent.py) |
| Planning / Task-Decomposition | Orchestrator Agent | [`agents/orchestrator.py`](agents/orchestrator.py) |
| Reflection / Self-Critique | Critic Agent | [`agents/critic.py`](agents/critic.py) |
| RAG-enhanced reasoning | Prediction & Research Agents | [`agents/prediction_agent.py`](agents/prediction_agent.py), [`agents/research_agent.py`](agents/research_agent.py) |

## 4. Agent Communication

Agents exchange structured `AgentMessage` objects (see
[`agents/state.py`](agents/state.py)) written to a shared `AgentState`
`TypedDict` that flows through the LangGraph `StateGraph`
([`graph/workflow.py`](graph/workflow.py)).

```mermaid
sequenceDiagram
    participant User
    participant Orchestrator
    participant DataAgent
    participant PredictionAgent
    participant Critic

    User->>Orchestrator: "predict rice yield in Anuradhapura"
    Orchestrator->>DataAgent: task: fetch weather (Anuradhapura)
    DataAgent->>DataAgent: Thought -> Action -> Observation (ReAct)
    DataAgent-->>Orchestrator: result: weather_data
    DataAgent->>PredictionAgent: task: predict
    PredictionAgent->>PredictionAgent: RAG retrieve (ChromaDB)
    PredictionAgent->>PredictionAgent: LLM generate draft
    PredictionAgent->>Critic: result: draft_response
    Critic->>Critic: evaluate grounding/completeness
    alt approved
        Critic-->>User: final_response
    else rejected (retry_count < 1)
        Critic->>PredictionAgent: feedback: revise
        PredictionAgent->>Critic: result: revised draft
        Critic-->>User: final_response (or with disclaimer)
    end
```

## 5. Model Selection

| Sub-task | Model | Provider | Why |
|----------|-------|----------|-----|
| Intent routing / classification | Llama 3.1 8B Instant | Groq | Near-free, ~100ms latency, sufficient for a simple classification task |
| Prediction synthesis, research answers, critic evaluation | Llama 3.3 70B Versatile | Groq | Strong reasoning, needed for multi-source synthesis and evaluating another LLM's output |
| Fallback reasoning | GPT-4o-mini | OpenRouter | Automatic fallback via LangChain `with_fallbacks()` if Groq errors/rate-limits |

Model selection is centralised in [`config/models.py`](config/models.py).

## 6. RAG Pipeline

- **Corpus:** 23 official Sri Lanka Department of Census & Statistics /
  Department of Agriculture documents in `data/documents/` — Paddy
  Statistics reports (Yala/Maha seasons, 2016–2025), the AgStat statistical
  handbook, and FAO/research papers. 873 pages → **2,029 chunks** after
  splitting.
- **Chunking:** `RecursiveCharacterTextSplitter`, 1000 chars, 200 overlap.
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, local, free).
- **Vector Store:** ChromaDB, persisted to `./chroma_db/` (~25MB — small
  enough to commit directly per the blueprint's Option A).
- **Retrieval:** top-5 similarity search (`rag/retriever.py`).

### Retrieval evaluation (5 sample queries)

Run `python -m rag.evaluate_retrieval` to reproduce. Results against the
live corpus:

| Query | Top Retrieved Source | Relevant? | Comment |
|-------|----------------------|-----------|---------|
| Rice yield Anuradhapura 2023 | `PADDY_STATISTICS_2018-19MAHA.pdf` (Anuradhapura district extent/yield figures) | ✅ Yes | Correct district and crop, though the closest year-matched report ranked slightly lower than a different year's statistics |
| Effect of drought on tea production | `AgstatBK.pdf` (plantation sector tea statistics) | ⚠️ Partial | Retrieves tea production statistics but the corpus has no dedicated drought-impact analysis |
| Coconut yield forecast Kurunegala | `AgstatBK.pdf` (crop extent/yield tables) | ⚠️ Partial | Relevant crop statistics table, but not Kurunegala-specific in the top chunk |
| Best fertiliser for paddy | `2025yala.pdf` (Paddy Statistics 2025 Yala) | ❌ No | Corpus is statistical yearbooks only — no agronomic/cultivation practice guides, so no good match exists |
| Global rice price trends | `AgstatBK.pdf` (domestic commodity price table) | ❌ No | Corpus has domestic commodity prices, not global rice price trends |

**Overall:** 1/5 fully relevant, 2/5 partially relevant, 2/5 not relevant.
This corpus is strong for **yield/statistics-grounded prediction and data
queries** (which is what it was built for) but weak for **general
agronomic best-practice questions**, since it contains no DOA cultivation
guides or climate/drought analysis documents. The system is honest about
this gap rather than hallucinating — see the "Research Agent" example in
Known Limitations below. To improve research-query coverage, add a few
DOA crop guides or FAO agronomic briefs to `data/documents/` and
re-run `python -m rag.ingest`.

## 7. Project Structure

```
crop-yield-agentic-ai/
├── app.py                       # Streamlit entry point
├── config/                      # Model factory + settings (district coords, etc.)
├── agents/                      # 5 agent node functions + shared state/prompts
├── graph/                       # LangGraph StateGraph assembly
├── tools/                       # Open-Meteo weather API wrapper
├── rag/                         # Ingestion, retrieval, evaluation
├── data/documents/              # RAG corpus (23 official DCS/DOA agriculture PDFs)
├── tests/                       # pytest smoke tests (no API key required)
└── requirements.txt
```

## 8. Setup

```bash
git clone <your-repo-url>
cd crop-yield-agentic-ai
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Add your API keys
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
#   edit .streamlit/secrets.toml with your GROQ_API_KEY (and optionally OPENROUTER_API_KEY)

# Build the RAG index (run once, or whenever data/documents/ changes)
python -m rag.ingest

# Run the app
streamlit run app.py
```

Run the test suite (works without API keys — LLM-dependent tests auto-skip):

```bash
pip install pytest
pytest tests/ -v
```

## 9. Deployment (Streamlit Community Cloud)

1. Push to GitHub (`main` branch).
2. On [share.streamlit.io](https://share.streamlit.io), create a new app pointing at this repo, branch `main`, main file `app.py`.
3. Under **Advanced settings → Secrets**, paste the contents of your `secrets.toml`.
4. Deploy. On first load, if the knowledge base hasn't been committed, use the
   sidebar **"Build knowledge base now"** button to run ingestion in-app.

## 10. Known Limitations

- Predictions are AI-generated estimates, not verified official forecasts.
- Weather data depends on Open-Meteo API availability.
- The RAG corpus (official yield/production statistics) grounds prediction
  and data queries well, but has no agronomic best-practice or drought/pest
  analysis documents — general "how to" research questions may correctly
  come back as "not enough grounding" rather than a hallucinated answer.
- The Critic's reflection loop is capped at one retry to bound latency and cost.
- District/crop extraction from free-text queries is best-effort (LLM +
  keyword fallback); ambiguous queries may default to Colombo.
