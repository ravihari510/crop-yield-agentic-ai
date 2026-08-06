# Sample Queries

A reference list of questions to try against the app — useful for demos, the
viva, and for understanding what the system is (and isn't) good at. Grouped
by the three intents the Orchestrator routes to (`agents/orchestrator.py`).

## 🌾 Prediction — routes to Data Agent → Prediction Agent → Critic

These trigger a full ReAct weather fetch, a RAG retrieval against the 23
Paddy Statistics / AgStat documents, and a Critic review.

- What is the predicted rice yield for Anuradhapura district next season given current weather patterns?
- Forecast the paddy harvest for Polonnaruwa this Maha season.
- What yield can I expect for rice in Kurunegala given the current rainfall?
- Predict the coconut yield for Puttalam district next season.
- Given current weather, what's the expected rice harvest in Ampara?

## ☁️ Data — routes straight to the Data Agent, no RAG

Pure weather/statistics lookups. No document citations expected — the
answer comes entirely from the live Open-Meteo API.

- What is the current weather and rainfall forecast in Galle?
- What's the temperature and humidity right now in Jaffna?
- Give me the 90-day rainfall trend for Kandy.
- How much rain has Trincomalee had over the last three months?
- What's the weather forecast for Matara this week?

## 📚 Research — routes to Research Agent, pure RAG Q&A

General agricultural knowledge questions, grounded in whatever the indexed
corpus actually contains.

**Works well** (the corpus is yield/production statistics, so questions
about historical figures and trends are well-grounded):

- What was the total paddy production in Sri Lanka in 2023?
- Which district has the highest average rice yield?
- How has coconut production changed over the past few years?
- What is the harvested extent for tea in the AgStat handbook?
- Compare Maha and Yala season paddy statistics.

**Correctly declines rather than guessing** (no cultivation/practice guides
in the corpus — see README § RAG Pipeline for why):

- What is the best fertiliser strategy for paddy cultivation?
- How do I control pests in a rice field?
- What's the ideal planting spacing for coconut?

This "I don't have grounded information for that" behavior is a feature,
not a bug — it demonstrates the Critic Agent rejecting hallucination risk
rather than inventing an answer. Worth pointing out deliberately in a demo
or viva rather than avoiding it.

## Edge cases worth trying

- **No district mentioned:** *"What's the rice yield forecast?"* — the Data
  Agent defaults to Colombo (`agents/data_agent.py`) rather than failing.
- **Unsupported/misspelled district:** *"Weather in Nuwaraeliya"* — district
  matching is case/spacing-insensitive (`tools/weather.py:15`).
- **Off-topic:** *"Tell me a joke"* — falls through to the Research Agent
  and should gracefully say it's out of scope for this system.
- **Ambiguous crop:** *"Predict yield in Badulla"* — no crop specified;
  see how the system handles it.

## All 25 supported districts

Ampara, Anuradhapura, Badulla, Batticaloa, Colombo, Galle, Gampaha,
Hambantota, Jaffna, Kalutara, Kandy, Kegalle, Kilinochchi, Kurunegala,
Mannar, Matale, Matara, Monaragala, Mullaitivu, Nuwara Eliya, Polonnaruwa,
Puttalam, Ratnapura, Trincomalee, Vavuniya

(see `config/settings.py` — `DISTRICT_COORDINATES`)
