"""Model factory: centralises LLM client construction for Groq + OpenRouter."""
import os

from dotenv import load_dotenv

load_dotenv()


def get_secret(key: str) -> str:
    """Read a secret from Streamlit secrets when running under Streamlit,
    otherwise fall back to environment variables (.env / shell)."""
    try:
        import streamlit as st

        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    value = os.environ.get(key)
    if not value:
        raise RuntimeError(
            f"Missing required secret '{key}'. Set it in .streamlit/secrets.toml "
            f"or as an environment variable (see .env.example)."
        )
    return value


def get_fast_model():
    """Llama 3.1 8B on Groq — used by the Orchestrator (routing) and Data Agent (ReAct)."""
    from langchain_groq import ChatGroq

    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        api_key=get_secret("GROQ_API_KEY"),
    )


def get_reasoning_model():
    """Llama 3.3 70B on Groq — used by Prediction, Research and Critic agents."""
    from langchain_groq import ChatGroq

    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.3,
        api_key=get_secret("GROQ_API_KEY"),
    )


def get_openrouter_model():
    """GPT-4o-mini via OpenRouter — fallback reasoning model."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model="openai/gpt-4o-mini",
        base_url="https://openrouter.ai/api/v1",
        api_key=get_secret("OPENROUTER_API_KEY"),
        temperature=0.3,
    )


def get_reasoning_model_with_fallback():
    """Return the Groq reasoning model, wrapped so callers can fall back to
    OpenRouter automatically if Groq errors out (rate limit, outage, etc.)."""
    primary = get_reasoning_model()
    try:
        fallback = get_openrouter_model()
        return primary.with_fallbacks([fallback])
    except RuntimeError:
        # OPENROUTER_API_KEY not configured — run without a fallback.
        return primary
