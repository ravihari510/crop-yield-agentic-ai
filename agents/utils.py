"""Shared helpers used across agent node functions."""
from __future__ import annotations

import json
import re


def extract_json(text: str) -> dict:
    """Best-effort extraction of a JSON object from an LLM response, tolerating
    markdown code fences or stray leading/trailing commentary."""
    text = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            text = brace_match.group(0)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def log(state_activity_log: list[str], agent: str, message: str) -> None:
    state_activity_log.append(f"**{agent}**: {message}")
