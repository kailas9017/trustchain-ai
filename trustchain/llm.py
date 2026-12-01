"""Optional: plain-English summary of a trace using Google Gemini.

TrustChain works fully without this. If GEMINI_API_KEY is set (in .env or the
environment), the UI shows an "Explain in plain English" button. The LLM only
rewrites the trace that the engine already produced; it never changes the decision.
"""

from __future__ import annotations

import json
import os

from pathlib import Path

import httpx

from .schema import DecisionTrace


def _load_dotenv() -> None:
    """Read KEY=value lines from .env without needing an extra package."""
    env = Path(__file__).resolve().parent.parent / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

PROMPT = """You are writing the explanation a loan officer reads next to an automated decision.
Use ONLY the audit trace below. Do not invent facts. In under 120 words: state the decision,
the 2-3 reasons that mattered most, any conflicting or missing evidence and how it was handled,
and how confident the system is. Plain English, no bullet symbols.

AUDIT TRACE (JSON):
{trace}
"""


def available() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))


def explain(trace: DecisionTrace, timeout: float = 30.0) -> str:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    slim = trace.model_dump(mode="json", exclude={"evidence"})
    body = {"contents": [{"parts": [{"text": PROMPT.format(trace=json.dumps(slim)[:12000])}]}]}
    r = httpx.post(URL.format(model=MODEL), params={"key": key}, json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
