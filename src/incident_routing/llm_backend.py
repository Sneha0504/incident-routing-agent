"""Swappable LLM backend.

One config setting (LLM_BACKEND) picks which one is active:
- "groq"    : Groq free tier (default). Needs GROQ_API_KEY in .env.
- "ollama"  : local model through Ollama's OpenAI-compatible endpoint.
- "gemini"  : Google Gemini free tier (OpenAI-compatible endpoint).
- "standin" : offline, deterministic. No API key, no network. Used for tests,
              the smoke run, and to prove the whole pipeline without a key.

The real backends all speak the OpenAI chat-completions + tool-calling shape, so
one small wrapper covers Groq / Ollama / Gemini. If "groq" is selected but no key
is present, we fall back to the stand-in so nothing breaks.
"""

import os

from . import config


class BackendError(Exception):
    pass


class StandinBackend:
    """Deterministic, offline. It does not do LLM tool calling; the agent uses a
    rule-based path for it (majority group among retrieved neighbors)."""

    name = "standin"
    supports_tools = False

    def __init__(self):
        self.model = "deterministic-standin"


class OpenAICompatBackend:
    """Covers Groq, Ollama and Gemini via one OpenAI-style client."""

    supports_tools = True

    def __init__(self, name, model, client):
        self.name = name
        self.model = model
        self.client = client

    def chat(self, messages, tools):
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0,
        )
        return resp.choices[0].message


def _make_groq():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    from groq import Groq
    client = Groq(api_key=key)
    return OpenAICompatBackend("groq", config.GROQ_MODEL, client)


def _make_ollama():
    # Ollama exposes an OpenAI-compatible endpoint locally; no real key needed.
    from openai import OpenAI
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    client = OpenAI(base_url=base, api_key="ollama")
    return OpenAICompatBackend("ollama", config.OLLAMA_MODEL, client)


def _make_gemini():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    from openai import OpenAI
    base = "https://generativelanguage.googleapis.com/v1beta/openai/"
    client = OpenAI(base_url=base, api_key=key)
    return OpenAICompatBackend("gemini", config.GEMINI_MODEL, client)


def get_backend(name=None):
    name = name or config.LLM_BACKEND
    if name == "standin":
        return StandinBackend()
    if name == "groq":
        b = _make_groq()
        if b is None:
            print("[llm] no GROQ_API_KEY found -> using offline stand-in backend")
            return StandinBackend()
        return b
    if name == "ollama":
        return _make_ollama()
    if name == "gemini":
        b = _make_gemini()
        if b is None:
            print("[llm] no GEMINI_API_KEY found -> using offline stand-in backend")
            return StandinBackend()
        return b
    raise BackendError(f"unknown backend: {name}")
