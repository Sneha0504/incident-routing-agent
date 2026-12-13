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
import re
import time

from . import config


class BackendError(Exception):
    pass


class TokenPacer:
    """Keeps token use under a rolling-60s budget so we respect the free-tier
    tokens-per-minute limit. Records the tokens each call actually used."""

    def __init__(self, headroom=config.TPM_HEADROOM, window=60):
        self.headroom = headroom
        self.window = window
        self.events = []  # list of (timestamp, tokens)

    def _recent_tokens(self, now):
        self.events = [(t, n) for (t, n) in self.events if now - t < self.window]
        return sum(n for _, n in self.events)

    def wait_before(self, est_tokens):
        now = time.time()
        while self._recent_tokens(now) + est_tokens > self.headroom and self.events:
            oldest = self.events[0][0]
            sleep_for = self.window - (now - oldest) + 0.5
            if sleep_for > 0:
                print(f"[pace] sleeping {sleep_for:.1f}s to stay under the TPM limit")
                time.sleep(sleep_for)
            now = time.time()

    def record(self, tokens):
        self.events.append((time.time(), tokens))


def _estimate_tokens(messages):
    # rough: ~4 chars per token, plus a little room for the completion
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    return chars // 4 + 600


def _retry_after_seconds(err):
    """If this is a 429, return how long to wait (seconds), else None."""
    resp = getattr(err, "response", None)
    if resp is None or getattr(resp, "status_code", None) != 429:
        return None
    headers = getattr(resp, "headers", {}) or {}
    ra = headers.get("retry-after")
    if ra:
        try:
            return float(ra) + 0.5
        except ValueError:
            pass
    reset = headers.get("x-ratelimit-reset-tokens") or \
        headers.get("x-ratelimit-reset-requests")
    if reset:
        return _parse_duration(reset)
    return 10.0


def _parse_duration(text):
    # handles "7.66s", "2m59.5s", "1m"
    minutes = re.search(r"(\d+(?:\.\d+)?)m", text)
    seconds = re.search(r"(\d+(?:\.\d+)?)s", text)
    total = 0.0
    if minutes:
        total += float(minutes.group(1)) * 60
    if seconds:
        total += float(seconds.group(1))
    return total + 0.5 if total else 10.0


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

    def __init__(self, name, model, client, paced=False):
        self.name = name
        self.model = model
        self.client = client
        self.pacer = TokenPacer() if paced else None

    def chat(self, messages, tools):
        if self.pacer:
            self.pacer.wait_before(_estimate_tokens(messages))

        # On a 429, honor the server's Retry-After header instead of a fixed wait.
        resp = None
        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=0,
                )
                break
            except Exception as err:
                wait = _retry_after_seconds(err)
                if wait is not None and attempt < 3:
                    print(f"[pace] 429 rate limit, waiting {wait:.1f}s (retry-after)")
                    time.sleep(wait)
                    continue
                raise

        if self.pacer:
            usage = getattr(resp, "usage", None)
            tokens = getattr(usage, "total_tokens", None) or _estimate_tokens(messages)
            self.pacer.record(tokens)
        return resp.choices[0].message


def _make_groq(paced):
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    from groq import Groq
    client = Groq(api_key=key)
    return OpenAICompatBackend("groq", config.GROQ_MODEL, client, paced=paced)


def _make_ollama(paced):
    # Ollama exposes an OpenAI-compatible endpoint locally; no real key needed.
    from openai import OpenAI
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    client = OpenAI(base_url=base, api_key="ollama")
    return OpenAICompatBackend("ollama", config.OLLAMA_MODEL, client, paced=paced)


def _make_gemini(paced):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    from openai import OpenAI
    base = "https://generativelanguage.googleapis.com/v1beta/openai/"
    client = OpenAI(base_url=base, api_key=key)
    return OpenAICompatBackend("gemini", config.GEMINI_MODEL, client, paced=paced)


def get_backend(name=None, paced=False):
    name = name or config.LLM_BACKEND
    if name == "standin":
        return StandinBackend()
    if name == "groq":
        b = _make_groq(paced)
        if b is None:
            print("[llm] no GROQ_API_KEY found -> using offline stand-in backend")
            return StandinBackend()
        return b
    if name == "ollama":
        return _make_ollama(paced)
    if name == "gemini":
        b = _make_gemini(paced)
        if b is None:
            print("[llm] no GEMINI_API_KEY found -> using offline stand-in backend")
            return StandinBackend()
        return b
    raise BackendError(f"unknown backend: {name}")
