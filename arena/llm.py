"""Everything about calling an LLM: the client, the cache, the call log and the call cap.

Words used here:
- "Token": the unit an LLM reads and writes, roughly 3-4 characters of English.
  You pay per token: input tokens (the prompt) and output tokens (the answer).
- "Call cap": a hard limit on how many paid calls one run may make. When it is hit,
  the season stops with an error instead of quietly spending more.
- "Cache": a file that remembers every answer we already paid for. Asking the same
  question again reads the file instead of calling the API, so a re-run costs $0
  and gives exactly the same answers.

Clients are swappable: OllamaClient runs a free open model on this computer (the default),
AnthropicClient calls Claude Haiku over the paid API, and FakeClient is for tests.
Each client has a `model_id` (part of the cache key) and a price per million tokens.
Fake money only: the LLM only suggests trades in a simulation; nothing here can trade.
"""

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from arena.season import StopSeason

ANTHROPIC_MODEL = "claude-haiku-5-5"
# US dollars per 1 million tokens for claude-haiku-5-5 (prompts up to 100K tokens),
# checked 2026-12-12. Recheck the pricing page before trusting cost numbers.
ANTHROPIC_PRICE_PER_MTOK = {"input": 0.10, "output": 0.50}
FREE = {"input": 0.0, "output": 0.0}

# The JSON shape every LLM trader must answer with. The API enforces this shape
# ("structured outputs"), and the risk manager still checks every value.
DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["buy", "sell", "hold"]},
        "size": {"type": "number"},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["action", "size", "confidence", "reason"],
    "additionalProperties": False,
}

# The schema sent to Ollama. Same fields, plus limits: "maxLength" caps the reason at about
# 25 words, and numbers must be 0-1. If this Ollama version ignores a limit, nothing
# breaks: the prompt asks for the same thing and every answer is still checked in Python.
REASON_MAX_CHARS = 200
OLLAMA_DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["buy", "sell", "hold"]},
        "size": {"type": "number", "minimum": 0, "maximum": 1},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "reason": {"type": "string", "maxLength": REASON_MAX_CHARS},
    },
    "required": ["action", "size", "confidence", "reason"],
    "additionalProperties": False,
}


def cost_usd(input_tokens: int, output_tokens: int, price_per_mtok: dict = ANTHROPIC_PRICE_PER_MTOK) -> float:
    return (input_tokens * price_per_mtok["input"] + output_tokens * price_per_mtok["output"]) / 1e6


# Hard cap on paid (not cached) LLM calls in one run. A full season with both LLM
# agents needs 2 x 365 = 730 calls, so 800 leaves a little room and no more.
MAX_CALLS_PER_RUN = 800


def estimate_cost(calls: int, input_tokens_per_call: int, output_tokens_per_call: int,
                  price_per_mtok: dict = ANTHROPIC_PRICE_PER_MTOK) -> float:
    return calls * cost_usd(input_tokens_per_call, output_tokens_per_call, price_per_mtok)


# Why the model stopped writing. "stop" / "end_turn" = it finished; "length" / "max_tokens" =
# it hit the answer-length limit and was CUT OFF, so its JSON is usually unfinished.
CUT_OFF_REASONS = {"length", "max_tokens"}
# num_predict below: the most tokens (word pieces) the model may write in one answer.
# It was 300 until the cut-off fix. Normal answers use about 70 and never more than 197,
# so 512 leaves plenty of room for a short answer to finish; a looping answer still stops.
OLLAMA_MAX_ANSWER_TOKENS = 512
LEGACY_MAX_ANSWER_TOKENS = 300  # the limit when answers were saved without done_reason


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    done_reason: str = "unknown"  # the model's own stop reason, as the service reported it


def was_cut_off(entry: dict) -> bool:
    """True if this answer was cut off by the length limit.

    New entries carry the model's done_reason. Answers saved before done_reason was recorded
    (the first 2025 season) don't, so for those we use the next best sign: the answer used
    the whole token limit."""
    reason = entry.get("done_reason", "unknown")
    if reason != "unknown":
        return reason in CUT_OFF_REASONS
    return entry.get("output_tokens", 0) >= LEGACY_MAX_ANSWER_TOKENS


def prompt_version(entry: dict) -> str:
    """Which agent prompt an answer was given to. Answers saved before prompt versions
    existed were all given the original prompt, "v1"."""
    return entry.get("prompt_version", "v1")


def count_cut_off(entries) -> dict:
    """How many answers were cut off, and how many of those we only inferred from token counts."""
    entries = list(entries)
    cut = [e for e in entries if was_cut_off(e)]
    inferred = [e for e in cut if e.get("done_reason", "unknown") == "unknown"]
    return {"answers": len(entries), "cut_off": len(cut), "cut_off_inferred_from_tokens": len(inferred)}


class CallCapReached(StopSeason):
    pass


class SpendNotApproved(StopSeason):
    pass


class LLMServiceFailed(StopSeason):
    """The API itself failed (bad key, no internet, rate limit, server error).

    This must stop the season. If it became a "hold", a season full of errors could
    look like a real result where the agent just sat still. Re-running resumes for
    free from the cache, because every answer received so far was saved."""


class NoSpendClient:
    """Used when spending was not approved: any call that isn't in the cache stops the season."""

    def __init__(self, model_id: str):
        self.model_id = model_id  # the paid model we would have used, so cached answers still match
        self.price_per_mtok = ANTHROPIC_PRICE_PER_MTOK  # for the estimate; it never makes a call

    def complete(self, system: str, user: str, images: list | None = None) -> Reply:
        raise SpendNotApproved("This run needs paid LLM calls that are not in the cache. "
                               "Check the cost estimate, then re-run with --confirm-spend.")


class AnthropicClient:
    """Calls the real API. Needs ANTHROPIC_API_KEY set, or `ant auth login` done, on this computer."""

    price_per_mtok = ANTHROPIC_PRICE_PER_MTOK

    def __init__(self, model: str = ANTHROPIC_MODEL):
        import anthropic  # imported here so tests and baselines run without the package

        self.model = model
        self.model_id = f"anthropic:{model}"
        self._client = anthropic.Anthropic()

    def complete(self, system: str, user: str) -> Reply:
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=400,
                system=system,
                messages=[{"role": "user", "content": user}],
                # A short, simple decision: no extended thinking, lowest effort, cheapest.
                thinking={"type": "disabled"},
                output_config={"effort": "low",
                               "format": {"type": "json_schema", "schema": DECISION_SCHEMA}},
            )
        except Exception as err:  # API errors (already retried twice by the SDK), a missing key, anything
            raise LLMServiceFailed(f"LLM service failed: {type(err).__name__}: {err}") from err
        if response.stop_reason == "refusal":
            text = ""  # becomes a logged "hold" through the risk manager
        else:
            text = next((b.text for b in response.content if b.type == "text"), "")
        return Reply(text, response.usage.input_tokens, response.usage.output_tokens,
                     done_reason=str(response.stop_reason))


class OllamaClient:
    """Runs a free open model on this computer through Ollama (https://ollama.com).

    Ollama is a free program that downloads open models and runs them locally. It listens
    on http://localhost:11434. No account, no API key, no cost; it just uses your CPU/GPU.
    Here we can set temperature 0 (always pick the most likely next word) and a fixed seed,
    which makes answers as repeatable as the hardware allows. The cache still guarantees it.
    For repeat runs (evals/multi_run.py) we use temperature 0.7, so the model sometimes picks
    a less likely word and its answers vary, and a different seed per run.
    """

    price_per_mtok = FREE

    def __init__(self, model: str, host: str = "http://localhost:11434", timeout: float = 300,
                 temperature: float = 0, seed: int = 42):
        self.model = model
        self.temperature = temperature
        self.seed = seed
        # The model id is part of the cache key. The default settings keep the plain id,
        # so answers already cached for the main run still match. Any other temperature
        # or seed gets its own id, so answers from different settings are never mixed up.
        if (temperature, seed) == (0, 42):
            self.model_id = f"ollama:{model}"
        else:
            self.model_id = f"ollama:{model}@temperature={temperature},seed={seed}"
        self.host = host.rstrip("/")
        self.timeout = timeout

    def complete(self, system: str, user: str, images: list | None = None) -> Reply:
        """`images`: optional list of PNG files as bytes, for a vision model (the Chart agent)."""
        import base64

        import requests

        user_message = {"role": "user", "content": user}
        if images:
            user_message["images"] = [base64.b64encode(img).decode("ascii") for img in images]
        body = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, user_message],
            "format": OLLAMA_DECISION_SCHEMA,  # Ollama "structured outputs": answer must match it
            "options": {"temperature": self.temperature, "seed": self.seed,
                        "num_predict": OLLAMA_MAX_ANSWER_TOKENS},
        }
        try:
            response = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            text = data["message"]["content"]
        except Exception as err:  # Ollama not running, model not pulled, timeout, anything
            raise LLMServiceFailed(f"Ollama failed ({self.model}): {type(err).__name__}: {err}") from err
        return Reply(text, int(data.get("prompt_eval_count", 0)), int(data.get("eval_count", 0)),
                     done_reason=str(data.get("done_reason", "unknown")))


class CacheOnlyClient:
    """For replaying a run that is already fully cached: any answer not in the cache stops
    the run instead of calling the model."""

    price_per_mtok = FREE

    def __init__(self, model_id: str):
        self.model_id = model_id

    def complete(self, system: str, user: str, images: list | None = None) -> Reply:
        raise LLMServiceFailed(f"Answer not in the cache for {self.model_id}; this replay never calls a model.")


class FakeClient:
    """A stand-in for tests. `answer` is a function (system, user) -> JSON text."""

    model_id = "fake"
    price_per_mtok = ANTHROPIC_PRICE_PER_MTOK  # pretend prices, so cost tracking can be tested

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def complete(self, system: str, user: str, images: list | None = None) -> Reply:
        self.calls += 1
        self.last_images = images
        return Reply(self.answer(system, user), input_tokens=len(user) // 4, output_tokens=30,
                     done_reason="stop")


class LLMGateway:
    """The only door to the LLM: checks the cache, enforces the call cap, logs everything.

    Every agent call goes through `ask`. Cached answers cost nothing, so re-running a
    season costs $0 and gives identical numbers. Every call, cached or not, is written
    to the log with its prompt, answer, token counts, cost and time taken.
    """

    def __init__(self, client, cache_path: Path, log_path: Path,
                 max_calls: int = MAX_CALLS_PER_RUN):
        self.client = client
        self.max_calls = max_calls
        self.cache_path = Path(cache_path)
        self.log_path = Path(log_path)
        self.paid_calls = 0
        self.cache_hits = 0
        self.cost_this_run = 0.0
        self.last_entry = None   # the saved answer behind the last `ask` (with its done_reason)
        self._cache = _read_jsonl(self.cache_path)

    @staticmethod
    def key(agent: str, day, prompt: str, model_id: str = "") -> str:
        """The cache key: a fingerprint of (agent, day, full prompt, model). Any change -> new key.

        The model is part of the key so a local model's answers are never mixed up with
        Claude's (or another local model's) answers to the same prompt."""
        return hashlib.sha256(f"{agent}|{day}|{prompt}|{model_id}".encode("utf-8")).hexdigest()

    def ask(self, agent: str, day, system: str, user: str, meta: dict | None = None,
            images: list | None = None) -> str:
        """Return the answer text. `meta` (e.g. {"prompt_version": "v2"}) is saved with a new
        answer and in the log, so later reports can tell answers apart. It is not in the key:
        the prompt itself already is.

        `images` (PNG bytes, for the Chart agent) are part of the question, so their
        fingerprints go into the cache key: a different chart is a different question.
        Without images the key is exactly what it always was, so old answers still match."""
        meta = meta or {}
        prompt = system + "\n\n" + user
        image_ids = [hashlib.sha256(img).hexdigest() for img in images or []]
        if image_ids:
            prompt += "\n\n[images] " + ",".join(image_ids)
            meta = {**meta, "image_sha256": image_ids}
        key = self.key(agent, day, prompt, self.client.model_id)
        cached = key in self._cache
        started = time.perf_counter()
        if cached:
            entry = self._cache[key]
            self.cache_hits += 1
        else:
            if self.paid_calls >= self.max_calls:
                raise CallCapReached(f"Call cap of {self.max_calls} paid LLM calls reached; season stopped.")
            reply = (self.client.complete(system, user, images=images) if images
                     else self.client.complete(system, user))
            self.paid_calls += 1
            entry = {"key": key, "agent": agent, "day": str(day), "model": self.client.model_id,
                     "response": reply.text,
                     "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                     "seconds": round(time.perf_counter() - started, 3),
                     "answered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "done_reason": reply.done_reason,
                     "cost_usd": cost_usd(reply.input_tokens, reply.output_tokens,
                                          self.client.price_per_mtok),
                     **meta}
            self._cache[key] = entry
            _append_jsonl(self.cache_path, entry)
            self.cost_this_run += entry["cost_usd"]
        _append_jsonl(self.log_path, {
            "agent": agent, "day": str(day), "model": self.client.model_id, "cached": cached,
            **meta,
            "seconds": round(time.perf_counter() - started, 3),
            "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "answered_at": entry.get("answered_at", "unknown"),   # when the model wrote it
            "done_reason": entry.get("done_reason", "unknown"),
            "cut_off": was_cut_off(entry),
            "input_tokens": entry["input_tokens"], "output_tokens": entry["output_tokens"],
            "cost_usd": 0.0 if cached else entry["cost_usd"],
            "original_cost_usd": entry["cost_usd"],
            "system": system, "user": user, "response": entry["response"],
        })
        self.last_entry = entry
        return entry["response"]


def _read_jsonl(path: Path) -> dict:
    entries = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                entries[entry["key"]] = entry
    return entries


def _append_jsonl(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
