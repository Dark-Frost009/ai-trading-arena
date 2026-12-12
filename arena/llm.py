"""Everything about calling an LLM: the client, the cache, the call log and the call cap.

Words used here:
- "Token": the unit an LLM reads and writes, roughly 3-4 characters of English.
  You pay per token: input tokens (the prompt) and output tokens (the answer).
- "Call cap": a hard limit on how many paid calls one run may make. When it is hit,
  the season stops with an error instead of quietly spending more.
- "Cache": a file that remembers every answer we already paid for. Asking the same
  question again reads the file instead of calling the API, so a re-run costs $0
  and gives exactly the same answers.

The real client talks to Anthropic's API. Tests use FakeClient, which costs nothing.
Fake money only: the LLM only suggests trades in a simulation; nothing here can trade.
"""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from arena.season import StopSeason

MODEL = "claude-haiku-5-5"
# US dollars per 1 million tokens for claude-haiku-5-5 (prompts up to 100K tokens),
# checked 2026-12-12. Recheck the pricing page before trusting cost numbers.
PRICE_PER_MTOK = {"input": 0.10, "output": 0.50}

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


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * PRICE_PER_MTOK["input"] + output_tokens * PRICE_PER_MTOK["output"]) / 1e6


# Hard cap on paid (not cached) LLM calls in one run. A full season with both LLM
# agents needs 2 x 365 = 730 calls, so 800 leaves a little room and no more.
MAX_CALLS_PER_RUN = 800


def estimate_cost(calls: int, input_tokens_per_call: int, output_tokens_per_call: int) -> float:
    return calls * cost_usd(input_tokens_per_call, output_tokens_per_call)


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int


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

    def complete(self, system: str, user: str) -> Reply:
        raise SpendNotApproved("This run needs paid LLM calls that are not in the cache. "
                               "Check the cost estimate, then re-run with --confirm-spend.")


class AnthropicClient:
    """Calls the real API. Needs ANTHROPIC_API_KEY set, or `ant auth login` done, on this computer."""

    def __init__(self, model: str = MODEL):
        import anthropic  # imported here so tests and baselines run without the package

        self.model = model
        self._client = anthropic.Anthropic()

    def complete(self, system: str, user: str) -> Reply:
        import anthropic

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
        except anthropic.APIError as err:  # the SDK has already retried twice by now
            raise LLMServiceFailed(f"LLM service failed: {type(err).__name__}: {err}") from err
        if response.stop_reason == "refusal":
            text = ""  # becomes a logged "hold" through the risk manager
        else:
            text = next((b.text for b in response.content if b.type == "text"), "")
        return Reply(text, response.usage.input_tokens, response.usage.output_tokens)


class FakeClient:
    """A stand-in for tests. `answer` is a function (system, user) -> JSON text."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def complete(self, system: str, user: str) -> Reply:
        self.calls += 1
        return Reply(self.answer(system, user), input_tokens=len(user) // 4, output_tokens=30)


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
        self._cache = _read_jsonl(self.cache_path)

    @staticmethod
    def key(agent: str, day, prompt: str) -> str:
        """The cache key: a fingerprint of (agent, day, full prompt). Any change -> new key."""
        return hashlib.sha256(f"{agent}|{day}|{prompt}".encode("utf-8")).hexdigest()

    def ask(self, agent: str, day, system: str, user: str) -> str:
        prompt = system + "\n\n" + user
        key = self.key(agent, day, prompt)
        cached = key in self._cache
        started = time.perf_counter()
        if cached:
            entry = self._cache[key]
            self.cache_hits += 1
        else:
            if self.paid_calls >= self.max_calls:
                raise CallCapReached(f"Call cap of {self.max_calls} paid LLM calls reached; season stopped.")
            reply = self.client.complete(system, user)
            self.paid_calls += 1
            entry = {"key": key, "agent": agent, "day": str(day), "response": reply.text,
                     "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                     "cost_usd": cost_usd(reply.input_tokens, reply.output_tokens)}
            self._cache[key] = entry
            _append_jsonl(self.cache_path, entry)
            self.cost_this_run += entry["cost_usd"]
        _append_jsonl(self.log_path, {
            "agent": agent, "day": str(day), "cached": cached,
            "seconds": round(time.perf_counter() - started, 3),
            "input_tokens": entry["input_tokens"], "output_tokens": entry["output_tokens"],
            "cost_usd": 0.0 if cached else entry["cost_usd"],
            "original_cost_usd": entry["cost_usd"],
            "system": system, "user": user, "response": entry["response"],
        })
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
