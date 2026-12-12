"""Everything about calling an LLM: the client, the cache, the call log and the call cap.

Words used here:
- "Token": the unit an LLM reads and writes, roughly 3-4 characters of English.
  You pay per token: input tokens (the prompt) and output tokens (the answer).

The real client talks to Anthropic's API. Tests use FakeClient, which costs nothing.
Fake money only: the LLM only suggests trades in a simulation; nothing here can trade.
"""

from dataclasses import dataclass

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


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int


class AnthropicClient:
    """Calls the real API. Needs ANTHROPIC_API_KEY set, or `ant auth login` done, on this computer."""

    def __init__(self, model: str = MODEL):
        import anthropic  # imported here so tests and baselines run without the package

        self.model = model
        self._client = anthropic.Anthropic()

    def complete(self, system: str, user: str) -> Reply:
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
    """The only door to the LLM. Every agent call goes through `ask`."""

    def __init__(self, client):
        self.client = client

    def ask(self, agent: str, day, system: str, user: str) -> str:
        return self.client.complete(system, user).text


