"""The risk manager: a referee that checks every trade before it happens.

An agent (later, an AI model) suggests a trade. The risk manager looks at it and
either lets it through, makes it smaller, or replaces it. The agent cannot argue
or talk its way past it, because these rules are plain Python, not words in a prompt.

The three rules:
1. Bad answer -> hold. If the agent's answer is broken (unknown action, size "lots",
   size 7), we do nothing that day instead of crashing the whole season.
2. Position limit. After a buy, the BTC we hold may be worth at most
   `max_position` of the whole portfolio (75% by default). A bigger buy is shrunk.
3. Loss limit ("circuit breaker"). If the portfolio falls `max_drawdown` (20% by
   default) below its best value so far, we sell everything and block buying for
   `cooldown_days` days (7 by default).

Every change the risk manager makes is written to `log`, so we can later show
exactly which trades were blocked and why.

The risk manager only sees the same small wallet the agent sees (cash, units,
price at today's close). It never sees the future.
Note: limits are checked with today's close, but the trade fills at tomorrow's
open, so the real position can end up slightly above or below the limit.
"""

from dataclasses import dataclass

from arena.season import normalize_decision

HOLD = {"action": "hold", "size": 0.0}
FORCED_SELL_NOTE = "loss limit:"  # how a forced sell is marked in the log (see review below)


def is_forced_by_rules(risk_note: str) -> bool:
    """True if this decision was forced by the loss limit, not chosen by the agent.
    Approval mode uses this: a person can't veto a rule."""
    return (risk_note or "").startswith(FORCED_SELL_NOTE)


@dataclass
class RiskNote:
    """One entry in the risk log: what the agent asked for and what it got."""
    date: object
    asked: object      # the agent's original answer, exactly as given
    approved: dict     # what the risk manager let through
    reason: str


class RiskManager:
    def __init__(self, max_position: float = 0.75, max_drawdown: float = 0.20,
                 cooldown_days: int = 7):
        if not 0 < max_position <= 1:
            raise ValueError("max_position must be between 0 and 1, for example 0.75")
        if not 0 < max_drawdown < 1:
            raise ValueError("max_drawdown must be between 0 and 1, for example 0.20")
        if cooldown_days < 0:
            raise ValueError("cooldown_days cannot be negative")
        self.max_position = max_position
        self.max_drawdown = max_drawdown
        self.cooldown_days = cooldown_days
        self.peak_value = None       # best portfolio value seen so far
        self.cooldown_left = 0       # days left where buying is blocked
        self.log: list[RiskNote] = []

    def review(self, decision, wallet: dict, date=None) -> dict:
        """Check one decision. Call this exactly once per day. Returns the approved decision."""
        value = wallet["cash"] + wallet["units"] * wallet["price"]
        if self.peak_value is None or value > self.peak_value:
            self.peak_value = value
        if self.cooldown_left > 0:
            self.cooldown_left -= 1

        # Rule 3 first: the loss limit beats anything the agent wants.
        drop = 1 - value / self.peak_value
        if drop >= self.max_drawdown - 1e-9 and wallet["units"] > 0:  # tiny tolerance: exactly 20% counts
            self.cooldown_left = self.cooldown_days
            self.peak_value = value  # start measuring again from here, after selling
            return self._note(date, decision, {"action": "sell", "size": 1.0},
                              f"{FORCED_SELL_NOTE} down {drop:.1%} from peak, selling everything")

        # Rule 1: a broken answer becomes "hold".
        try:
            clean = normalize_decision(decision)
        except ValueError as err:
            return self._note(date, decision, dict(HOLD), f"bad answer, holding: {err}")

        if clean["action"] != "buy" or clean["size"] == 0:
            return clean

        if self.cooldown_left > 0:
            return self._note(date, decision, dict(HOLD),
                              f"loss limit cooldown: buying blocked for {self.cooldown_left} more days")

        # Rule 2: shrink a buy so BTC stays at or under max_position of the portfolio.
        btc_value = wallet["units"] * wallet["price"]
        room = self.max_position * value - btc_value   # dollars we may still put into BTC
        if room <= 0 or wallet["cash"] <= 0:
            return self._note(date, decision, dict(HOLD),
                              f"position limit: already at {btc_value / value:.0%} BTC")
        max_size = min(1.0, room / wallet["cash"])
        if clean["size"] > max_size:
            smaller = {"action": "buy", "size": max_size}
            return self._note(date, decision, smaller,
                              f"position limit: buy shrunk from {clean['size']:.2f} to {max_size:.2f}")
        return clean

    def _note(self, date, asked, approved, reason) -> dict:
        self.log.append(RiskNote(date, asked, approved, reason))
        return approved


class NoLimits:
    """A referee with no limits, used only for the buy-and-hold baseline.

    Every season must name its referee (run_season has no default), so a run
    without limits is always a visible, deliberate choice, never an accident.
    It still refuses unreadable answers, like the real risk manager.
    """

    def __init__(self):
        self.log: list[RiskNote] = []

    def review(self, decision, wallet: dict, date=None) -> dict:
        try:
            return normalize_decision(decision)
        except ValueError as err:
            self.log.append(RiskNote(date, decision, dict(HOLD), f"bad answer, holding: {err}"))
            return dict(HOLD)
