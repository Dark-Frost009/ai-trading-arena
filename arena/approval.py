"""Approval mode: a human says yes or no to every paper trade before it happens.

Words used here:
- Paper trade: a pretend trade with the fake $10,000. Nothing real is ever bought.
- Human in the loop: the agent suggests, a person decides. Here the person can only
  say YES or NO. They can't make a trade bigger or invent a new one.

Where it sits in the season loop (arena/season.py), in this order:
    agent suggests  ->  risk manager checks (code rules)  ->  human approves or rejects
So the human only ever sees trades the risk manager already allowed, and a "yes" can never
break a limit. Two things are NOT sent for approval, on purpose:
- A forced sell from the loss limit. Rules live in code: a person can't veto them.
- A "hold", or a trade that would do nothing (selling with no Bitcoin). Nothing to approve.
A "no" turns the trade into a hold, and the log records who said what.

An approver is any function: approver(request: dict) -> bool. That makes it easy to swap:
tests use always_yes / always_no, the terminal uses TerminalApprover, and the Week 6
dashboard can plug in a button the same way.
"""

from arena.risk import is_forced_by_rules


def always_yes(request: dict) -> bool:
    return True


def always_no(request: dict) -> bool:
    return False


def needs_approval(decision: dict, risk_note: str, wallet: dict | None = None) -> bool:
    """Only real trades go to a human, and never a sell forced by the loss limit.
    A sell with no Bitcoin, or a buy with no cash, would do nothing, so it isn't asked either."""
    if decision["action"] == "hold" or decision.get("size", 0) <= 0:
        return False
    if wallet is not None:
        if decision["action"] == "sell" and wallet["units"] <= 0:
            return False
        if decision["action"] == "buy" and wallet["cash"] <= 0:
            return False
    return not is_forced_by_rules(risk_note)


def describe(request: dict) -> str:
    """The card a person sees before saying yes or no. Uses only data up to today."""
    d, w = request["decision"], request["wallet"]
    total = w["cash"] + w["units"] * w["price"]
    if d["action"] == "buy":
        trade = f"BUY Bitcoin with {d['size']:.0%} of the cash (about ${w['cash'] * d['size']:,.2f})"
    else:
        trade = f"SELL {d['size']:.0%} of the Bitcoin (about ${w['units'] * d['size'] * w['price']:,.2f})"
    lines = [f"--- {request['date']:%Y-%m-%d}  {request['agent']} suggests a paper trade ---",
             f"Trade:     {trade}",
             f"Reason:    {request.get('reason') or '(no written reason)'}"]
    if request.get("risk_note"):
        lines.append(f"Risk note: {request['risk_note']}")
    lines += [f"Wallet:    ${w['cash']:,.2f} cash + {w['units']:.6f} BTC "
              f"(total ${total:,.2f}, Bitcoin closed at ${w['price']:,.2f})",
              "It would fill at tomorrow's opening price. Fake money only."]
    return "\n".join(lines)


class TerminalApprover:
    """Asks in the terminal: y = approve, n = reject. Anything else asks again.

    If the input ends (Ctrl+Z / Ctrl+D, or no keyboard), the answer is NO: when in doubt,
    don't trade. `ask` and `show` can be replaced, which is how the tests type for you."""

    def __init__(self, ask=input, show=print):
        self.ask = ask
        self.show = show

    def __call__(self, request: dict) -> bool:
        self.show("\n" + describe(request))
        while True:
            try:
                answer = self.ask("Approve this trade? [y/n]: ").strip().lower()
            except EOFError:
                self.show("No answer, so: rejected.")
                return False
            if answer in ("y", "yes"):
                return True
            if answer in ("n", "no"):
                return False
            self.show("Please type y or n.")
