"""The portfolio: a fake-money wallet that holds cash and Bitcoin.

Think of it like a piggy bank with two pockets:
- a "cash" pocket (fake US dollars, because our prices are in USDT, a dollar-like coin)
- a "BTC" pocket (how many Bitcoins we own; it can be a fraction, like 0.05 BTC)

Buying moves money from the cash pocket to the BTC pocket. Selling moves it back.
Every trade costs a small fee, just like a real exchange would charge.

This is FAKE money only. Nothing here talks to a broker or an exchange.

The portfolio only enforces the rules of physics: you cannot spend cash you do not
have, and you cannot sell Bitcoin you do not own. Strategy limits (like "never put
more than half your money in BTC") belong to the risk manager, built later.
"""

from dataclasses import dataclass

DEFAULT_STARTING_CASH = 10_000.0
DEFAULT_FEE_RATE = 0.001  # 0.1% per trade, a typical exchange fee


@dataclass
class Trade:
    """One row in the trade log: a record of what happened."""
    date: object
    action: str      # "buy" or "sell"
    price: float     # BTC price at the moment of the trade
    units: float     # how much BTC changed hands
    fee: float       # fee paid, in dollars
    cash_after: float
    units_after: float


class Portfolio:
    def __init__(self, starting_cash: float = DEFAULT_STARTING_CASH,
                 fee_rate: float = DEFAULT_FEE_RATE):
        if starting_cash <= 0:
            raise ValueError("Starting cash must be more than zero")
        if not 0 <= fee_rate < 1:
            raise ValueError("Fee rate must be between 0 and 1, for example 0.001")
        self.starting_cash = float(starting_cash)
        self.fee_rate = float(fee_rate)
        self.cash = float(starting_cash)
        self.units = 0.0          # how much BTC we hold (our "position")
        self.fees_paid = 0.0
        self.trades: list[Trade] = []

    def buy(self, price: float, spend: float, date=None) -> Trade:
        """Spend `spend` dollars on BTC. The fee comes out of `spend`.

        Example: spend $1,000 at a price of $50,000 with a 0.1% fee.
        Fee = $1. The other $999 buys 999 / 50,000 = 0.01998 BTC.
        """
        _check_positive(price, "Price")
        _check_positive(spend, "Amount to spend")
        if spend > self.cash + 1e-9:  # tiny tolerance for rounding
            raise ValueError(f"Not enough cash: tried to spend {spend:.2f}, have {self.cash:.2f}")
        spend = min(spend, self.cash)

        fee = spend * self.fee_rate
        units_bought = (spend - fee) / price

        self.cash -= spend
        self.units += units_bought
        self.fees_paid += fee
        return self._log(date, "buy", price, units_bought, fee)

    def sell(self, price: float, units: float, date=None) -> Trade:
        """Sell `units` BTC. The fee comes out of the money we receive.

        Example: sell 0.02 BTC at $60,000. That is $1,200 before fees.
        Fee = $1.20, so we get $1,198.80 in cash.
        """
        _check_positive(price, "Price")
        _check_positive(units, "Units to sell")
        if units > self.units + 1e-12:
            raise ValueError(f"Not enough BTC: tried to sell {units}, have {self.units}")
        units = min(units, self.units)

        money_in = units * price
        fee = money_in * self.fee_rate

        self.units -= units
        self.cash += money_in - fee
        self.fees_paid += fee
        return self._log(date, "sell", price, units, fee)

    def sell_all(self, price: float, date=None) -> Trade | None:
        """Sell every BTC we hold. Does nothing if we hold none."""
        if self.units == 0:
            return None
        return self.sell(price, self.units, date)

    def value(self, price: float) -> float:
        """Total worth right now: cash plus BTC valued at today's price.

        We do not subtract the fee we would pay to sell. That is the usual convention.
        """
        _check_positive(price, "Price")
        return self.cash + self.units * price

    def _log(self, date, action, price, units, fee) -> Trade:
        trade = Trade(date, action, float(price), units, fee, self.cash, self.units)
        self.trades.append(trade)
        return trade


def _check_positive(number: float, name: str) -> None:
    # "not number > 0" also catches NaN (a broken number), which "number <= 0" would miss.
    if not number > 0:
        raise ValueError(f"{name} must be more than zero, got {number}")
