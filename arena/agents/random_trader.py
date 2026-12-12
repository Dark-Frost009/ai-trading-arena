"""The random trader: a baseline that makes decisions by rolling dice.

Why have it? If an agent can't beat random choices, its "skill" is just luck.
Each day it rolls a die:
- 90% of days: hold
- 5% of days: buy, with a random size between 10% and 100% of its cash
- 5% of days: sell, with a random size between 10% and 100% of its BTC
That is roughly one trade every 10 days, a similar pace to our agents.

A "seed" is the starting number for the dice. The same seed always gives the same
rolls, so a run can be repeated exactly. We run 20 different seeds and report the
average and the range, because one lucky (or unlucky) run would tell us little.
It never looks at prices, so it cannot see the future.
"""

import random

TRADE_CHANCE = 0.10
SEEDS = list(range(20))


def make_random_trader(seed: int):
    dice = random.Random(seed)  # its own dice, so seeds don't affect each other

    def random_trader(history, wallet) -> dict:
        roll = dice.random()
        size = round(dice.uniform(0.1, 1.0), 2)
        if roll < TRADE_CHANCE / 2:
            return {"action": "buy", "size": size, "confidence": 0.0, "reason": f"dice (seed {seed})"}
        if roll < TRADE_CHANCE:
            return {"action": "sell", "size": size, "confidence": 0.0, "reason": f"dice (seed {seed})"}
        return {"action": "hold", "size": 0.0, "confidence": 0.0, "reason": f"dice (seed {seed})"}

    return random_trader
