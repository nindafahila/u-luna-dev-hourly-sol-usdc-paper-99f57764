#!/usr/bin/env python3
"""Trend-filtered mean-reversion bot for hourly SOL/USDC paper trading.

Protocol (bars-replay/v1): the harness sends one ``hello`` JSON
line naming the seven symbols, scales, caps and fees, then one
``batch`` line per hourly bar with closes and the account state.
Every batch is answered with one ``reply`` line echoing its
``seq`` and listing orders; fills happen at the next bar's open
and same-reply sell proceeds cannot fund buys. Warm-up batches
build history only.

The idea, per symbol, from the closes seen so far:

* Trend filter first: EMA(12) against EMA(36). A symbol whose
  fast average sits well below its slow one is falling and is
  left alone however cheap it looks -- no catching knives. The
  only exception is a genuinely washed-out dip (z below -1.8),
  and even that is refused once the trend is under -4.5%.
* Dip gauge second: the z-score of the close against its 24-bar
  mean. Inside a healthy trend a dip earns extra weight, a
  stretched price earns less, and a very stretched holding
  (z above 1.6) is trimmed by half between rebalances, once.
* Every 8 tradable bars the book rebalances toward target
  weights proportional to the combined trend+dip score, damped
  by the square root of volatility and capped at 22% per symbol
  (the harness allows 25%), with the cap redistributed fairly.
* Total exposure follows market breadth -- the share of symbols
  with a positive trend -- nudged by the median 24-hour return:
  roughly 30% invested in broad weakness, up to 96% in broad
  strength. The rest sits in cash, which is how a falling
  72-hour window beats buy-and-hold.
* A position 6.5% below its cost is sold in full on any bar and
  the symbol rests for 12 bars. Small moves are skipped: buys
  need a deficit over 3% of equity and trims an excess over 5%,
  because every fill pays fee plus slippage.

Long-only, standard library only, no clock, no environment, no
randomness, no network: identical input, identical orders.
"""

import json
import math
import sys

REBALANCE_EVERY = 8  # tradable bars between full rebalances
WEIGHT_CAP = 0.22
EXPOSURE_MIN = 0.30
EXPOSURE_MAX = 0.96
EXPOSURE_BASE = 0.34
EXPOSURE_BREADTH = 0.58
STOP_LOSS_FRACTION = 0.935
STOP_REST_BARS = 12
BUY_DEFICIT_MIN = 0.030
TRIM_EXCESS_MIN = 0.050
OVERBOUGHT_Z = 1.6
FALLING_TREND = -0.025
KNIFE_TREND = -0.045
WASHED_OUT_Z = -1.8
MIN_SCORE = 0.18
BUY_SLIPPAGE_BPS = 300
SELL_SLIPPAGE_BPS = 500
CASH_BUFFER = 0.995


def clamp(value, low, high):
    return low if value < low else high if value > high else value


def exponential_average(series, span):
    alpha = 2.0 / (span + 1.0)
    average = float(series[0])
    for price in series[1:]:
        average += alpha * (price - average)
    return average


class MeanReversionBot:
    """Reply engine holding history, positions, and resting names."""

    def __init__(self, hello):
        self.symbols = [entry["symbol"] for entry in hello["symbols"]]
        self.meta = {entry["symbol"]: entry for entry in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.max_orders = int(hello["caps"]["max_orders_per_bar"])
        fees = hello.get("fees") or {}
        self.min_notional = int(fees.get("min_notional_quote_units", 1000000))
        self.closes = {symbol: [] for symbol in self.symbols}
        self.latest_bar = {}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.tradable_seen = 0
        self.resting_until = {}
        self.trimmed_this_cycle = set()
        self.order_counter = 0

    # -- bookkeeping -------------------------------------------------
    def record_batch(self, batch):
        for bar in batch.get("bars", []):
            symbol = bar["symbol"]
            if symbol in self.closes and int(bar["c"]) > 0:
                self.closes[symbol].append(int(bar["c"]))
                self.latest_bar[symbol] = bar
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            pos["symbol"]: (int(pos["qty"]), int(pos["cost_quote_units"]))
            for pos in account.get("positions", [])
        }

    def holding_value(self, symbol, qty):
        """Value of ``qty`` of ``symbol`` in quote units."""
        bar = self.latest_bar.get(symbol)
        if bar is None or qty <= 0:
            return 0
        meta = self.meta[symbol]
        numerator = qty * int(bar["c"]) * 10 ** self.quote_scale
        return numerator // 10 ** (meta["qty_scale"] + meta["price_scale"])

    # -- signals -------------------------------------------------------
    def signals(self, symbol):
        """(trend, z, volatility, return24) or None if history is short."""
        series = self.closes[symbol]
        if len(series) < 13:
            return None
        trend = exponential_average(series, 12) \
            / exponential_average(series, 36) - 1.0
        window = series[-24:]
        mean = sum(window) / len(window)
        variance = sum((price - mean) ** 2 for price in window) / len(window)
        deviation = math.sqrt(variance)
        z_score = (series[-1] - mean) / deviation if deviation > 0 else 0.0
        returns = [
            math.log(newer / older)
            for older, newer in zip(series[-25:], series[-24:])
        ]
        if len(returns) >= 6:
            centre = sum(returns) / len(returns)
            volatility = math.sqrt(
                sum((r - centre) ** 2 for r in returns) / len(returns)
            )
        else:
            volatility = 0.01
        return24 = math.log(series[-1] / series[-25]) \
            if len(series) > 24 else 0.0
        return trend, z_score, max(volatility, 0.002), return24

    def market_exposure(self, known):
        """How much of the book to invest, from breadth and median move."""
        breadth = sum(1 for v in known.values() if v[0] > 0) / len(known)
        median_return = sorted(v[3] for v in known.values())[len(known) // 2]
        exposure = EXPOSURE_BASE + EXPOSURE_BREADTH * breadth \
            + clamp(median_return * 2.0, -0.12, 0.08)
        return clamp(exposure, EXPOSURE_MIN, EXPOSURE_MAX)

    def raw_scores(self, priced, known):
        """Unnormalised appetite per symbol after the trend filter."""
        raw = {}
        for symbol in priced:
            if self.tradable_seen < self.resting_until.get(symbol, -1):
                continue  # stopped out recently; let it rest
            if symbol not in known:
                raw[symbol] = 0.4  # no signal yet: modest placeholder
                continue
            trend, z_score, volatility, _ret = known[symbol]
            if trend < FALLING_TREND and z_score > WASHED_OUT_Z:
                continue  # falling and not washed out
            if trend < KNIFE_TREND:
                continue  # falling too hard at any dip
            trend_score = clamp(trend / 0.012, -1.5, 1.5)
            dip_score = clamp(-z_score / 1.5, -1.0, 1.3)
            score = 0.55 + 0.45 * trend_score + 0.35 * dip_score
            if score > MIN_SCORE:
                raw[symbol] = score / math.sqrt(volatility)
        return raw

    def target_weights(self):
        """Target weight per symbol, summing to the chosen exposure."""
        priced = [s for s in self.symbols if s in self.latest_bar]
        known = {}
        for symbol in priced:
            result = self.signals(symbol)
            if result is not None:
                known[symbol] = result
        if not known:
            # No history yet: an even, mostly-invested start.
            return {symbol: min(0.125, WEIGHT_CAP) for symbol in priced}

        exposure = self.market_exposure(known)
        pool = self.raw_scores(priced, known)
        if not pool:
            return {}

        # Water-fill: cap any name over WEIGHT_CAP and redistribute
        # what it could not take among the names still uncapped.
        weights = {}
        remaining = exposure
        while pool and remaining > 0:
            total = sum(pool.values())
            capped = [
                symbol for symbol, appetite in pool.items()
                if remaining * appetite / total > WEIGHT_CAP
            ]
            if not capped:
                for symbol, appetite in pool.items():
                    weights[symbol] = remaining * appetite / total
                break
            for symbol in capped:
                weights[symbol] = WEIGHT_CAP
                remaining -= WEIGHT_CAP
                del pool[symbol]
        return weights

    # -- orders ----------------------------------------------------------
    def make_order(self, side, symbol, amount):
        self.order_counter += 1
        amount_key = "notional_quote_units" if side == "buy" else "qty"
        return {
            "side": side,
            "client_id": f"o{self.order_counter}",
            "symbol": symbol,
            amount_key: str(int(amount)),
            "max_slippage_bps": BUY_SLIPPAGE_BPS if side == "buy"
            else SELL_SLIPPAGE_BPS,
        }

    def stop_loss_exits(self, orders, sold):
        for symbol in sorted(self.positions):
            qty, cost = self.positions[symbol]
            if qty > 0 and cost > 0 \
                    and self.holding_value(symbol, qty) \
                    <= STOP_LOSS_FRACTION * cost:
                orders.append(self.make_order("sell", symbol, qty))
                sold.add(symbol)
                self.resting_until[symbol] = \
                    self.tradable_seen + STOP_REST_BARS

    def overbought_trims(self, orders, sold):
        """Between rebalances, halve a stretched holding once."""
        for symbol in sorted(self.positions):
            qty, _cost = self.positions[symbol]
            if qty <= 0 or symbol in sold \
                    or symbol in self.trimmed_this_cycle:
                continue
            result = self.signals(symbol)
            if result is not None and result[1] > OVERBOUGHT_Z:
                orders.append(self.make_order("sell", symbol, qty // 2))
                sold.add(symbol)
                self.trimmed_this_cycle.add(symbol)

    def rebalance_sells(self, weights, orders, sold):
        """Full exits for names leaving the book, trims for the heavy."""
        for symbol in sorted(self.positions):
            qty, _cost = self.positions[symbol]
            if qty <= 0 or symbol in sold:
                continue
            held = self.holding_value(symbol, qty)
            target = int(self.equity * weights.get(symbol, 0.0))
            if symbol not in weights:
                orders.append(self.make_order("sell", symbol, qty))
                sold.add(symbol)
            elif held - target > TRIM_EXCESS_MIN * self.equity and held > 0:
                sell_qty = qty * (held - target) // held
                if 0 < sell_qty < qty:
                    orders.append(self.make_order("sell", symbol, sell_qty))
                    sold.add(symbol)

    def rebalance_buys(self, weights, orders, sold):
        """Deploy cash on hand; same-reply sell proceeds do not count."""
        budget = int(self.cash * CASH_BUFFER)
        for symbol in sorted(weights, key=lambda s: (-weights[s], s)):
            if symbol in sold or budget < self.min_notional:
                continue
            qty, _cost = self.positions.get(symbol, (0, 0))
            deficit = int(self.equity * weights[symbol]) \
                - self.holding_value(symbol, qty)
            if deficit > BUY_DEFICIT_MIN * self.equity:
                amount = min(deficit, budget)
                if amount >= self.min_notional:
                    orders.append(self.make_order("buy", symbol, amount))
                    budget -= amount

    def decide(self, seq):
        if seq < self.warmup or self.equity <= 0:
            return []
        orders = []
        sold = set()
        self.stop_loss_exits(orders, sold)

        is_rebalance = self.tradable_seen % REBALANCE_EVERY == 0
        self.tradable_seen += 1

        if not is_rebalance:
            self.overbought_trims(orders, sold)
            return orders[:self.max_orders]

        self.trimmed_this_cycle.clear()
        weights = self.target_weights()
        self.rebalance_sells(weights, orders, sold)
        self.rebalance_buys(weights, orders, sold)
        return orders[:self.max_orders]


def run(stream_in, stream_out):
    bot = None
    for line in stream_in:
        line = line.strip()
        if not line:
            continue
        message = json.loads(line)
        kind = message.get("type")
        if kind == "hello":
            bot = MeanReversionBot(message)
        elif kind == "batch" and bot is not None:
            bot.record_batch(message)
            reply = {
                "type": "reply",
                "seq": message["seq"],
                "orders": bot.decide(int(message["seq"])),
            }
            stream_out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            stream_out.flush()
        elif kind == "done":
            break


def main():
    run(sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
