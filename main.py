#!/usr/bin/env python3
"""Hourly SOL/USDC paper-trading bot (bars-replay/v1), stdlib only.

Strategy: trend-filtered mean reversion, long-only, deterministic
(no clock, no environment, no randomness, no network).

Idea, per symbol, from the hourly closes seen so far (warm-up bars
included as history; orders are only sent on tradable bars):

- Trend filter: EMA(12) versus EMA(36). A symbol whose fast average
  sits well below its slow one is falling and is left alone, however
  cheap it looks -- no catching knives.
- Dip gauge: z-score of the close against its 24-bar mean. Inside a
  non-falling trend, a dip (negative z) earns extra weight; a stretched
  price (positive z) earns less, and a very stretched holding is
  trimmed between rebalances.
- Every 8 tradable bars the book is rebalanced toward target weights
  proportional to that combined score, damped by volatility, capped
  at 22% per symbol (harness cap is 25%).
- Total exposure follows market breadth: the share of symbols whose
  trend is positive, nudged by the median 24h return. Broad strength
  invests up to ~96%; broad weakness drops toward ~30% and the rest
  sits in cash, which is how a falling window is beaten.
- A position 6.5% below its cost is sold in full on any bar and the
  symbol rests for 12 bars. Small rebalances are skipped: every fill
  pays fee + slippage, so a target must differ from the holding by
  more than ~2% of equity before it trades.
"""

import json
import math
import sys

REBALANCE_EVERY = 8        # tradable bars between rebalances
WEIGHT_CAP = 0.22          # per-symbol cap (harness allows 0.25)
EXPOSURE_MIN = 0.30
EXPOSURE_MAX = 0.96
STOP_LOSS = 0.935          # sell when value <= 93.5% of cost
STOP_REST_BARS = 12        # bars a stopped-out symbol rests
BUY_DEFICIT_MIN = 0.030    # buy only if short by >3% of equity
TRIM_EXCESS_MIN = 0.050    # trim only if over by >5% of equity
OVERBOUGHT_Z = 1.6         # trim half a holding stretched past this
BUY_SLIP_BPS = 300
SELL_SLIP_BPS = 500


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def ema(series, span):
    alpha = 2.0 / (span + 1.0)
    value = float(series[0])
    for price in series[1:]:
        value += alpha * (price - value)
    return value


class Bot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.max_orders = int(hello["caps"]["max_orders_per_bar"])
        fees = hello.get("fees") or {}
        self.min_notional = int(fees.get("min_notional_quote_units", 1000000))
        self.closes = {s: [] for s in self.symbols}
        self.latest = {}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.tradable_seen = 0
        self.resting_until = {}
        self.trimmed = set()
        self.counter = 0

    # -- account / valuation -------------------------------------------
    def value(self, symbol, qty):
        bar = self.latest.get(symbol)
        if bar is None or qty <= 0:
            return 0
        meta = self.meta[symbol]
        return (qty * int(bar["c"]) * 10 ** self.quote_scale
                // 10 ** (meta["qty_scale"] + meta["price_scale"]))

    def apply(self, batch):
        for bar in batch.get("bars", []):
            sym = bar["symbol"]
            if sym in self.closes and int(bar["c"]) > 0:
                self.closes[sym].append(int(bar["c"]))
                self.latest[sym] = bar
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
            for p in account.get("positions", [])
        }

    # -- signals ---------------------------------------------------------
    def signals(self, symbol):
        """(trend, z, vol, ret24) or None without enough history."""
        series = self.closes[symbol]
        if len(series) < 13:
            return None
        trend = ema(series, 12) / ema(series, 36) - 1.0
        window = series[-24:]
        mean = sum(window) / len(window)
        var = sum((p - mean) ** 2 for p in window) / len(window)
        sd = math.sqrt(var)
        z = (series[-1] - mean) / sd if sd > 0 else 0.0
        rets = [math.log(b / a) for a, b in zip(series[-25:], series[-24:])]
        if len(rets) >= 6:
            m = sum(rets) / len(rets)
            vol = math.sqrt(sum((r - m) ** 2 for r in rets) / len(rets))
        else:
            vol = 0.01
        ret24 = (math.log(series[-1] / series[-25])
                 if len(series) > 24 else 0.0)
        return trend, z, max(vol, 0.002), ret24

    def targets(self):
        """Target weight per symbol (sums to the chosen exposure)."""
        priced = [s for s in self.symbols if s in self.latest]
        sig = {s: self.signals(s) for s in priced}
        known = {s: v for s, v in sig.items() if v is not None}
        if not known:
            # No history yet: an even, mostly-invested start.
            return {s: min(0.125, WEIGHT_CAP) for s in priced}

        breadth = (sum(1 for v in known.values() if v[0] > 0)
                   / len(known))
        rets = sorted(v[3] for v in known.values())
        median_ret = rets[len(rets) // 2]
        exposure = clamp(0.34 + 0.58 * breadth
                         + clamp(median_ret * 2.0, -0.12, 0.08),
                         EXPOSURE_MIN, EXPOSURE_MAX)

        raw = {}
        for sym in priced:
            if sym in self.resting_until and \
                    self.tradable_seen < self.resting_until[sym]:
                continue
            if sym not in known:
                raw[sym] = 0.4
                continue
            trend, z, vol, _ret = known[sym]
            if trend < -0.025 and z > -1.8:
                continue            # falling, and not washed out
            if trend < -0.045:
                continue            # falling too hard at any dip
            trend_score = clamp(trend / 0.012, -1.5, 1.5)
            dip_score = clamp(-z / 1.5, -1.0, 1.3)
            score = 0.55 + 0.45 * trend_score + 0.35 * dip_score
            if score > 0.18:
                raw[sym] = score / math.sqrt(vol)
        if not raw:
            return {}

        weights = {}
        remaining = exposure
        pool = dict(raw)
        while pool and remaining > 0:
            total = sum(pool.values())
            capped = [s for s, r in pool.items()
                      if remaining * r / total > WEIGHT_CAP]
            if not capped:
                for s, r in pool.items():
                    weights[s] = remaining * r / total
                break
            for s in capped:
                weights[s] = WEIGHT_CAP
                remaining -= WEIGHT_CAP
                del pool[s]
        return weights

    # -- orders ------------------------------------------------------------
    def order(self, side, symbol, amount):
        self.counter += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {
            "side": side,
            "client_id": "o%d" % self.counter,
            "symbol": symbol,
            key: str(int(amount)),
            "max_slippage_bps": BUY_SLIP_BPS if side == "buy"
            else SELL_SLIP_BPS,
        }

    def decide(self, seq):
        if seq < self.warmup or self.equity <= 0:
            return []
        orders = []
        sold = set()

        # Stop-loss on every tradable bar.
        for sym in sorted(self.positions):
            qty, cost = self.positions[sym]
            if qty > 0 and cost > 0 \
                    and self.value(sym, qty) <= STOP_LOSS * cost:
                orders.append(self.order("sell", sym, qty))
                sold.add(sym)
                self.resting_until[sym] = \
                    self.tradable_seen + STOP_REST_BARS

        is_rebalance = self.tradable_seen % REBALANCE_EVERY == 0
        self.tradable_seen += 1

        if not is_rebalance:
            # Between rebalances, only harvest a stretched holding once.
            for sym in sorted(self.positions):
                qty, _cost = self.positions[sym]
                if qty <= 0 or sym in sold or sym in self.trimmed:
                    continue
                sig = self.signals(sym)
                if sig is not None and sig[1] > OVERBOUGHT_Z:
                    orders.append(self.order("sell", sym, qty // 2))
                    sold.add(sym)
                    self.trimmed.add(sym)
            return orders[: self.max_orders]

        self.trimmed.clear()
        weights = self.targets()

        # Sells first: full exits, then overweight trims.
        for sym in sorted(self.positions):
            qty, _cost = self.positions[sym]
            if qty <= 0 or sym in sold:
                continue
            held = self.value(sym, qty)
            target = int(self.equity * weights.get(sym, 0.0))
            if sym not in weights:
                orders.append(self.order("sell", sym, qty))
                sold.add(sym)
            elif held - target > TRIM_EXCESS_MIN * self.equity and held > 0:
                sell_qty = qty * (held - target) // held
                if 0 < sell_qty < qty:
                    orders.append(self.order("sell", sym, sell_qty))
                    sold.add(sym)

        # Buys from cash on hand (same-reply sell proceeds do not fund
        # buys, so a rotation finishes deploying at the next rebalance).
        budget = int(self.cash * 0.995)
        for sym in sorted(weights, key=lambda s: (-weights[s], s)):
            if sym in sold or budget < self.min_notional:
                continue
            qty, _cost = self.positions.get(sym, (0, 0))
            deficit = int(self.equity * weights[sym]) - self.value(sym, qty)
            if deficit > BUY_DEFICIT_MIN * self.equity:
                amount = min(deficit, budget)
                if amount >= self.min_notional:
                    orders.append(self.order("buy", sym, amount))
                    budget -= amount
        return orders[: self.max_orders]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            bot.apply(msg)
            orders = bot.decide(int(msg["seq"]))
            out.write(json.dumps(
                {"type": "reply", "seq": msg["seq"], "orders": orders},
                separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()

# Post-open revision: verified entry gate and output before submit.
