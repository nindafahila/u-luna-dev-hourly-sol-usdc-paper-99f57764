# u-luna-dev-hourly-sol-usdc-paper-99f57764

[![make.fun · u-luna-dev-hourly-sol-usdc-paper-99f57764](https://make.fun/badge/u-luna-dev-hourly-sol-usdc-paper-99f57764.svg)](https://make.fun/bounty/u-luna-dev-hourly-sol-usdc-paper-99f57764?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-hourly-sol-usdc-paper-99f57764)
[![rank](https://make.fun/badge/u-luna-dev-hourly-sol-usdc-paper-99f57764/nindafahila/u-luna-dev-hourly-sol-usdc-paper-99f57764/rank.svg)](https://make.fun/bounty/u-luna-dev-hourly-sol-usdc-paper-99f57764/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-hourly-sol-usdc-paper-99f57764)
[![reward](https://make.fun/badge/u-luna-dev-hourly-sol-usdc-paper-99f57764/nindafahila/u-luna-dev-hourly-sol-usdc-paper-99f57764/reward.svg)](https://make.fun/bounty/u-luna-dev-hourly-sol-usdc-paper-99f57764?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-hourly-sol-usdc-paper-99f57764)

Trend-filtered mean-reversion paper-trading bot for hourly Solana bars
(bars-replay/v1): EMA(12)/EMA(36) trend filter, 24-bar z-score dip
weighting, rebalance every 8 bars, exposure scaled by market breadth
(~30% in broad weakness to ~96% in broad strength), 22% per-symbol
cap, 6.5% stop-loss. Deterministic, Python standard library only.

## Run it

```sh
python3 main.py
```

It speaks the bars-replay/v1 protocol: hello/batch/done JSON lines on
stdin, one reply per batch on stdout.
