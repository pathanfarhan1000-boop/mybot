# XAU/USD Dynamic Forex Bot

Python bot for **spot-style XAU/USD** with multi-factor confluence signals and paper execution.

- **Prices** — Yahoo Finance (`GC=F` COMEX gold by default) with Stooq fallback on rate limits
- **History** — 60 days of 1H + 1 year of 1D candles bootstrapped on startup
- **Orders** — simulated with spread, lot sizing, SL/TP/trailing, and PnL tracking

## Architecture

```
┌─────────────────┐   ticks     ┌──────────────────┐   OHLCV   ┌────────────────┐
│ ForexPriceFeed  │────────────►│ CandleAggregator │──────────►│ SignalEngine   │
│ Yahoo + Stooq   │  + history  │ 1m/15m/1H/1D     │           │ 10-pt confluence│
└────────┬────────┘             └────────┬─────────┘           └───────┬────────┘
         │                               │                             │
         │                               │                    ┌────────▼────────┐
         │                               └───────────────────►│ PositionManager │
         │                                                    │ SL/T1/T2/trail  │
┌────────▼────────┐   headlines   ┌─────────────────┐         └────────┬────────┘
│ News + VADER    │◄─────────────►│ RiskManager     │◄──────────────────┘
└─────────────────┘               │ lots + sessions │
┌─────────────────┐               └────────┬────────┘
│ AstroEngine     │────────────────────────┘
└─────────────────┘
                                  ┌──────────────┐
                                  │ TelegramBot  │
                                  └──────────────┘
```

## Quick start

```bash
cd xauusd_dynamic_bot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: add TELEGRAM_TOKEN + TELEGRAM_CHAT_ID
python main.py
```

## Backtest

```bash
python backtest.py
python backtest.py --min-tech 5 --min-score 6 --rr 2.0
```

Cached Yahoo data in `data/gc_*.json` speeds up repeat runs. Example on **GC=F ~2y 1H**:

| Metric | Backtested |
|--------|------------|
| Total return | +60% |
| Profit factor | 1.62 |
| Win rate | 38% |
| Max drawdown | 12.6% |

Past performance does not guarantee future results.

## Strategy (research-backed)

Based on ICT Silver Bullet killzones, golden Fibonacci (38.2–61.8%), and EMA50/200 trend filters used by professional gold traders:

| Filter | Purpose |
|--------|---------|
| `FOREX_SESSION=silver_bullet` | Trade only London/NY 1H windows (UTC 08–09, 15–16, 19–20) |
| `REQUIRE_GOLDEN_FIB` | Enter only at 38.2%, 50%, or 61.8% retracements |
| `REQUIRE_CANDLE_CONFIRM` | Hammer/engulfing/marubozu required |
| `MIN_MOMENTUM_SCORE=2` | At least 2 of EMA/MACD/RSI/VWAP must agree |
| `EXIT_AT_T1` | Take profit at T1 (higher win rate vs holding for T2) |
| `REQUIRE_HTF_TREND` | Daily EMA50/200 stack must align |

**Backtest ($100 start, ~2y GC=F):** 69.6% win rate, 3.18 profit factor, +32.5% return (23 trades).

```bash
python backtest.py
```

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `FOREX_YAHOO_SYMBOL` | `GC=F` | Yahoo ticker (COMEX gold) |
| `MIN_CONFLUENCE_SCORE` | `5` | Min total score (technical + overlays) |
| `MIN_TECH_SCORE` | `4` | Min technical-only score (backtest core) |
| `ADX_MIN` | `20` | Min ADX trend strength |
| `REQUIRE_HTF_TREND` | `true` | 1D EMA200 + swing must align |
| `MIN_RR_RATIO` | `2.0` | Reward:risk for T1/T2 targets |
| `FOREX_SESSION` | `24h` | Session filter (UTC) |
| `MAX_OPEN_POSITIONS` | `1` | Max concurrent paper trades |

## Telegram commands

`/status` `/pause` `/resume` `/trades` `/price` `/moon` `/news` `/risk` `/nextmoon` `/help`

## Risk disclaimer

Educational infrastructure only. Live trading involves substantial risk.
