# Polymarket BTC ML Research

An experimental quant stack for a narrow market-microstructure question:

> When BTC spot, a binary prediction-market tape, and its order book disagree
> inside a 300-second market, is the disagreement information or noise?

The system does not let a neural network emit orders directly. A model estimates
the probability that the contract resolves **YES**. A separate policy compares
that estimate with the executable contract price, rejects uncertain or
uneconomic signals, sizes accepted risk, and hands the result to a simulated,
paper, or real execution adapter.

> [!WARNING]
> This is research software, not financial advice. Backtests and paper results
> are not evidence of live profitability. The real-order adapter is explicitly
> credential-gated and should be reviewed before use.

## The quant loop

For each evaluation step, the core calculation is conceptually:

```text
p_model  = P(YES | X[t-35 : t])
edge     = p_model - executable_yes_price
action   = policy(edge, entropy, ensemble_SNR, price_zone, regime, fees)
size     = capped_fractional_Kelly(p_effective, price, bankroll, drawdown)
```

`X` is not a raw price series. It is a causal, fixed-width state built from
three synchronized views of the same market:

1. Polymarket trade and implied-probability behavior;
2. Polymarket CLOB spread, depth, and imbalance dynamics;
3. BTC spot trade flow relative to the contract's price-to-beat reference.

The default model consumes 36 five-second states—three minutes of context—and
produces a resolution logit. An architecturally diverse ensemble averages raw
logits before calibration. The distinction matters: averaging probabilities
would produce a different estimator because the sigmoid is nonlinear.

## End-to-end architecture

```text
                         ┌──────────────── market identity ────────────────┐
Gamma REST ─────────────>│ active 5m contract, YES/NO token IDs, end time │
                         └──────────────────────┬──────────────────────────┘
                                                │
CLOB REST snapshot ──> seeded YES/NO books ─────┤
CLOB WebSocket ──────> trades + L2 book deltas ─┤
Binance aggTrades ───> BTC price/volume flow ───┤
price-to-beat source -> oracle baseline ─────────┘
                                                │
                                                v
                                  per-market in-memory buffers
                                                │
                         60 × 5-second causal resampling grid
                                                │
                                                v
                         shared feature contract + StandardScaler
                                                │
                         36-step sliding inference window
                                                │
                                                v
                      LSTM / GRU / TCN / CNN-LSTM ensemble
                          raw-logit mean + Platt calibration
                                                │
                                                v
                  abstention and fee-aware strategy policy
                                                │
                     drawdown-aware fractional Kelly sizing
                                                │
                   ┌──────────────┬──────────────┴─────────────┐
                   v              v                            v
             backtest fill     paper ledger              CLOB orders
              simulation       simulation             poll/cancel/settle
                   └──────────────┴──────────────┬─────────────┘
                                                v
                              atomic bot-state JSON + history
                                                v
                                  FastAPI SSE -> React UI
```

## How market data becomes a model input

### 1. Market discovery and clock alignment

`PolymarketClient` queries Gamma for the active `btc-updown-5m` contract and
resolves its YES/NO CLOB token IDs. `PolymarketWSClient` then seeds both books
from REST before subscribing to the market channel. Trade events create ticks;
book events mutate in-memory bid/ask maps. The client reconnects with backoff,
re-seeds after reconnecting, drains stale ticks when the contract changes, and
falls back to REST polling when the stream is unavailable.

In parallel, `BinanceClient.get_trades_since()` reads BTCUSDT aggregate trades.
It starts with a timestamp query and then resumes by aggregate-trade ID, avoiding
the gap that a timestamp-only query can create when more than 1,000 trades share
a time range. Every observation is converted to milliseconds from the current
market's start. Buffers and rolling state are reset at the market boundary so a
new contract cannot inherit momentum or depth from the previous one.

### 2. A deterministic 60-step state space

`build_time_grid_for_slug()` and `get_live_time_grid_features()` implement the
historical and online sides of the same contract. A five-minute market becomes
60 five-second bins:

- Polymarket ticks become VWAP, open/close, real trade count, and aggressor
  direction. Empty price bins carry the last known state, while synthetic
  midpoints do not inflate trade counts.
- Order-book snapshots are forward-filled to each bin and reduced to spread,
  relative spread, top-level imbalance, depth ratios, and log depth.
- Binance trades become BTC VWAP, volume, buy volume, intensity, and return from
  the price-to-beat baseline.

`add_time_grid_features()` derives the model state: short-horizon returns and
volatility, buy ratios, tick intensity, order-book imbalance changes,
Polymarket/BTC divergence and its rate of change, price extremity, and cyclical
UTC hour/day encodings. Absolute Polymarket price, absolute BTC price, raw
counts, and the step index are excluded from the learned input. The strategy
still sees the current contract price separately because price determines edge
and payoff, not the latent market state.

### 3. Training without cross-market leakage

Training records are grouped by market, ordered by the market timestamp encoded
in the slug, and split at the market level into train/validation/test segments.
Windows from one contract therefore cannot appear on both sides of a split. The
`StandardScaler` is fitted only on training-market rows and is serialized with
the exact ordered feature list.

The primary ensemble plan contains seven members: three LSTMs, two GRUs, one
TCN, and one CNN-LSTM. The attention-enabled LSTM applies input dropout, a
recurrent layer, LayerNorm, multi-head temporal self-attention, mean pooling,
and a compact GELU head. Other members preserve the same
`[batch, sequence, features] -> logit` interface.

The resolution path uses focal/return-weighted binary loss, label smoothing,
class-aware sampling, early stopping, and a validation trading objective. After
fitting, validation logits calibrate the ensemble with temperature or Platt
scaling. Checkpoints carry the model-contract version, target type, input
dimension, and a hash of the feature-column order. Backtest and runtime loaders
fail on incompatible contracts instead of silently feeding a model reordered
features.

### 4. Inference is an abstaining estimator

At a valid market step, every ensemble member receives the identical scaled
window. The runtime computes:

- the mean raw logit;
- logit variance and signal-to-noise ratio `|mean| / (std + epsilon)`;
- a calibrated `P(YES)`;
- binary entropy and divergence from the market price.

`decide_trade_action()` is deliberately outside the neural model. It can reject
a prediction for low ensemble agreement, low conviction, an extreme price
zone, high entropy, insufficient post-fee edge, excessive divergence, disabled
direction, missing consecutive confirmation, or a conflicting regime. A model
prediction is therefore evidence presented to a policy—not an order.

### 5. Risk and execution are separate layers

For an accepted LONG or SHORT, `compute_effective_probability()` maps the
resolution estimate onto the purchased side and caps overconfident
probabilities. `compute_bet_size()` applies fractional Kelly sizing, current
bankroll, the market-level allowance, per-trade caps, minimum viable order size,
and exchange share rounding. Kelly exposure is reduced under drawdown and can
be scaled by model conviction.

The backtester and paper trader call the shared strategy, risk, fee, and
settlement code. The realistic entry simulator applies deterministic seeded
partial fills, bounded Gaussian slippage, taker offset, bankroll checks, and the
dynamic crypto-market fee formula. The live adapter preserves the same decision
pipeline but replaces simulated fills with authenticated CLOB order placement,
status polling, cancellation, balance synchronization, and resolution handling.

This separation is the central parity boundary: research, paper, and live modes
should disagree only where execution necessarily differs.

## Runtime observability

Each trader owns a `DashboardStateWriter`. Once per second it atomically
replaces a compact state document and appends balance/trade history separately.
The FastAPI service scans active bot state, marks writers offline after 30
seconds, exposes state/history/trade endpoints, and emits the complete bot list
over Server-Sent Events every second. The React client uses one `EventSource`,
reconnects after transport failure, and renders bankroll, drawdown, current
market, positions, and analytics without coupling the UI to model internals.

## Code map

| Module | Responsibility |
| --- | --- |
| `NN_Poly_bot/data/` | Historical loading, resolution attachment, source alignment, and fixed-grid construction |
| `NN_Poly_bot/features/` | Causal feature definitions and the ordered numeric model contract |
| `NN_Poly_bot/models/` | LSTM, GRU, TCN, CNN-LSTM, losses, metrics, and the architecture registry |
| `NN_Poly_bot/training/` | Market-level splitting, scaling, windowing, fitting, calibration, ensembles, and checkpoints |
| `NN_Poly_bot/core/` | Shared inference, strategy filters, Kelly/risk logic, symmetry checks, and execution simulation |
| `NN_Poly_bot/backtesting/` | Historical replay, fill/fee accounting, settlement, and portfolio statistics |
| `NN_Poly_bot/live/` | Market discovery, WebSocket/REST ingestion, Binance alignment, paper runtime, real-order runtime, and state output |
| `NN_Poly_bot/hourly/` | Parallel one-hour TCN/Transformer research path with embargoed walk-forward evaluation |
| `NN_Poly_bot/binance_5m/` | BTC-only representation model and optional Polymarket adaptor experiments |
| `dashboard/backend/` | FastAPI, SSE transport, authentication, account persistence, and state readers |
| `dashboard/frontend/` | React/Vite monitoring surface |
| `legacy/` | Earlier experiments retained for reference; not imported by the primary package |

## Running the system

Python 3.11+ and Node.js 20+ are recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r NN_Poly_bot/requirements.txt
```

The main entry points are intentionally separate:

```bash
# Fit the primary model
python -m NN_Poly_bot.training.train

# Replay held-out markets through strategy, risk, and execution
python -m NN_Poly_bot.backtesting.backtester

# Use current public market data with simulated capital
python -m NN_Poly_bot.live.paper_trader
```

Training and backtesting require locally configured historical observations and
generated artifacts. Paper trading requires trained checkpoints, the saved
feature order, and its scaler. Real trading additionally requires explicit
wallet and API credentials; it is never selected by the commands above.

To run the monitoring surface:

```bash
cp dashboard/.env.example dashboard/.env
cp dashboard/backend/admins.example.json dashboard/backend/admins.json
python run_dashboard.py
```

The launcher generates a local JWT secret when needed and starts FastAPI at
`http://localhost:8765` and Vite at `http://localhost:5173`.

## Research status

This repository is a research system, not a production trading service. It has
strong parity checks around features, model contracts, decisions, and sizing,
but several orchestration modules are intentionally explicit and large. The
important open questions are empirical: calibration stability, regime drift,
fill realism, latency sensitivity, and whether measured edge survives fees and
out-of-sample evaluation.

Code is available under the [MIT License](LICENSE).
