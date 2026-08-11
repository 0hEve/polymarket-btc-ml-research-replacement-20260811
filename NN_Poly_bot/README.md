# NN_Poly_bot

The primary Python research package for BTC up/down prediction markets.

The 5-minute path combines Polymarket market observations and aligned BTC
reference data into causal features, trains sequence models, calibrates their
probabilities, and evaluates decisions through shared fee, execution, and risk
logic. The hourly and Binance-specific modules are separate experiments.

Run commands from the repository root:

```bash
python -m NN_Poly_bot.training.train
python -m NN_Poly_bot.backtesting.backtester
python -m NN_Poly_bot.live.paper_trader
```

Download the release dataset first with `./scripts/download_dataset.sh`. Paths
are resolved from the repository root through `config/env.py`; do not hard-code
machine-specific directories.

The live execution module requires explicit wallet/API configuration and can
place real orders. It is not required for training, backtesting, or paper
trading. No profitability claim is made by this repository.
