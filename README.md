# NFPPUMLDL: Nepal food price forecasting with a Temporal Fusion Transformer

Nepal Food Price Prediction Using Machine Learning Models and Deep Learning

> **Live app:** https://nfppumldl.streamlit.app/ · **Project write-up:** https://rohitchand.me/work/nepal-food-prices/ · **Portfolio:** https://rohitchand.me — by [Rohit Chand](https://rohitchand.me)

Forecasts monthly food prices for Nepal with a Temporal Fusion Transformer trained on
WFP market-price data (2001-2026). The model predicts the next 3 months ahead for every
market, commodity and unit, together with a prediction range designed to hold the
real price 80% of the time. In testing it did so 66% of the time, so treat the ranges as too narrow
(see [docs/RESULTS.md](docs/RESULTS.md)).

## Setup

```bash
pip install -e .
```

## Usage

```bash
python main.py --mode prep     # clean and split the monthly price panel
python main.py --mode train    # train the TFT (checkpoints + training history)
python main.py --mode eval     # evaluate the best checkpoint on the holdout window
python main.py --mode smoke    # tiny 2-epoch end-to-end check
```

Extra experiment scripts: `scripts/benchmark_forecasts.py` (five baseline strategies),
`scripts/rolling_backtest.py` (expanding-window backtest) and `scripts/finetune.py`
(short fine-tuning trials).

## Results (test window 2025-01 .. 2026-08)

| model | pooled MAE (NPR) |
|---|---|
| persistence baseline | 11.03 |
| seasonal naive | 21.40 |
| **TFT (best checkpoint)** | **17.59** |

Skill vs persistence: -0.595 pooled (h1 15.97 / h2 18.24 / h3 18.56). The strong
persistence baseline is hard to beat on this window - all ablations and experiment
reports live in `tft_results/`.

## Tests

```bash
python -m pytest
```

## Experiments

Ablation history, fine-tuning trials, baseline benchmarks and the delta-3 target
experiment are summarised in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Limitations

- The persistence baseline still wins pooled MAE on this holdout; the TFT narrows the
  gap with horizon (per-horizon skill in [docs/RESULTS.md](docs/RESULTS.md)).
- Evaluation covers one country and a 20-month holdout only.

## Data

Source: World Food Programme Nepal food prices (`Dataset/wfp_food_prices_npl.csv`),
monthly observations 2001-2026, cleaned into a contiguous per-series panel by `prep`.

## License

This project's code is released under the [MIT License](LICENSE). Datasets keep their own licences.
