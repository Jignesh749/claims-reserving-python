# claims-reserving-python

A small, tested Python toolkit for **P&C claims reserving**: build loss triangles from
payment-level data, run validation checks, fit chain-ladder and Bornhuetter-Ferguson,
measure uncertainty with Mack standard errors, and **monitor** the model each period with
actual-vs-expected and backtests.

It is written in plain pandas/numpy so the same code runs on a laptop, in CI, or inside a
Databricks notebook, which makes it a template for moving reserving work off legacy R or
spreadsheet processes into Python.

## What it does

| Step | Function | Purpose |
|---|---|---|
| Build | `build_triangle` | payments → cumulative accident-year × development triangle |
| Validate | `validate_triangle` | shape, missing first period, negative or decreasing cumulative paid |
| Fit | `chain_ladder`, `ldf_volume_weighted` | volume-weighted link ratios, CDFs, ultimates, IBNR |
| Fit | `bornhuetter_ferguson` | blends an expected loss ratio with development |
| Uncertainty | `mack_se` | Mack (1993) standard error of reserves by origin year |
| Monitor | `actual_vs_expected` | compares the new diagonal with last period's expectation and flags >10% gaps |
| Validate | `backtest` | holds out the latest diagonal, refits, reports MAPE and bias |

## Run it

```bash
pip install -r requirements.txt
python run_reserving.py        # synthetic data, full reserving run
pytest -q                      # 6 tests
```

Sample output (synthetic data): total chain-ladder reserve about 1.33M with Mack SE about 38K;
all latest-diagonal A/E ratios within ±3%; one-diagonal backtest MAPE under 1%.

## Data

`make_data.py` generates a **synthetic** 10-year paid-loss dataset with a realistic payment
pattern and noise. No real claims data is included.

## Files

- `reserving.py` – the toolkit
- `make_data.py` – synthetic data generator
- `run_reserving.py` – end-to-end reserving run (validate → fit → monitor → report)
- `test_reserving.py` – pytest suite

MIT licensed.
