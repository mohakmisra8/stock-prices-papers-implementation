# Stock Prices — Papers Implementation

A small testbed for **evaluating open-source (AI) models** by having them
implement and reproduce results from published quantitative-finance papers.
The first paper implemented here is a Markov-chain stock-price predictor,
re-run at scale against the full S&P 500.

> **Why this repo exists:** the whole point is to test out open-sourced models —
> i.e. to see how well open models can read a research paper, implement its
> method faithfully, extend it to a real-world dataset, and produce honest,
> reproducible results.

## Paper credit

This implementation is based on:

> **Siwei Wang (2023).** *Stock Price Prediction Based on Markov Chains.*
> Highlights in Business, Economics and Management (EDMS 2023), Volume 23.
> School of Economics and Management, Beijing University of Posts and
> Telecommunications, Beijing, China.

The paper is included in this repo as
[`Stock_Price_Prediction_Based_on_Markov_Chains.pdf`](Stock_Price_Prediction_Based_on_Markov_Chains.pdf).
All credit for the original method belongs to the author; this repo only
reproduces and stress-tests it.

## Method (in brief)

1. **Three states.** Each trading day is labelled by its return: `up`, `stable`,
   or `down`. The paper uses an absolute price threshold; for a cross-sectional
   run over ~500 stocks at very different price levels we use a **percentage**
   threshold (±1% daily return) so every name is treated comparably.
2. **Transition matrix.** A 3×3 one-step transition probability matrix `P` is
   estimated from the historical state sequence.
3. **Forecast.** For an `N`-day forecast, `P` is raised to the `N`-th power
   (`Pᴺ`); the current state's row gives the probabilities of `up`/`stable`/`down`.
4. **Recommendation score.** `score = P(up) − P(down)` over a ~1-month horizon.
5. **Reliability.** Accuracy is measured **out-of-sample** (train on the first
   70%, test on the last 30%) and compared against a majority-class baseline.

## Scripts

| File | What it does |
| --- | --- |
| `analyze.py` | Standalone deep-dive on a spread of S&P 500 names: Markov accuracy across return thresholds and horizons, vs. KNN / Decision Tree / Logistic Regression baselines. Saves metrics + figures. |
| `run_sp500.py` | Runs the predictor across the **entire** S&P 500, ranks 1-month up-tilt recommendations, and saves summary figures. |
| `build_notebook.py` | Builds the exploratory analysis notebook. |
| `build_report.py` | Builds a self-contained S&P 500 report notebook (table + figures + top picks). |

## Figures

Generated result images (tracked in the repo):

- `fig_accuracy_vs_horizon.png` — Markov accuracy vs forecast horizon.
- `fig_markov_vs_majority_30d.png` — Markov vs majority-class baseline at 30 days.
- `fig_sp500_acc_hist.png` — 1-month accuracy distribution across the S&P 500.
- `fig_sp500_acc_vs_horizon.png` — mean accuracy vs horizon across all names.
- `fig_sp500_edge_hist.png` — Markov edge over the baseline.
- `fig_sp500_top_picks.png` — top recommended stocks by up-tilt score.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas matplotlib yfinance scikit-learn requests lxml

python analyze.py        # focused multi-method analysis
python run_sp500.py      # full S&P 500 run + recommendations
```

Price data is pulled live via [`yfinance`](https://pypi.org/project/yfinance/),
so you need network access. Generated CSVs, notebooks, HTML, and logs are
intentionally **not** tracked — only the Python source, result images, and the
paper are committed (see `.gitignore`).

## Disclaimer

This is a research/educational reproduction for testing open-source models. It is
**not** investment advice. Nothing here is a recommendation to buy or sell any
security.
