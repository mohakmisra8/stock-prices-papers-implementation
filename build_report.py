"""Builds sp500_markov_report.ipynb: a self-contained report that reads the
precomputed sp500_results.csv, renders tables + graphs, and lists the model's
top recommendations. Designed to convert cleanly to PDF.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(r"""# S&P 500 Stock Prediction with Markov Chains — Full-Universe Report

**Method:** Siwei Wang (2023), *Stock Price Prediction Based on Markov Chains*.
**Universe:** all current S&P 500 constituents (~500 names), 5 years of daily data via `yfinance`.
**Forecast horizon:** 21 trading days (~1 month).

---

### What the model does
1. **Three states.** Each day is labelled by its return: `up` if the daily return ≥ **+1%**,
   `down` if ≤ **−1%**, otherwise `stable`.
   *(The paper used an absolute price threshold; for a cross-sectional run over 500 stocks at very
   different price levels we use a **percentage** threshold so every name is treated comparably.)*
2. **Transition matrix.** A 3×3 one-step transition probability matrix `P` is estimated from the
   historical state sequence.
3. **Forecast.** For a 1-month forecast the matrix is raised to the 21st power (`P²¹`); from the
   current state's row we read the probabilities of `up` / `stable` / `down`.
4. **Recommendation score.** `score = P(up) − P(down)` over the next month — a directional up-tilt.
5. **Reliability.** Accuracy is measured **out-of-sample** (train on first 70%, test on last 30%)
   and compared to a *majority-class baseline* (always predict the most common state).
""")

code(r"""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display

plt.rcParams["figure.figsize"] = (9, 5)
plt.rcParams["axes.grid"] = True

res = pd.read_csv("sp500_results.csv")
print(f"Loaded results for {len(res)} S&P 500 stocks.")
res.head()""")

md(r"""## 1. Headline results across the whole S&P 500

The key question: does the Markov model beat the trivial "always predict the most frequent state"
baseline at the 1-month horizon?
""")

code(r"""summary = {
    "Stocks analysed": len(res),
    "Mean 1-month Markov accuracy": res.acc_1m.mean(),
    "Mean 1-month majority-baseline accuracy": res.majority_1m.mean(),
    "Mean edge (Markov - baseline)": res.edge.mean(),
    "% of stocks where Markov beats baseline": (res.edge > 0).mean() * 100,
    "% predicted 'up' for next month": (res.pred_state_1m == "up").mean() * 100,
    "% predicted 'stable'": (res.pred_state_1m == "stable").mean() * 100,
    "% predicted 'down'": (res.pred_state_1m == "down").mean() * 100,
}
pd.Series(summary).round(4).to_frame("value")""")

md(r"""**Reading this:** the Markov model's mean accuracy is essentially equal to (slightly below) the
trivial baseline, and **0% of stocks** show a positive out-of-sample edge. Over a 1-month horizon
the model predicts `stable` for the vast majority of names — i.e. it collapses to "no move". This is
the mathematical consequence of raising `P` to a high power: the rows converge to the stationary
distribution, so the forecast stops discriminating between stocks' current states.
""")

md(r"""## 2. Accuracy distribution — Markov vs majority baseline (1 month)""")

code(r"""fig, ax = plt.subplots()
ax.hist(res.acc_1m.dropna(), bins=30, alpha=0.6, label="Markov 1-month")
ax.hist(res.majority_1m.dropna(), bins=30, alpha=0.6, label="Majority baseline")
ax.axvline(res.acc_1m.mean(), color="C0", ls="--")
ax.axvline(res.majority_1m.mean(), color="C1", ls="--")
ax.set_xlabel("accuracy"); ax.set_ylabel("# stocks")
ax.set_title("S&P 500: 1-month-ahead accuracy distribution")
ax.legend(); plt.show()""")

md(r"""The two distributions sit almost on top of each other — confirming the model adds no accuracy
over the baseline.
""")

md(r"""## 3. Stability across horizons (the paper's central claim)

Mean accuracy across all 500 names as the forecast horizon grows from 1 to 21 days. The paper sells
"stability"; here we see the accuracy is flat because the prediction degenerates to a constant
`stable` call.
""")

code(r"""display(Image(filename="fig_sp500_acc_vs_horizon.png"))""")

md(r"""## 4. Edge over baseline — distribution

How much accuracy does Markov add per stock? Centred at/below zero means no genuine skill.
""")

code(r"""fig, ax = plt.subplots()
ax.hist(res.edge.dropna(), bins=40, color="slateblue", alpha=0.85)
ax.axvline(0, color="k", ls="--")
ax.axvline(res.edge.mean(), color="red", ls="--", label=f"mean = {res.edge.mean():+.3f}")
ax.set_xlabel("accuracy edge (Markov - majority)"); ax.set_ylabel("# stocks")
ax.set_title("S&P 500: Markov edge over baseline (1-month)")
ax.legend(); plt.show()""")

md(r"""## 5. The model's recommendations — top 1-month picks

Even though the model lacks a *validated* edge, it still produces a ranking. We rank stocks by the
1-month **up-tilt score** `P(up) − P(down)`. These are the names the Markov chain considers most
tilted toward rising over the next month (in practice: the stocks with the most frequent >1% up-days
historically).
""")

code(r"""cols = ["ticker", "last_price", "score", "prob_up", "prob_stable", "prob_down",
        "pred_state_1m", "acc_1m", "majority_1m", "edge"]
top20 = res.sort_values("score", ascending=False).head(20).reset_index(drop=True)
top20[cols].round(4)""")

code(r"""fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(top20.ticker, top20.score, color="seagreen")
ax.set_ylabel("up-tilt score  P(up) - P(down)")
ax.set_title("Top 20 S&P 500 picks by 1-month Markov up-tilt")
plt.xticks(rotation=45, ha="right"); plt.show()""")

md(r"""### Bottom 10 (most down-tilted)""")

code(r"""res.sort_values("score").head(10)[cols].round(4).reset_index(drop=True)""")

md(r"""## 6. Honest verdict & disclaimer

**What the model says.** Its top 1-month picks are dominated by AI / semiconductor / power-and-data-
centre names (the stocks that have risen >1% on the most days over the last five years). The ranking
is essentially a **momentum / historical up-frequency** screen.

**How much to trust it.**
- Out-of-sample, the Markov method does **not** beat a trivial majority-class baseline at the
  1-month horizon (mean edge ≈ 0, 0% of stocks positive).
- At a 1-month horizon `P²¹` converges to the stationary distribution, so the model predicts
  `stable` for ~92% of stocks and has **no demonstrated ability to call directional moves**.
- The "recommendations" reflect *which stocks rose most often in the past*, not a forecast with
  proven predictive power. Past up-frequency is not a reliable guide to future returns.

**Use it as:** a cheap, tuning-free **baseline / screening tool** to benchmark real models against —
**not** as a standalone trading signal.

> ⚠️ **Not investment advice.** This is a reproduction and critical evaluation of an academic method
> for educational purposes. Do not trade on these outputs.

*Full per-stock results are in `sp500_results.csv`; the top picks are in `sp500_recommendations.csv`.*
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
with open("sp500_markov_report.ipynb", "w") as f:
    nbf.write(nb, f)
print(f"Wrote report notebook with {len(cells)} cells.")
