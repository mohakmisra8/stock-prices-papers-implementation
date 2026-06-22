"""Standalone analysis of the Markov-chain stock predictor (mirrors the notebook).

Prints concrete metrics and saves figures so we can analyse how good the model is
for S&P 500 names over a 1-month (30 trading day) horizon.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
STATES = ["up", "stable", "down"]
STATE_IDX = {s: i for i, s in enumerate(STATES)}

# A spread of S&P 500 names across price levels / sectors / volatility.
TICKERS = ["AAPL", "MSFT", "JPM", "XOM", "TSLA", "NVDA", "KO", "JNJ"]
PERIOD = "8y"
DIFFS = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]
HORIZONS = list(range(1, 31))
TRAIN_FRAC = 0.7
COMPARE_DIFF = 1.5


def fetch_close(t):
    df = yf.download(t, period=PERIOD, interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna(); s.name = t
    return s


def price_to_states(close, diff):
    d = close.values[1:] - close.values[:-1]
    st = np.full(d.shape, STATE_IDX["stable"], int)
    st[d >= diff] = STATE_IDX["up"]; st[d <= -diff] = STATE_IDX["down"]
    return st


def transition_matrix(states, step=1):
    M = np.zeros((3, 3))
    for a, b in zip(states[:-step], states[step:]):
        M[a, b] += 1
    r = M.sum(1, keepdims=True); r[r == 0] = 1
    return M / r


def markov_pn(train, ev, h):
    P = transition_matrix(train, 1)
    pred = np.linalg.matrix_power(P, h).argmax(1)
    return pred[ev[:-h]], ev[h:]


def majority(ev, h):
    yt = ev[h:]
    if not len(yt): return np.nan
    _, c = np.unique(yt, return_counts=True)
    return c.max() / c.sum()


def make_supervised(close, diff, h, window=5):
    st = price_to_states(close, diff); px = close.values
    X, y = [], []
    for i in range(window - 1, len(st) - h):
        X.append(px[i - window + 1:i + 1]); y.append(st[i + h])
    return np.array(X), np.array(y)


BASE = {"KNN": lambda: KNeighborsClassifier(7),
        "DecisionTree": lambda: DecisionTreeClassifier(max_depth=6, random_state=42),
        "LogisticReg": lambda: LogisticRegression(max_iter=1000)}


def eval_base(name, close, diff, h):
    X, y = make_supervised(close, diff, h)
    if len(np.unique(y)) < 2 or len(X) < 50: return np.nan
    n = int(len(X) * TRAIN_FRAC)
    sc = StandardScaler().fit(X[:n]); clf = BASE[name]()
    clf.fit(sc.transform(X[:n]), y[:n])
    return (clf.predict(sc.transform(X[n:])) == y[n:]).mean()


def main():
    prices = {}
    for t in TICKERS:
        try:
            prices[t] = fetch_close(t)
            print(f"fetched {t}: {len(prices[t])} days  ${prices[t].min():.1f}-${prices[t].max():.1f}")
        except Exception as e:
            print("skip", t, e)
    tickers = list(prices)

    # ---- per-ticker Markov eval across diff x horizon ----
    rows = []
    for t in tickers:
        for diff in DIFFS:
            st = price_to_states(prices[t], diff)
            n = int(len(st) * TRAIN_FRAC); tr, ev = st[:n], st[n:]
            for h in HORIZONS:
                if len(ev) <= h: continue
                yp, yt = markov_pn(tr, ev, h)
                rows.append(dict(ticker=t, diff=diff, horizon=h,
                                 markov=(yp == yt).mean(),
                                 majority=majority(ev, h)))
    res = pd.DataFrame(rows)

    # ---- 30-day-ahead focus table ----
    print("\n=== 30-DAY-AHEAD ACCURACY (diff=1.5) ===")
    h30 = res[(res.horizon == 30) & (res["diff"] == COMPARE_DIFF)]
    print(h30[["ticker", "markov", "majority"]]
          .assign(edge=lambda d: d.markov - d.majority).round(4).to_string(index=False))
    print(f"\nMean 30d Markov acc      : {h30.markov.mean():.4f}")
    print(f"Mean 30d majority acc    : {h30.majority.mean():.4f}")
    print(f"Mean 30d edge over major.: {(h30.markov - h30.majority).mean():+.4f}")

    # ---- edge across all diffs at 30d ----
    print("\n=== MEAN 30-DAY EDGE (Markov - majority) BY diff ===")
    e = (res[res.horizon == 30].assign(edge=lambda d: d.markov - d.majority)
         .groupby("diff").edge.mean().round(4))
    print(e.to_string())

    # ---- stability: accuracy drop h1 -> h30 ----
    print("\n=== STABILITY: accuracy drop from 1d to 30d (diff=1.5) ===")
    stab = []
    for t in tickers:
        d = res[(res.ticker == t) & (res["diff"] == COMPARE_DIFF)].set_index("horizon")
        stab.append(dict(ticker=t, method="Markov",
                         h1=d.markov.get(1), h30=d.markov.get(30),
                         drop=d.markov.get(1) - d.markov.get(30)))
        for name in BASE:
            a1, a30 = eval_base(name, prices[t], COMPARE_DIFF, 1), eval_base(name, prices[t], COMPARE_DIFF, 30)
            stab.append(dict(ticker=t, method=name, h1=a1, h30=a30, drop=a1 - a30))
    stab = pd.DataFrame(stab)
    print(stab.groupby("method")[["h1", "h30", "drop"]].mean().round(4).to_string())

    # ---- method comparison averaged across tickers at 30d ----
    print("\n=== 30-DAY-AHEAD ACCURACY BY METHOD (mean across tickers, diff=1.5) ===")
    comp = {"Markov": h30.markov.mean(), "Majority": h30.majority.mean()}
    for name in BASE:
        comp[name] = np.nanmean([eval_base(name, prices[t], COMPARE_DIFF, 30) for t in tickers])
    for k, v in sorted(comp.items(), key=lambda x: -x[1]):
        print(f"  {k:14s}: {v:.4f}")

    # ---- directional skill: ignore 'stable', can it call up vs down? ----
    print("\n=== DIRECTIONAL SKILL at 30d (up vs down only, diff=1.5) ===")
    for t in tickers:
        st = price_to_states(prices[t], COMPARE_DIFF)
        n = int(len(st) * TRAIN_FRAC); tr, ev = st[:n], st[n:]
        yp, yt = markov_pn(tr, ev, 30)
        mask = yt != STATE_IDX["stable"]
        acc = (yp[mask] == yt[mask]).mean() if mask.sum() else np.nan
        upd = (yp[mask] == STATE_IDX["up"]).mean() if mask.sum() else np.nan
        print(f"  {t:5s}: non-stable days={mask.sum():4d}  acc_on_moves={acc:.3f}  frac_pred_up={upd:.2f}")

    # ---- save figures ----
    res.to_csv("markov_results.csv", index=False)

    # Fig A: accuracy vs horizon per diff (first 4 tickers)
    show = tickers[:4]
    fig, axes = plt.subplots(1, len(show), figsize=(5 * len(show), 4), sharey=True)
    for ax, t in zip(np.atleast_1d(axes), show):
        for c, diff in zip(plt.cm.viridis(np.linspace(0, 1, len(DIFFS))), DIFFS):
            s = res[(res.ticker == t) & (res["diff"] == diff)]
            ax.plot(s.horizon, s.markov, color=c, lw=1)
        ax.set_title(f"{t}: Markov acc vs horizon"); ax.set_xlabel("horizon (d)")
    axes[0].set_ylabel("accuracy")
    plt.tight_layout(); plt.savefig("fig_accuracy_vs_horizon.png", dpi=110); plt.close()

    # Fig B: Markov vs majority at 30d
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(tickers)); w = 0.35
    ax.bar(x - w/2, h30.set_index("ticker").reindex(tickers).markov, w, label="Markov 30d")
    ax.bar(x + w/2, h30.set_index("ticker").reindex(tickers).majority, w, label="Majority 30d")
    ax.set_xticks(x); ax.set_xticklabels(tickers); ax.set_ylabel("accuracy")
    ax.set_title("30-day-ahead: Markov vs majority-class baseline (diff=1.5)")
    ax.legend(); plt.tight_layout(); plt.savefig("fig_markov_vs_majority_30d.png", dpi=110); plt.close()

    print("\nSaved: markov_results.csv, fig_accuracy_vs_horizon.png, fig_markov_vs_majority_30d.png")


if __name__ == "__main__":
    main()
