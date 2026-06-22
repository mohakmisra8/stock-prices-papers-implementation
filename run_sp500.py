"""Run the Markov-chain predictor across the full S&P 500 and rank recommendations.

Outputs:
  sp500_results.csv            per-stock metrics + 1-month recommendation
  sp500_recommendations.csv    top picks
  fig_sp500_acc_hist.png       Markov vs majority accuracy distribution (1-month)
  fig_sp500_acc_vs_horizon.png mean accuracy vs horizon across all names
  fig_sp500_top_picks.png      top recommended stocks by Markov up-tilt score

Method notes
------------
Faithful to Wang (2023) Markov method (3 states, transition matrix, P^N for N-day
forecast) with ONE principled change for cross-sectional fairness: the state
threshold is a PERCENTAGE daily return (+/-1%) instead of an absolute price move,
so a $30 stock and a $500 stock are treated comparably.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yfinance as yf

STATES = ["up", "stable", "down"]
UP, STABLE, DOWN = 0, 1, 2
DIFF_PCT = 1.0          # +/-1% daily return defines up/down
HORIZON_1M = 21         # ~1 trading month
HORIZONS = list(range(1, 22))
TRAIN_FRAC = 0.7
PERIOD = "5y"
MIN_DAYS = 400


def sp500_tickers():
    import io, requests
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                             "AppleWebKit/537.36 (KHTML, like Gecko) "
                             "Chrome/124.0 Safari/537.36"}
    html = requests.get(url, headers=headers, timeout=30).text
    tbl = pd.read_html(io.StringIO(html))[0]
    syms = tbl["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
    return sorted(set(syms))


def download_closes(tickers, chunk=60):
    frames = []
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        try:
            df = yf.download(part, period=PERIOD, interval="1d",
                             auto_adjust=True, progress=False, threads=True)
            close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]]
            if not isinstance(df.columns, pd.MultiIndex):
                close.columns = part[:1]
            frames.append(close)
            print(f"  chunk {i//chunk+1}: {part[0]}..{part[-1]} -> {close.shape[1]} cols")
        except Exception as e:
            print(f"  chunk {i//chunk+1} failed: {e}")
    out = pd.concat(frames, axis=1)
    return out.loc[:, ~out.columns.duplicated()]


def returns_to_states(close, diff_pct=DIFF_PCT):
    px = close.values.astype(float)
    ret = (px[1:] - px[:-1]) / px[:-1] * 100.0
    st = np.full(ret.shape, STABLE, int)
    st[ret >= diff_pct] = UP
    st[ret <= -diff_pct] = DOWN
    return st


def transition_matrix(states, step=1):
    M = np.zeros((3, 3))
    for a, b in zip(states[:-step], states[step:]):
        M[a, b] += 1
    r = M.sum(1, keepdims=True); r[r == 0] = 1
    return M / r


def majority(ev, h):
    yt = ev[h:]
    if not len(yt):
        return np.nan
    _, c = np.unique(yt, return_counts=True)
    return c.max() / c.sum()


def analyze_one(ticker, close):
    close = close.dropna()
    if len(close) < MIN_DAYS:
        return None, None
    st = returns_to_states(close)
    n = int(len(st) * TRAIN_FRAC)
    tr, ev = st[:n], st[n:]
    if len(ev) <= HORIZON_1M:
        return None, None

    # out-of-sample accuracy curve
    P_tr = transition_matrix(tr, 1)
    acc_curve = {}
    for h in HORIZONS:
        if len(ev) <= h:
            continue
        pred = np.linalg.matrix_power(P_tr, h).argmax(1)
        yp, yt = pred[ev[:-h]], ev[h:]
        acc_curve[h] = (yp == yt).mean()

    acc_1m = acc_curve.get(HORIZON_1M, np.nan)
    maj_1m = majority(ev, HORIZON_1M)

    # full-sample forward-looking recommendation
    P_full = transition_matrix(st, 1)
    PN = np.linalg.matrix_power(P_full, HORIZON_1M)
    cur = int(st[-1])
    probs = PN[cur]
    pred_state = int(probs.argmax())
    score = probs[UP] - probs[DOWN]          # directional up-tilt over ~1 month

    row = dict(
        ticker=ticker, n_days=len(close),
        last_price=float(close.iloc[-1]),
        acc_1m=acc_1m, majority_1m=maj_1m, edge=acc_1m - maj_1m,
        cur_state=STATES[cur], pred_state_1m=STATES[pred_state],
        prob_up=probs[UP], prob_stable=probs[STABLE], prob_down=probs[DOWN],
        score=score,
        up_rate=float((st == UP).mean()), down_rate=float((st == DOWN).mean()),
    )
    return row, acc_curve


def main():
    print("Fetching S&P 500 constituents...")
    tickers = sp500_tickers()
    print(f"  {len(tickers)} tickers")
    print("Downloading prices (this is the slow part)...")
    closes = download_closes(tickers)
    print(f"Downloaded matrix: {closes.shape}")

    rows, curves = [], {}
    for t in closes.columns:
        try:
            row, curve = analyze_one(t, closes[t])
            if row:
                rows.append(row); curves[t] = curve
        except Exception as e:
            print("  skip", t, e)
    res = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    res.to_csv("sp500_results.csv", index=False)
    print(f"\nAnalysed {len(res)} stocks with sufficient data.")

    # ---------- recommendations ----------
    recs = res[res.pred_state_1m == "up"].sort_values("score", ascending=False)
    if len(recs) < 15:   # model collapsed to stable for most -> rank by up-tilt anyway
        recs = res.sort_values("score", ascending=False)
    top = recs.head(20).copy()
    top.to_csv("sp500_recommendations.csv", index=False)

    print("\n================ TOP 20 RECOMMENDED (1-month up-tilt) ================")
    cols = ["ticker", "last_price", "score", "prob_up", "prob_down",
            "pred_state_1m", "acc_1m", "majority_1m", "edge"]
    print(top[cols].round(4).to_string(index=False))

    print("\n=== AGGREGATE SANITY ===")
    print(f"Mean 1-month Markov accuracy : {res.acc_1m.mean():.4f}")
    print(f"Mean 1-month majority acc    : {res.majority_1m.mean():.4f}")
    print(f"Mean edge over baseline      : {res.edge.mean():+.4f}")
    print(f"% stocks with positive edge  : {(res.edge > 0).mean()*100:.1f}%")
    print(f"% predicted 'up' for 1 month : {(res.pred_state_1m=='up').mean()*100:.1f}%")
    print(f"% predicted 'stable'         : {(res.pred_state_1m=='stable').mean()*100:.1f}%")
    print(f"% predicted 'down'           : {(res.pred_state_1m=='down').mean()*100:.1f}%")

    # ---------- figures ----------
    # 1) accuracy distribution: Markov vs majority at 1 month
    plt.figure(figsize=(9, 5))
    plt.hist(res.acc_1m.dropna(), bins=30, alpha=0.6, label="Markov 1-month")
    plt.hist(res.majority_1m.dropna(), bins=30, alpha=0.6, label="Majority baseline")
    plt.axvline(res.acc_1m.mean(), color="C0", ls="--")
    plt.axvline(res.majority_1m.mean(), color="C1", ls="--")
    plt.title("S&P 500: 1-month-ahead accuracy distribution")
    plt.xlabel("accuracy"); plt.ylabel("# stocks"); plt.legend()
    plt.tight_layout(); plt.savefig("fig_sp500_acc_hist.png", dpi=120); plt.close()

    # 2) mean accuracy vs horizon across all names
    cur_df = pd.DataFrame(curves).T  # index ticker, cols horizon
    mean_curve = cur_df.mean(axis=0)
    plt.figure(figsize=(9, 5))
    plt.plot(mean_curve.index, mean_curve.values, marker="o")
    plt.title("S&P 500: mean Markov accuracy vs forecast horizon")
    plt.xlabel("horizon (trading days)"); plt.ylabel("mean accuracy")
    plt.tight_layout(); plt.savefig("fig_sp500_acc_vs_horizon.png", dpi=120); plt.close()

    # 3) top picks bar
    plt.figure(figsize=(11, 5))
    tp = top.head(20)
    plt.bar(tp.ticker, tp.score, color="seagreen")
    plt.title("Top 20 S&P 500 picks by 1-month Markov up-tilt (P(up)-P(down))")
    plt.ylabel("up-tilt score"); plt.xticks(rotation=45, ha="right")
    plt.tight_layout(); plt.savefig("fig_sp500_top_picks.png", dpi=120); plt.close()

    # 4) edge distribution
    plt.figure(figsize=(9, 5))
    plt.hist(res.edge.dropna(), bins=40, color="slateblue", alpha=0.8)
    plt.axvline(0, color="k", ls="--")
    plt.axvline(res.edge.mean(), color="red", ls="--", label=f"mean={res.edge.mean():+.3f}")
    plt.title("S&P 500: Markov edge over majority baseline (1-month)")
    plt.xlabel("accuracy edge (Markov - majority)"); plt.ylabel("# stocks"); plt.legend()
    plt.tight_layout(); plt.savefig("fig_sp500_edge_hist.png", dpi=120); plt.close()

    print("\nSaved CSVs and figures.")


if __name__ == "__main__":
    main()
