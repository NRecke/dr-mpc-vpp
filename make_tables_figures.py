"""Tables 1-2 and Figures 4-5 of the paper from a results directory."""
import argparse
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.controllers import PaperParams
from src.simulation import cumulative_revenue

ROOT = Path(__file__).resolve().parent
PRICE_CSV = ROOT / "data" / "processed" / "price_2022_2024_hourly.csv"
PERIODS = {"2024-04-15": ("Table 1", "Fig. 4", "spring, 15 Apr-15 May 2024"),
           "2024-10-01": ("Table 2", "Fig. 5", "autumn, 1-31 Oct 2024")}
REGIMES = ["full", "price_only"]
# key order determines the plot order of the published figures
FILES = {"epsilon_0.25": "wdro_results_epsilon_0.25.pkl",
         "epsilon_0.5": "wdro_results_epsilon_0.5.pkl",
         "epsilon_1": "wdro_results_epsilon_1.pkl",
         "epsilon_2": "wdro_results_epsilon_2.pkl",
         "forecast_mpc": "forecast_mpc_results.pkl",
         "mpc": "mpc_results.pkl"}
LABELS = {"mpc": r"PF-MPC",
          "forecast_mpc": r"FC-MPC",
          "epsilon_0.25": r"DR-MPC ($\varepsilon = 0.25$)",
          "epsilon_0.5": r"DR-MPC ($\varepsilon = 0.5$)",
          "epsilon_1": r"DR-MPC ($\varepsilon = 1$)",
          "epsilon_2": r"DR-MPC ($\varepsilon = 2$)"}
TABLE_ORDER = ["mpc", "forecast_mpc", "epsilon_0.25", "epsilon_0.5", "epsilon_1", "epsilon_2"]


def load_runs(results_dir: Path, regime: str, period: str) -> dict:
    runs = {}
    for key, fname in FILES.items():
        f = results_dir / regime / period / fname
        if f.exists():
            with open(f, "rb") as fh:
                runs[key] = pickle.load(fh)
    return runs


class PriceDataMissing(FileNotFoundError):
    pass


PRICE_MISSING_MSG = (
    "Realized day-ahead prices not found: data/processed/price_2022_2024_hourly.csv\n"
    "The ENTSO-E price data are not distributed with this repository. Export them from the\n"
    "ENTSO-E Transparency Platform and run 'python prepare_price_data.py' as described in\n"
    "README.md, section 'Data'.")


def realized_prices(times: pd.DatetimeIndex) -> pd.Series:
    if not PRICE_CSV.exists():
        raise PriceDataMissing(PRICE_MISSING_MSG)
    df = pd.read_csv(PRICE_CSV, index_col=0, parse_dates=True)
    df.index = df.index.tz_localize("UTC")
    return df["price_eur_per_mwh"].loc[times].rename("price")


def evaluate(results_dir: Path, period: str, params: PaperParams):
    """Cumulative revenues {regime: {key: array}} and the realized prices for one period."""
    full = load_runs(results_dir, "full", period)
    ref = full.get("mpc") or next(iter(full.values()), None)
    if ref is None:
        po = load_runs(results_dir, "price_only", period)
        ref = po.get("mpc") or next(iter(po.values()), None)
    if ref is None:
        return None, None
    # time stamps of the PF run, interpreted as UTC
    times = pd.to_datetime(ref["time"]).tz_localize("UTC")
    prices = realized_prices(times)
    cum = {}
    for regime in REGIMES:
        cum[regime] = {k: cumulative_revenue(r, prices, params.beta_sell, params.delta_spread)
                       for k, r in load_runs(results_dir, regime, period).items()}
    return cum, prices


def make_table(cum: dict) -> pd.DataFrame:
    rows = []
    for key in TABLE_ORDER:
        row = {"controller": LABELS[key]}
        for regime in REGIMES:
            c = cum.get(regime, {})
            rev = c[key][-2] if key in c else np.nan          # paper: last step excluded
            base = c["forecast_mpc"][-2] if "forecast_mpc" in c else np.nan
            delta = np.nan if key == "mpc" else (rev - base) / abs(base) * 100
            row[f"{regime}_rev_EUR"] = rev
            row[f"{regime}_delta_pct"] = delta
        rows.append(row)
    return pd.DataFrame(rows)


def print_table(name: str, title: str, tab: pd.DataFrame):
    print(f"\n{name}: cumulative revenue ({title}), relative to FC-MPC")
    print(f"{'':22s} {'full Rev [EUR]':>15s} {'d [%]':>8s} {'price-only Rev':>15s} {'d [%]':>8s}")
    for _, r in tab.iterrows():
        def f(v, fmt):
            return ("-" if pd.isna(v) else format(v, fmt)).rjust(int(fmt.strip("+").split(".")[0]))
        print(f"{r['controller'].replace('$', '').replace(chr(92) + 'varepsilon', 'eps'):22s} "
              f"{f(r['full_rev_EUR'], '15.0f')} {f(r['full_delta_pct'], '+8.2f')} "
              f"{f(r['price_only_rev_EUR'], '15.0f')} {f(r['price_only_delta_pct'], '+8.2f')}")


def make_figure(cum: dict, prices: pd.Series, params: PaperParams, path: Path):
    """Prices and cumulative revenue (Figs. 4/5)."""
    plt.close()
    mpl.rcParams.update(mpl.rcParamsDefault)
    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 12,
        "axes.labelsize": 18,
        "xtick.labelsize": 14,
        "ytick.labelsize": 18,
        "legend.fontsize": 15,
        "lines.linewidth": 1.5
    })
    buy = prices * (1 + params.delta_spread)
    sell = params.beta_sell * prices

    plt.figure(figsize=(12, 10))
    plt.subplot(2, 1, 1)
    plt.plot(prices.index, prices.values, label="Market Price", color="black")
    plt.plot(prices.index, buy.values, linestyle="--", label="Buy Price", color="tab:blue")
    plt.plot(prices.index, sell.values, linestyle=":", label="Sell Price", color="tab:orange")
    plt.legend(loc="upper left")
    plt.grid(True)
    plt.ylabel('Price [EUR/MWh]')

    plt.subplot(2, 1, 2)
    for key, c in cum.get("full", {}).items():
        plt.plot(prices.index, c, label=LABELS.get(key))
    for key, c in cum.get("price_only", {}).items():
        if key == "mpc":
            continue
        plt.plot(prices.index, c, linestyle="--", label=LABELS.get(key) + " (price-only)")
    plt.ylabel('Cumulative Revenue [EUR]')
    plt.grid(True)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.gcf().autofmt_xdate()
    plt.savefig(path, bbox_inches='tight', dpi=600)
    plt.close()


def compare(dir_a: Path, dir_b: Path, tol: float, params: PaperParams) -> bool:
    print(f"\nComparing {dir_a}  vs  {dir_b}  (tolerance {tol:g} absolute)")
    ok = True
    n_files = 0
    same_length = True
    for regime in REGIMES:
        for period in PERIODS:
            a, b = load_runs(dir_a, regime, period), load_runs(dir_b, regime, period)
            for key in FILES:
                if key not in a or key not in b:
                    if key in a or key in b:
                        print(f"  {regime}/{period}/{FILES[key]}: only in {'A' if key in a else 'B'}")
                    continue
                n_files += 1
                ra, rb = a[key], b[key]
                n = min(len(ra["time"]), len(rb["time"]))
                msgs = []
                if len(ra["time"]) != len(rb["time"]):
                    msgs.append(f"length {len(ra['time'])} vs {len(rb['time'])} (compared first {n})")
                    same_length = False
                for k in sorted(set(ra) ^ set(rb)):
                    if k != "status":
                        print(f"  {regime}/{period}/{FILES[key]}: key '{k}' only in {'A' if k in ra else 'B'} (not compared)")
                for k in sorted(set(ra) & set(rb)):
                    if k in ("status",):
                        continue
                    if k == "time":
                        if not np.array_equal(pd.to_datetime(ra[k][:n]), pd.to_datetime(rb[k][:n])):
                            msgs.append("time stamps differ"); ok = False
                        continue
                    d = np.max(np.abs(np.asarray(ra[k][:n], float) - np.asarray(rb[k][:n], float)))
                    if d > tol:
                        msgs.append(f"{k}: max|diff| = {d:.3g}"); ok = False
                print(f"  {regime}/{period}/{FILES[key]}: " + ("OK" if not msgs else "; ".join(msgs)))
    compare_tables = same_length and PRICE_CSV.exists()
    if not same_length:
        print("  tables not compared: runs of different length (partial runs)")
    elif not PRICE_CSV.exists():
        print(f"  tables not compared: {PRICE_CSV.name} not found (see README, section 'Data')")
    for period, (tname, _, title) in (PERIODS.items() if compare_tables else []):
        ca, _ = evaluate(dir_a, period, params)
        cb, _ = evaluate(dir_b, period, params)
        if ca is None or cb is None:
            continue
        ta, tb = make_table(ca), make_table(cb)
        cols = [c for c in ta.columns if c != "controller"]
        diff = (ta[cols] - tb[cols]).abs().max().max()
        print(f"  {tname}: max |difference| of table entries = {diff:.3g}")
        if diff > tol:
            ok = False
            print((pd.concat([ta["controller"], ta[cols] - tb[cols]], axis=1)).to_string(index=False))
    if n_files == 0:
        sys.exit("ERROR: no matching result files in the two directories.")
    print(f"\n{n_files} file pair(s) compared -> {'ALL WITHIN TOLERANCE' if ok else 'DIFFERENCES FOUND'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("--out", default=None, help="output directory (default: results/tables_figures/<name of results_dir>)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--compare", metavar="OTHER_DIR", default=None, help="compare results_dir with OTHER_DIR number by number")
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    params = PaperParams()
    rdir = Path(args.results_dir)
    rdir = rdir if rdir.is_absolute() else ROOT / rdir
    if not rdir.is_dir():
        sys.exit(f"ERROR: results directory not found: {args.results_dir} (create it with run_experiments.py)")
    if args.compare:
        other = Path(args.compare)
        ok = compare(rdir, other if other.is_absolute() else ROOT / other, args.tol, params)
        sys.exit(0 if ok else 1)

    out = Path(args.out) if args.out else ROOT / "results" / "tables_figures" / rdir.name
    out = out if out.is_absolute() else ROOT / out
    if not PRICE_CSV.exists():
        sys.exit("ERROR: " + PRICE_MISSING_MSG)
    out.mkdir(parents=True, exist_ok=True)
    for period, (tname, fname, title) in PERIODS.items():
        cum, prices = evaluate(rdir, period, params)
        if cum is None:
            print(f"\n{tname}: no results for {period}")
            continue
        tab = make_table(cum)
        tab.to_csv(out / f"{tname.lower().replace(' ', '')}_{period}.csv", index=False)
        print_table(tname, title, tab)
        if not args.no_figures:
            fig_path = out / f"{fname.lower().replace('. ', '').replace(' ', '')}_{period}.png"
            make_figure(cum, prices, params, fig_path)
            print(f"  figure: {fig_path}")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
