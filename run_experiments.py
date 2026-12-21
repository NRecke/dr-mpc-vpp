"""Run the closed-loop MPC experiments of the paper."""
import argparse
import itertools
import pickle
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.controllers import MPCController, PaperParams, SolverError, build_vpp, check_mosek
from src.data import DataStore, load_processed_data
from src.simulation import run_mpc

ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"
FORECAST_DIR = ROOT / "data" / "forecasts"
PAPER_RESULTS = ROOT / "results" / "paper"
FAILURE_LOG = ROOT / "results" / "logs" / "failures.log"

PERIODS = {"2024-04-15": "2024-04-15 00:00",   # spring, Tab. 1 / Fig. 4
           "2024-10-01": "2024-10-01 00:00"}   # autumn, Tab. 2 / Fig. 5
REGIMES = {"full": False, "price_only": True}  # value = price_only flag
PAPER_EPS = [0.25, 0.5, 1.0, 2.0]


def log_failure(run: str, out: Path, step, status, message: str):
    """Append one line per failed run to results/logs/failures.log."""
    FAILURE_LOG.parent.mkdir(parents=True, exist_ok=True)
    msg = " ".join(str(message).split())
    with open(FAILURE_LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}\trun={run}\tout={out}\tstep={step}\t"
                f"status={status}\terror={msg}\n")


def result_filename(mode: str, eps: float) -> str:
    if mode == "pf":
        return "mpc_results.pkl"
    if mode == "fc":
        return "forecast_mpc_results.pkl"
    return f"wdro_results_epsilon_{eps:g}.pkl"


# input files (not part of the repository) -> script that creates them
PROCESSED_FILES = {"price_2022_2024_hourly.csv": "prepare_price_data.py",
                   "irradiance_2022_2024_hourly_processed.csv": "prepare_weather_data.py",
                   "temperature_2022_2024_hourly_processed.csv": "prepare_weather_data.py",
                   "wind_10m_2022_2024_hourly_processed.csv": "prepare_weather_data.py"}


def check_files(files: dict):
    """Stop with a clear message if an input file is missing. `files`: path -> script that creates it."""
    missing = [f"  {path.relative_to(ROOT).as_posix()}  (create with: python {script})"
               for path, script in files.items() if not path.exists()]
    if missing:
        sys.exit("ERROR: input data not found:\n" + "\n".join(missing) +
                 "\nThe data are not part of this repository, see README.md, section 'Data'.")


def load_store(params: PaperParams) -> DataStore:
    check_files({PROCESSED_DIR / name: script for name, script in PROCESSED_FILES.items()})
    data = load_processed_data(PROCESSED_DIR)
    store = DataStore(data['price'], data['solar'], data['wind'], data['temperature'])
    store.compute_k_factor()
    store.add_internal_gains(base=params.internal_gains_base_kW, peak=params.internal_gains_peak_kW)
    return store


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--period", nargs="+", choices=list(PERIODS), default=list(PERIODS))
    ap.add_argument("--regime", nargs="+", choices=list(REGIMES), default=list(REGIMES))
    ap.add_argument("--mode", nargs="+", choices=["pf", "fc", "dr"], default=["dr"])
    ap.add_argument("--eps", nargs="+", type=float, default=PAPER_EPS, help="Wasserstein radii [EUR/MWh] for mode dr")
    ap.add_argument("--all-paper", action="store_true", help="the 24 runs of Tables 1-2 (ignores --period/--regime/--mode/--eps)")
    ap.add_argument("--steps", type=int, default=None,
                    help="only simulate the first N hourly steps (default: full period, 720 steps)")
    ap.add_argument("--plant-step", action="store_true",
                    help="optional plant step with realized weather (not the paper mode, see src/simulation.py)")
    ap.add_argument("--out", required=True, help="output root directory")
    args = ap.parse_args()

    out = Path(args.out)
    out = (out if out.is_absolute() else ROOT / out).resolve()
    if out == PAPER_RESULTS.resolve() or PAPER_RESULTS.resolve() in out.parents:
        sys.exit(f"Refusing to write into {PAPER_RESULTS} (reserved for reference results).")

    if args.all_paper:
        periods, regimes = list(PERIODS), list(REGIMES)
        runs = [("pf", None), ("fc", None)] + [("dr", e) for e in PAPER_EPS]
    else:
        periods, regimes = args.period, args.regime
        runs = [(m, None) for m in args.mode if m != "dr"] + \
               ([("dr", e) for e in args.eps] if "dr" in args.mode else [])
    jobs = list(itertools.product(periods, regimes, runs))

    needed = {PROCESSED_DIR / name: script for name, script in PROCESSED_FILES.items()}
    if any(mode != "pf" for mode, _ in runs):
        needed.update({FORECAST_DIR / f"{period}.pkl": "precompute_forecasts.py" for period in periods})
    check_files(needed)

    try:
        check_mosek()
    except SolverError as e:
        sys.exit(f"ERROR: {e}")

    params = PaperParams()
    store = load_store(params)
    vpp = build_vpp(store, params)

    print(f"{len(jobs)} run(s) -> {out}" + ("  [plant step with realized weather]" if args.plant_step else ""))
    failed = []
    for period, regime, (mode, eps) in jobs:
        start = PERIODS[period]
        n_hours = args.steps if args.steps is not None else params.n_days * 24
        end = (pd.Timestamp(start) + pd.Timedelta(hours=n_hours)).strftime("%Y-%m-%d %H:%M")
        ctrl = MPCController(vpp, mode=mode, eps=eps if eps is not None else 0.0,
                             price_only=REGIMES[regime],
                             forecast_file=FORECAST_DIR / f"{period}.pkl", params=params)
        target = out / regime / period / result_filename(mode, eps if eps is not None else 0.0)
        run_name = f"{period} | {regime} | {mode}{'' if eps is None else f' eps={eps:g}'}"
        print(f"\n[{run_name}] {start} -> {end}", flush=True)
        t0 = time.time()
        try:
            res = run_mpc(ctrl, start, end, soc_init=params.soc_init, x_init=np.array(params.x_init_C),
                          plant_step=args.plant_step)
        except Exception as e:
            # the affected run is aborted (nothing saved), the remaining runs continue
            if isinstance(e, SolverError) and e.start_time is not None:
                step = int((pd.Timestamp(e.start_time) - pd.Timestamp(start)) / pd.Timedelta(hours=params.tau_hours))
            else:
                step = "?"
            status = getattr(e, "status", None) or type(e).__name__
            print(f"  FAILED at step {step} (status {status}): {e}", flush=True)
            traceback.print_exc()
            log_failure(run_name, out, step, status, e)
            failed.append(run_name)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            pickle.dump(res, f)
        statuses = {str(k): int(v) for k, v in zip(*np.unique(res["status"], return_counts=True))}
        n_fallback = int(sum(str(st).startswith("fallback") for st in res["status"]))
        print(f"  saved {target.relative_to(ROOT) if ROOT in target.parents else target}  "
              f"({time.time() - t0:.0f} s, solver status: {statuses})", flush=True)
        if "metrics" in res:
            print(f"  metrics: {res['metrics']}", flush=True)
        print(f"  fallback steps: {n_fallback}" + ("" if n_fallback == 0 else "  (WARNING: MOSEK failed in these steps)"),
              flush=True)

    print(f"\nfinished: {len(jobs) - len(failed)} of {len(jobs)} run(s) saved")
    if failed:
        print(f"{len(failed)} failed run(s), see {FAILURE_LOG}:")
        for r in failed:
            print(f"  {r}")
        sys.exit(1)


if __name__ == "__main__":
    main()
