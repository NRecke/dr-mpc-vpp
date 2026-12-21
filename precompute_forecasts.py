"""Precompute the TiRex forecasts read by run_experiments.py."""
import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd

from run_experiments import FORECAST_DIR, PERIODS, load_store
from src.controllers import PaperParams, build_vpp
from src.forecasting import make_paper_forecasters, precompute_forecasts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--period", nargs="+", choices=list(PERIODS), default=list(PERIODS))
    ap.add_argument("--steps", type=int, default=None,
                    help="only the first N hourly time stamps (default: full period, 720)")
    ap.add_argument("--out-dir", default=str(FORECAST_DIR), help="output folder (default: data/forecasts)")
    ap.add_argument("--overwrite", action="store_true", help="replace existing forecast files")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    targets = {period: out_dir / f"{period}.pkl" for period in args.period}
    existing = [str(t) for t in targets.values() if t.exists()]
    if existing and not args.overwrite:
        sys.exit("ERROR: forecast file(s) already exist (use --overwrite to replace them): " + ", ".join(existing))
    try:
        import tirex  # noqa: F401
    except ImportError as e:
        sys.exit(f"ERROR: TiRex is not available ({e}). Run: pip install -r requirements-forecasting.txt")

    params = PaperParams()
    forecasters = make_paper_forecasters(window_days=params.tirex_window_days, prediction_length=params.horizon_H)
    vpp = build_vpp(load_store(params), params, forecaster=forecasters)

    out_dir.mkdir(parents=True, exist_ok=True)
    for period, target in targets.items():
        start = pd.Timestamp(PERIODS[period])
        n_hours = args.steps if args.steps is not None else params.n_days * 24
        forecasts = precompute_forecasts(vpp, start, start + pd.Timedelta(hours=n_hours))
        with open(target, "wb") as f:
            pickle.dump(forecasts, f)
        print(f"saved {target} ({len(forecasts)} time stamps)")


if __name__ == "__main__":
    main()
