"""Build the hourly price CSV in data/processed/ from ENTSO-E exports."""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = ROOT / "data" / "raw" / "prices"
OUTPUT = ROOT / "data" / "processed" / "price_2022_2024_hourly.csv"
EXPECTED_SHA256 = "7906a3831eb18da60a8dedcf9f22d09c0910cfbec0189da7ac2f54d855d695bd"

TIME_COL = "MTU (UTC)"
PRICE_COL = "Day-ahead Price (EUR/MWh)"


def read_export(file: Path) -> pd.DataFrame:
    df = pd.read_csv(file)
    missing = [c for c in (TIME_COL, PRICE_COL) if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: {file.name} has no column(s) {missing}. Expected an ENTSO-E 'Energy Prices' "
                 f"CSV export with time zone UTC (see README, section 'Data').")
    df['timestamp'] = pd.to_datetime(df[TIME_COL].str.split(' - ').str[0], format="%d/%m/%Y %H:%M:%S")
    df.set_index('timestamp', inplace=True)
    df_price = df[[PRICE_COL]].copy()
    df_price.rename(columns={PRICE_COL: 'price_eur_per_mwh'}, inplace=True)
    return df_price.dropna()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR),
                    help="folder with the ENTSO-E CSV exports (default: data/raw/prices)")
    ap.add_argument("--out", default=str(OUTPUT), help="output file (default: %(default)s)")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        sys.exit(f"ERROR: no CSV files found in {raw_dir}. Put the three ENTSO-E exports "
                 f"(NO1, 2022/2023/2024, UTC) there (see README, section 'Data').")
    print("Input files:")
    for f in files:
        print(f"  {f.name}")

    price_hourly = pd.concat([read_export(f) for f in files])
    price_hourly = price_hourly[~price_hourly.index.duplicated(keep="first")]
    price_hourly = price_hourly.sort_index()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    price_hourly.to_csv(out, index=True, lineterminator="\r\n")
    print(f"Wrote {out} ({len(price_hourly)} rows, {price_hourly.index.min()} to {price_hourly.index.max()} UTC)")

    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"SHA256 {sha}")
    if sha == EXPECTED_SHA256:
        print("OK: identical to the price data used for the paper.")
    else:
        print(f"WARNING: checksum differs from the paper data ({EXPECTED_SHA256}).\n"
              "Check that the exports cover 2022-2024, bidding zone NO1, time zone UTC. "
              "ENTSO-E may also have revised individual values since the paper data were downloaded.")
        sys.exit(2)


if __name__ == "__main__":
    main()
