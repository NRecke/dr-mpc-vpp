"""Build the hourly weather CSVs in data/processed/ from ERA5 files."""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = ROOT / "data" / "raw" / "era5"
DEFAULT_OUT_DIR = ROOT / "data" / "processed"

YEARS = ["2022", "2023", "2024"]
AREA = [60.03773, 10.62109, 59.78773, 10.87109]  # N, W, S, E (Oslo)
DATASET = "reanalysis-era5-single-levels"
# file name pattern -> CDS variables
DOWNLOADS = {
    "solar_irradiance_era5_oslo_{year}.nc": ["surface_solar_radiation_downwards"],
    "temperature_era5_oslo_{year}.nc": ["2m_temperature"],
    "wind_10m_era5_oslo_{year}.nc": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
}

EXPECTED_SHA256 = {
    "irradiance_2022_2024_hourly_processed.csv":
        "90b08e02369650050dcd8ad95df718b248b5391f48c273bc118c189abf96a819",
    "temperature_2022_2024_hourly_processed.csv":
        "821605cb7cf5d7460c774803fc4182621544695c6ea13bfe3c906ed57a86ffa1",
    "wind_10m_2022_2024_hourly_processed.csv":
        "d15b87cfb44da00640fd601927cb922801a867f8a31ba9442d9d3384dce04945",
}


def download(raw_dir: Path):
    try:
        import cdsapi
    except ImportError:
        sys.exit("ERROR: --download needs the package cdsapi (pip install -r requirements.txt).")
    raw_dir.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    for pattern, variables in DOWNLOADS.items():
        for year in YEARS:
            target = raw_dir / pattern.format(year=year)
            if target.exists():
                print(f"exists, skipped: {target.name}")
                continue
            tmp = target.with_suffix(".part")   # so that an aborted download is not taken as complete
            client.retrieve(DATASET, {
                "product_type": "reanalysis",
                "format": "netcdf",
                "variable": variables,
                "year": [year],
                "month": [f"{i:02d}" for i in range(1, 13)],
                "day": [f"{i:02d}" for i in range(1, 32)],
                "time": [f"{h:02d}:00" for h in range(24)],
                "area": AREA,
            }, str(tmp))
            tmp.replace(target)


def irradiance(ds: xr.Dataset) -> pd.DataFrame:
    ssrd = ds["ssrd"]
    ssrd.name = "irradiance W/m^2"
    return (ssrd / 3600).to_dataframe()


def temperature(ds: xr.Dataset) -> pd.DataFrame:
    temp = ds["t2m"]
    temp.name = "2m_temperature (Celsius)"
    return (temp - 273.15).to_dataframe()


def wind(ds: xr.Dataset) -> pd.DataFrame:
    u, v = ds["u10"], ds["v10"]
    speed = (u**2 + v**2)**0.5
    u.name, v.name, speed.name = "u10 (m/s)", "v10 (m/s)", "10m_wind_speed (m/s)"
    return xr.merge([u, v, speed], compat="no_conflicts").to_dataframe()


# key in the file name -> (conversion, columns, output file)
QUANTITIES = {
    "irradiance": (irradiance, ["irradiance W/m^2"], "irradiance_2022_2024_hourly_processed.csv"),
    "temperature": (temperature, ["2m_temperature (Celsius)"], "temperature_2022_2024_hourly_processed.csv"),
    "wind": (wind, ["u10 (m/s)", "v10 (m/s)", "10m_wind_speed (m/s)"], "wind_10m_2022_2024_hourly_processed.csv"),
}


def process(files: list, convert, columns: list) -> pd.DataFrame:
    parts = []
    for file in files:
        print(f"  {file.name}")
        with xr.open_dataset(file) as ds:
            df = convert(ds).reset_index().dropna()
        df["time"] = pd.to_datetime(df["valid_time"])
        df = df.set_index("time")[columns]
        parts.append(df[~df.index.duplicated(keep="first")])   # first grid point
    df = pd.concat(parts)
    return df[~df.index.duplicated(keep="first")].sort_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download the ERA5 files to --raw-dir first")
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR), help="folder with the ERA5 files (default: data/raw/era5)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="output folder (default: data/processed)")
    args = ap.parse_args()

    raw_dir, out_dir = Path(args.raw_dir), Path(args.out_dir)
    if args.download:
        download(raw_dir)

    inputs = {}
    for key in QUANTITIES:
        inputs[key] = sorted((f for f in raw_dir.rglob("*.nc") if key in f.name), key=lambda f: f.name)
        if len(inputs[key]) != len(YEARS):
            sys.exit(f"ERROR: expected {len(YEARS)} files *{key}*.nc (one per year 2022-2024) in {raw_dir}, "
                     f"found {len(inputs[key])}. Use --download or see README, section 'Data'.")

    out_dir.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for key, (convert, columns, name) in QUANTITIES.items():
        print(f"{key}:")
        df = process(inputs[key], convert, columns)
        out = out_dir / name
        df.to_csv(out, index=True, lineterminator="\r\n")
        ok = hashlib.sha256(out.read_bytes()).hexdigest() == EXPECTED_SHA256[name]
        all_ok &= ok
        print(f"  -> {name} ({len(df)} rows, {df.index.min()} to {df.index.max()} UTC), "
              f"SHA256 {'OK' if ok else 'differs from the paper data'}")
    if not all_ok:
        print("WARNING: at least one checksum differs from the data used for the paper. Small differences "
              "can come from a new ERA5 download or other package versions.")
        sys.exit(2)


if __name__ == "__main__":
    main()
