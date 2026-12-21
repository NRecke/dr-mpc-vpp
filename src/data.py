"""Loading of the processed hourly price and weather data."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib


def load_dataframe(path):
    """
    Load a DataFrame from CSV at the given path.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df

def load_processed_data(processed_path: Path) -> dict[str, pd.DataFrame]:
    """
    Load, align, and preprocess price, solar, wind, and temperature data.
    
    Returns
    -------
    dict with keys: 'price', 'solar', 'wind', 'temperature'
    """
    # --- Load raw processed data ---
    price_df = load_dataframe(processed_path / "price_2022_2024_hourly.csv")
    solar_df = load_dataframe(processed_path / "irradiance_2022_2024_hourly_processed.csv")
    wind_df = load_dataframe(processed_path / "wind_10m_2022_2024_hourly_processed.csv")
    temp_df = load_dataframe(processed_path / "temperature_2022_2024_hourly_processed.csv")

    # --- Ensure common index ---
    common_index = (
        price_df.index
        .intersection(solar_df.index)
        .intersection(wind_df.index)
        .intersection(temp_df.index)
    )

    price_df = price_df.loc[common_index]
    solar_df = solar_df.loc[common_index]
    wind_df = wind_df.loc[common_index]
    temp_df = temp_df.loc[common_index]

    # --- Rename columns to consistent names ---
    rename_map = {
        "price_eur_per_mwh": "price",
        "irradiance W/m^2": "solar_irradiance",
        "10m_wind_speed (m/s)": "wind_speed",
        "2m_temperature (Celsius)": "temperature",
    }
    price_df.rename(columns={"price_eur_per_mwh": "price"}, inplace=True)
    solar_df.rename(columns={"irradiance W/m^2": "solar_irradiance"}, inplace=True)
    wind_df.rename(columns={"10m_wind_speed (m/s)": "wind_speed"}, inplace=True)
    temp_df.rename(columns={"2m_temperature (Celsius)": "temperature"}, inplace=True)

    # --- Compute clear-sky irradiance ---
    LAT = (60.03773 + 59.78773) / 2.0
    LON = (10.62109 + 10.87109) / 2.0
    ALTITUDE = 23  # meters; approx Oslo

    if solar_df.index.tz is None:
        solar_df.index = solar_df.index.tz_localize("UTC")
    else:
        solar_df.index = solar_df.index.tz_convert("UTC")


    times = solar_df.index
    location = pvlib.location.Location(LAT, LON, 'UTC', ALTITUDE)
    linke = pvlib.clearsky.lookup_linke_turbidity(times, LAT, LON)
    clearsky = location.get_clearsky(times, model="ineichen", linke_turbidity=linke)
    solar_df["clear_sky_irradiance"] = clearsky["ghi"]

    # --- Return dictionary ---
    return {
        "price": price_df,
        "solar": solar_df,
        "wind": wind_df,
        "temperature": temp_df,
    }

## --------------- Data Store ---------------#
class DataStore:
    def __init__(self, price_df, solar_df, wind_df, temp_df):
        """Merge dataframes on common index into one store."""
        self.df = self._merge(price_df, solar_df, wind_df, temp_df)

    def _merge(self, price_df, solar_df, wind_df, temp_df):

        for df in [price_df, solar_df, wind_df, temp_df]:
            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC")
            else:
                df.index = df.index.tz_convert("UTC")

        df = pd.concat(
            [price_df[["price"]],
             solar_df[["solar_irradiance", "clear_sky_irradiance"]],
             wind_df[["wind_speed"]],
             temp_df[["temperature"]]],
            axis=1
        )
        return df.sort_index()
    
    def compute_k_factor(self, clip: tuple = (0,1.2)):
        self.df["k_factor"] = (
            self.df["solar_irradiance"] / self.df["clear_sky_irradiance"]
        ).replace([np.inf, -np.inf], np.nan).clip(*clip)
        # force nights to 0 (where clear-sky = 0)
        self.df.loc[self.df["clear_sky_irradiance"] < 1e-6, "k_factor"] = 0.0

    def add_internal_gains(self, base: float = 0.2, peak: float = 0.5):
        """Add simple internal gains profile based on hour of day."""
        idx = self.df.index
        hour = idx.hour
        # Simple sinusoidal profile: low at night, peak during day
        gains = base + (peak - base) * np.maximum(0, np.sin(np.pi * (hour - 6) / 12))
        self.df["internal_gains"] = gains  # in kW
