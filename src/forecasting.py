"""TiRex probabilistic forecaster (paper Sec. 3)."""
from typing import List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm


## --------------- TiRex Forecaster ---------------
class TiRexForecaster:
    def __init__(self, target: str, feature_cols: Optional[List[str]] = None,
                 transform: str = "identity", window_days: int = 7, 
                 prediction_length: int = 24, device: str = "cuda"):
        """
        Pretrained TiRex forecaster wrapper.

        Parameters
        ----------
        target : str
            Column in df to forecast.
        feature_cols : list, optional
            Not yet supported (kept for API consistency).
        transform : str
            Transformation: "identity", "log", or "sqrt".
        window_days : int
            Context window size in days.
        prediction_length : int
            Forecast horizon in hours.
        device : str
            "cuda" or "cpu".
        """
        self.target = target
        self.feature_cols = feature_cols or []
        self.transform = transform
        self.window_days = window_days
        self.prediction_length = prediction_length
        self.device = device

        # TiRex is loaded lazily on the first forecast call (see `model`), so that
        # runs with precomputed forecasts work without torch/tirex installed.
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from tirex import load_model  # requires requirements-forecasting.txt
            self._model = load_model("NX-AI/TiRex")
        return self._model

    # ---- transformations ----
    def _transform(self, series: pd.Series) -> pd.Series:
        if self.transform == "log":
            return np.log1p(series)
        elif self.transform == "sqrt":
            return np.sqrt(series.clip(lower=0))
        return series

    def _inverse_transform(self, series: np.ndarray) -> np.ndarray:
        if self.transform == "log":
            return np.expm1(series)
        elif self.transform == "sqrt":
            return np.square(series)
        return series

    def forecast(self, df: pd.DataFrame, start_time: str, horizon: Optional[int] = None):
        """
        Produce TiRex forecast using last window_days of context before start_time.
        Returns median + 10%/90% quantile bounds.
        """
        start_time = pd.to_datetime(start_time)
        if df.index.tz is not None:
            if start_time.tzinfo is None:
                start_time = start_time.tz_localize(df.index.tz)
            else:
                start_time = start_time.tz_convert(df.index.tz)

        if horizon is None:
            horizon = self.prediction_length

        # Context window
        ctx_start = start_time - pd.Timedelta(days=self.window_days)
        past_window = df[self.target].loc[ctx_start:start_time].dropna()
        ctx = self._transform(past_window).values

        # Forecast
        quantiles, mean = self.model.forecast(
            context=ctx, prediction_length=horizon, output_type="torch"
        )
        q = quantiles[0]

        # Fix 2: forecast_index ab start_time + 1h
        forecast_index = pd.date_range(
            start=start_time + pd.Timedelta(hours=1),
            periods=horizon, freq="h", tz=df.index.tz
        )

        forecast_median = pd.Series(self._inverse_transform(q[:, 4].numpy()), index=forecast_index)
        forecast_lower = pd.Series(self._inverse_transform(q[:, 2].numpy()), index=forecast_index)
        forecast_upper = pd.Series(self._inverse_transform(q[:, 6].numpy()), index=forecast_index)

        # Build one DataFrame with all quantiles + mean
        quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        forecast_df = pd.DataFrame(
            self._inverse_transform(q.numpy()),
            index=forecast_index,
            columns=[f"q{int(lvl*100):02d}" for lvl in quantile_levels]
        )

        return {
            "forecast": forecast_median,
            "lower": forecast_lower,
            "upper": forecast_upper,
            "mean": mean,
            "quantiles": forecast_df
        }
    


def make_paper_forecasters(window_days: int = 10, prediction_length: int = 24) -> list:
    """The four forecasters of the paper, in the order expected by
    VirtualPowerPlant.prepare_data: price, temperature, clear-sky index, wind speed."""
    return [TiRexForecaster(target=target, window_days=window_days, prediction_length=prediction_length)
            for target in ["price", "temperature", "k_factor", "wind_speed"]]


def precompute_forecasts(vpp, start_time, end_time) -> dict:
    """
    Precompute all forecasts for all prediction timestamps (format of data/forecasts/*.pkl).

    Returns:
        dict: forecasts["YYYY-MM-DD HH:MM"] = {
            "data": <pd.DataFrame of forecasts>,
            "uncertainty": <dict of quantiles>,
        }
    """
    results = {}

    timestamps_full = pd.date_range(start=start_time, end=end_time, freq=f"{vpp.tau}h", inclusive="left")

    for current_time in tqdm(timestamps_full, desc="Precomputing forecasts", ncols=100):
        start_time = current_time.strftime("%Y-%m-%d %H:%M")
        data, uncertainty = vpp.prepare_data(start_time, use_forecast=True)

        results[start_time] = {
            "data": data,
            "uncertainty": uncertainty,
        }
    return results
