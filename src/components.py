"""Physical component models and the VPP data interface."""
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cvxpy as cp
import numpy as np
import pandas as pd
import pvlib
from scipy.linalg import expm

## --------------- Battery Model --------------- 
@dataclass
class BatteryParams:
    e_nom: float = 100.0       # nominal capacity [kWh]
    p_ch_max: float = 50.0     # max charge power [kW]
    p_dis_max: float = 50.0    # max discharge power [kW]
    soc_min: float = 0.05       # min SoC fraction
    soc_max: float = 0.95       # max SoC fraction
    eta_ch: float = 0.95       # charging efficiency
    eta_dis: float = 0.95      # discharging efficiency
    degr_cost: float = 0.0     # €/kWh throughput cost
    R_up: float = None         # optional ramp-up limit [kW/step]
    R_down: float = None       # optional ramp-down limit [kW/step]

class BatteryModel:
    """
    Convex battery model with efficiencies, SoC limits and optional ramp limits.
    """

    def __init__(self, params: BatteryParams):
        self.p = params
    
    def cvx_block(self, H: int, dt_h: float, soc0: float):
        """
        Build CVXPY subproblem for the battery model.

        Parameters
        ----------
        H : int
            Horizon length (steps)
        dt_h : float
            Timestep in hours
        soc0 : float
            Initial state of charge (fraction 0–1)
        
        Returns
        -------
        vars_out : dict of cvxpy.Variable
            Decision variables {p_ch, p_dis, soc, Pel}
        cons : list
            List of CVXPY constraints
        cost_deg : cp.Expression
            Degradation cost term (can be added to global objective)
        """
        p_ch  = cp.Variable(H, nonneg=True)   # charging power [kW]
        p_dis = cp.Variable(H, nonneg=True)   # discharging power [kW]
        soc   = cp.Variable(H + 1)            # state of charge [fraction of e_nom]
        Pel   = cp.Variable(H)                # net battery power to grid (+import, −export) [kW]

        cons = []
        cons += [soc[0] == soc0]

        # Dynamics & constraints
        for k in range(H):
            # SoC update (dimensionless)
            delta_e = (self.p.eta_ch * p_ch[k] - (1.0 / self.p.eta_dis) * p_dis[k]) * dt_h / self.p.e_nom
            cons += [
                soc[k + 1] == soc[k] + delta_e,
                p_ch[k] <= self.p.p_ch_max,
                p_dis[k] <= self.p.p_dis_max,
            ]

            # Net grid-side power
            # Positive Pel = battery charging (import), negative = discharging (export)
            cons += [Pel[k] == p_ch[k] - p_dis[k]]

            # Optional ramp limits
            if self.p.R_up is not None and k > 0:
                cons += [Pel[k] - Pel[k - 1] <= self.p.R_up]
            if self.p.R_down is not None and k > 0:
                cons += [Pel[k - 1] - Pel[k] <= self.p.R_down]

        # SoC bounds (0–1 range)
        for k in range(H):
            cons += [
                soc[k+1] >= self.p.soc_min,
                soc[k+1] <= self.p.soc_max,
            ]


        # Degradation cost (linear in throughput)
        # c_deg in €/kWh × (energy throughput per step in kWh)
        cost_deg = self.p.degr_cost * cp.sum((p_ch + p_dis) * dt_h)

        vars_out = {
            "p_ch": p_ch,
            "p_dis": p_dis,
            "soc": soc,
            "Pel": Pel,
        }

        return vars_out, cons, cost_deg
    


## --------------- Building Model 
@dataclass(frozen=True)
class RC3R2CParams:
    C1_kWh_per_C: float     # Thermal capacitance of wall node 1 (kWh/°C).   
    C2_kWh_per_C: float     # Thermal capacitance of wall node 2 (kWh/°C).
    Cz_kWh_per_C: float     # Thermal capacitance of wall node z (kWh/°C).
    R_C_per_kW: float       # Thermal resistance of the wall (°C/kW).
    hA_kW_per_C: float      # Heat transfer coefficient (kW/°C).
    T1_0_C: float           # Initial temperature of wall node 1 (°C).
    T2_0_C: float           # Initial temperature of wall node 2 (°C).
    Tz_0_C: float           # Initial temperature of wall node z (°C).  
    COP: float              # Coefficient of performance of the HVAC system (dimensionless).
    A_m2: float             # Effective solar aperture area (m²).
    LAT: float              # Latitude of the building location (degrees).
    LON: float              # Longitude of the building location (degrees).
    ALTITUDE: float         # Altitude of the building location (meters).
    window_azimuth: float = 180.0  # Window azimuth angle (degrees), 0°=North, 90°=East, 180°=South, 270°=West.
    name: str = field(default="3R2C Building Model")

class Building3R2C_SS: 
    """
    3R2C building in state space form: 
    x = [T1, T2, Tz]  (temperatures of wall nodes)
    u = [T0, q_sol*A, Q_ihg, Q_HVAC].

    T0 = outdoor temperature
    q_sol*A = solar gains (W/m² * m² = W)
    Q_ihg = internal heat gains (kW)
    Q_HVAC = HVAC power (kW) 

    Units: 
    - T [°C], C [kWh/°C], R [°C/kW], hA [kW/°C], Q [kW], dt [h].

    Parameters 
    ----------
    C1 : Thermal capacitance of wall node 1 (kWh/°C).
    C2 : Thermal capacitance of wall node 2 (kWh/°C).
    Cz : Thermal capacitance of wall node z (kWh/°C).
    R  : Thermal resistance of the wall (°C/kW).
    hA : Heat transfer coefficient (kW/°C).
    """
    def __init__(self, p: RC3R2CParams):
        self.p = p
        self.Ac, self.Bc, self.C, self.D = self._continuous_matrices()

    def _continuous_matrices(self):
        p = self.p
        C1, C2, Cz = p.C1_kWh_per_C, p.C2_kWh_per_C, p.Cz_kWh_per_C
        R, hA = p.R_C_per_kW, p.hA_kW_per_C
        A = np.array([
            [-(hA + 1.0/R)/C1,    (1.0/R)/C1,               0.0],
            [ (1.0/R)/C2,        -(hA + 1.0/R)/C2,        (hA)/C2],
            [ 0.0,                (hA)/Cz,                -(hA)/Cz]
        ], dtype=float)
        B = np.array([
            [ hA/C1,  1.0/C1,  0.0,    0.0],
            [ 0.0,    0.0,     0.0,    0.0],
            [ 0.0,    0.0,     1.0/Cz, 1.0/Cz]
        ], dtype=float)

        C = np.eye(3)
        D = np.zeros((3,4))
        return A, B, C, D

    def _discretize(self, dt_h: float):
        A, B, dt = self.Ac, self.Bc, float(dt_h)
        n, m = A.shape[0], B.shape[1]
        I = np.eye(n)

        Ad = expm(A * dt)
        # Bd = ∫_0^dt exp(A τ) dτ B = A^{-1}(Ad - I) B (if A invertable)
        
        try:
            Bd = np.linalg.solve(A, (Ad - I)) @ B
        except np.linalg.LinAlgError:
            # Augmentations-Trick
            Z = np.zeros((m, m))
            M = np.block([[A, B],
                            [np.zeros((m, n)), Z]])
            Md = expm(M * dt)
            Ad = Md[:n, :n]
            Bd = Md[:n, n:n+m]             # <-- important: extract Bd here
        return Ad, Bd

    def compute_effective_solar_gains(self, solar_irradiance):
        """
        Compute effective solar gains [kW] from solar irradiance [W/m²].
        """

        times = solar_irradiance.index
        solpos = pvlib.solarposition.get_solarposition(
            time=times,
            latitude=self.p.LAT,
            longitude=self.p.LON,
        )

        solar_azimuth = np.deg2rad(solpos['azimuth'].values)
        solar_elevation = np.deg2rad(solpos['apparent_elevation'].values)
        alpha_window = np.deg2rad(self.p.window_azimuth)

        sin_elevation = np.maximum(0.0, np.sin(solar_elevation))  # clip negative
    
        I_hourly = solar_irradiance.values # W/m² 
        Q_W = I_hourly * self.p.A_m2 * sin_elevation * np.maximum(0, np.cos(solar_azimuth - alpha_window))

        Q_kW = Q_W / 1000.0  # W to kW
        return Q_kW, I_hourly

    def cvx_block(self, temperature, solar_irradiance, internal_gains, 
                dt_h: float,
                price, Tz_des,
                wT: float = 1.0,
                q_max: float = 10,
                R_up: float = 2.0,
                R_down: float = 2.0,
                x0: np.ndarray = None
               ):

        
        """
        Construct CVXPY block for 3R2C building with theoretical cost:
            Σ [ wT*(Tz - Tz_des)^2 ] * τ

        Parameters
        ----------
        temperature : array-like
            Outdoor temperature forecast [°C], shape (H,)
        solar_irradiance : array-like
            Solar irradiance [kW equivalent], shape (H,)
            --> transferred to solar gains via A_m2 
        internal_gains : array-like
            Internal heat gains [kW], shape (H,)
        dt_h : float
            Time step (hours)
        price : np.ndarray
            Electricity price [€/kWh], shape (H,)
        Tz_des : np.ndarray
            Desired indoor temperature trajectory [°C], shape (H,)
        wT : float
            Comfort penalty weight.
        q_max : float
            Max HVAC power [kW].
        R_up, R_down : float
            Max ramp-up and ramp-down [kW per timestep].
        """
        H = len(temperature)

        eff_sol, I_hourly = self.compute_effective_solar_gains(solar_irradiance)
        temp = temperature.values.reshape(-1)
        int_gains = internal_gains.values.reshape(-1)
        price = price.values.reshape(-1)

        # Discretize system
        Ad, Bd = self._discretize(dt_h)
        Bd_T0, Bd_sol, Bd_ihg, Bd_hvac = Bd[:, 0], Bd[:, 1], Bd[:, 2], Bd[:, 3]

        # Decision variables
        x = cp.Variable((3, H + 1))     # [T1, T2, Tz]
        q_hvac = cp.Variable(H)         # control (kW)
        P_el = cp.Variable(H)           # power consumption (kW)

        cons = []
        # --- Initial condition ---
        if x0 is None:
            x0 = np.array([self.p.T1_0_C, self.p.T2_0_C, self.p.Tz_0_C])
        cons += [x[:, 0] == x0]

        for k in range(H):
            u_k = (
                Bd_T0 * temp[k]
                + Bd_sol * eff_sol[k]
                + Bd_ihg * int_gains[k]
                + Bd_hvac * q_hvac[k]
            )
            cons += [x[:, k + 1] == Ad @ x[:, k] + u_k]
            cons += [x[2, k] >= 15, x[2, k] <= 25]  # room temperature band [°C]

            # power limit
            cons += [q_hvac[k] <= q_max, q_hvac[k] >= -q_max]

            # ramp rate constraints
            if k > 0:
                cons += [q_hvac[k] - q_hvac[k - 1] <= R_up]
                cons += [q_hvac[k - 1] - q_hvac[k] <= R_down]
        
            # Electrical power definition (Pel = q_hvac / COP)
            cons += [P_el[k] == q_hvac[k] / self.p.COP]

        # Objective (theoretical cost) (taken from Morales et al. 2014)
        Tz = x[2, :H]
        comfort_cost = wT * cp.sum_squares(Tz - Tz_des)
        cost = comfort_cost

        vars_out = {"x": x, "q_hvac": q_hvac, "Tz": Tz, "Pel": P_el}

        return vars_out, cons, cost



## --------------- Generation ---------------
@dataclass
class SolarPlantParams:
    eta_pv: float = 0.18          # nominal PV efficiency [-]
    alpha_solar: float = 50.0     # total module area [m²]
    gamma_T: float = 0.0045       # temperature coefficient [1/°C]
    T_ref: float = 25.0           # reference temperature [°C]
    k_T: float = 0.03             # cell temperature increase per irradiance [°C per (W/m²)]
    name: str = "SolarPlant"

class SolarPlant:
    def __init__(self, params: SolarPlantParams):
        self.p = params

    def power_MW(self, solar_irradiance, temperature) -> np.ndarray:
        """
        Calculate PV output with temperature correction.
        Inputs:
            solar_irradiance : np.ndarray [W/m²]
            temperature : np.ndarray [°C]
        Returns:
            np.ndarray : Power output [MW]
        """

        try: 
            G = np.asarray(solar_irradiance.values, float)
        except:
            G = np.asarray(solar_irradiance, float)

        try:
            T_air = np.asarray(temperature.values, float)
        except:
            T_air = np.asarray(temperature, float)
        T_cell = T_air + self.p.k_T * G
        eff_corr = 1 - self.p.gamma_T * (T_cell - self.p.T_ref)
        power_W = self.p.eta_pv * self.p.alpha_solar * G * eff_corr
        power_MW = np.maximum(power_W / 1e6, 0.0)
        return power_MW

@dataclass
class WindPlantParams:
    rho_air: float = 1.225       # Air density [kg/m³]
    r_blade: float = 40.0        # Rotor radius [m]
    eta_wind: float = 0.45       # Efficiency (Cp * mech * electrical)
    name: str = "WindPlant"

class WindPlant:
    def __init__(self, params: WindPlantParams):
        self.p = params

    def power_MW(self, wind_speed) -> np.ndarray:
        """
        Calculate wind turbine power output (simplified cubic model).
        Inputs:
            wind_speed_ms : np.ndarray [m/s]
        Returns:
            np.ndarray : Power output [MW]
        """
        try:
            v = np.asarray(wind_speed.values, float)
        except:
            v = np.asarray(wind_speed, float)
        
        A = np.pi * self.p.r_blade**2
        power_W = 0.5 * self.p.rho_air * A * self.p.eta_wind * v**3
        power_MW = np.clip(power_W / 1e6, 0.0, None)
        return power_MW

class RenewablePortfolio:
    """
    Simplified renewable aggregator with one solar and one wind plant.
    """

    def __init__(self, solar: SolarPlant, wind: WindPlant,
                 num_solar_plants: int = 5, num_wind_turbines: int = 7):
        self.solar = solar
        self.wind = wind
        self.num_solar_plants = num_solar_plants
        self.num_wind_turbines = num_wind_turbines

    def get_generation_forecast(self,
                                irradiance_Wm2: np.ndarray,
                                T_air_C: np.ndarray,
                                wind_speed_ms: np.ndarray,
                                unit = "MW") -> np.ndarray:
        """
        Combine solar and wind forecasts into total renewable generation [MW].
        """
        num_solar_plants = self.num_solar_plants
        num_wind_turbines = self.num_wind_turbines

        P_solar = self.solar.power_MW(irradiance_Wm2, T_air_C) * num_solar_plants
        P_wind = self.wind.power_MW(wind_speed_ms) * num_wind_turbines

        if unit == "kW":
            return 1000.0 * (P_solar + P_wind), 1000.0 * P_solar, 1000.0 * P_wind
        elif unit == "MW":
            return P_solar + P_wind, P_solar, P_wind
        raise ValueError(f"Unknown unit: {unit}")


# --------------- Virtual Power Plant (VPP) ---------------
class VirtualPowerPlant:
    """Holds the components and serves the data for one MPC horizon.

    prepare_data(...)            : perfect-foresight data (use_forecast=False) or live TiRex
                                   forecasts (use_forecast=True, needs `forecaster`).
    prepare_precomputed_data(...): forecasts read from a precomputed file (one file per period).
    """

    def __init__(self,
                 building,
                 battery,
                 renewables,
                 datastore,
                 forecaster: Optional[list] = None,
                 tau_hours=1,
                 horizon_H=24,
                 freq="h"):
        self.building = building
        self.battery = battery
        self.renewables = renewables
        self.store = datastore
        self.forecaster = forecaster    # [price, temperature, k_factor, wind_speed] TiRexForecaster
        self.tau = tau_hours
        self.H = horizon_H
        self.freq = freq
        self._precomputed = {}          # forecast file -> loaded dict

    def prepare_data(self, start_time, use_forecast=False) -> dict:
        """ Function to return either the forecasted data or the perfect foresight data for the optimization horizon. 
        For the imperfect foresight data, also the uncertainty information (quantiles, residuals) is returned.
        quantiles need to be returned in the dictionary to be used for the construction of the DRO uncertainty sets.
        """
        start_time_utc = pd.Timestamp(start_time, tz="UTC")            


        if use_forecast:
            dates = pd.date_range(start=start_time_utc, periods=1, freq="h", tz=self.store.df.index.tz)

            items = ["price", "temperature", "k_factor", "wind_speed"]
            
            combined = {}
            for forecaster, item in zip(self.forecaster, items):
                output = forecaster.forecast(self.store.df, start_time_utc, horizon = self.H)

                if item == "k_factor":
                    data_slice = self.store.df.loc[pd.Timestamp(start_time_utc) + pd.Timedelta(hours=1):
                                                  pd.Timestamp(start_time_utc + pd.Timedelta(hours=self.H)), :]
                    output["forecast"] = output["forecast"] * data_slice["clear_sky_irradiance"].values
                    output["quantiles"] = output["quantiles"] * data_slice["clear_sky_irradiance"].values[:, None]
                    item = "solar_irradiance"
                combined[item] = output

            horizon_index = pd.date_range(
                start=start_time_utc + pd.Timedelta(hours=1),
                periods=self.H,
                freq=self.freq,
            )

            data = pd.DataFrame({
                "price":            combined['price']['forecast'].values,
                "temperature":      combined['temperature']['forecast'].values,
                "solar_irradiance": combined['solar_irradiance']['forecast'].values ,
                "wind_speed":      combined['wind_speed']['forecast'].values,
                "internal_gains":   self.store.df["internal_gains"].loc[pd.Timestamp(start_time_utc) +pd.Timedelta(hours=1):pd.Timestamp(start_time_utc + pd.Timedelta(hours=self.H))].values,
            }, index=horizon_index)
            
            uncertainty = {
                "price": {
                    "quantiles": combined['price']['quantiles'].set_index(horizon_index),
                },
                "temperature": {
                    "quantiles": combined['temperature']['quantiles'].set_index(horizon_index),
                },
                "solar_irradiance": {
                    "quantiles": combined['solar_irradiance']['quantiles'].set_index(horizon_index),
                },
                "wind_speed": {
                    "quantiles": combined['wind_speed']['quantiles'].set_index(horizon_index),
                },
            }

            return data, uncertainty 
        
        else:
            data_slice = self.store.df.loc[pd.Timestamp(start_time_utc) +pd.Timedelta(hours=1):pd.Timestamp(start_time_utc + pd.Timedelta(hours=self.H)), :]

            data = pd.DataFrame({
                "price": data_slice["price"].values,
                "temperature": data_slice["temperature"].values,
                "solar_irradiance": data_slice["solar_irradiance"].values,
                "wind_speed": data_slice["wind_speed"].values,
                "internal_gains": data_slice["internal_gains"].values,
            }, index=pd.date_range(start=start_time_utc + pd.Timedelta(hours=1), periods=self.H, freq=self.freq))
            
            return data

    def prepare_precomputed_data(self, start_time: str, forecast_file) -> tuple:
        """Return (data, uncertainty) for `start_time` ("YYYY-MM-DD HH:MM") from a precomputed file."""
        forecast_file = Path(forecast_file)
        if forecast_file not in self._precomputed:
            with open(forecast_file, "rb") as f:
                self._precomputed[forecast_file] = pickle.load(f)
        entry = self._precomputed[forecast_file][start_time]
        return entry["data"], entry["uncertainty"]
