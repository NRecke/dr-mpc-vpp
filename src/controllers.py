"""MPC controllers of the paper: PF-MPC, FC-MPC and DR-MPC in one class."""
import sys
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
import pandas as pd

from .components import (BatteryModel, BatteryParams, Building3R2C_SS, RC3R2CParams,
                         RenewablePortfolio, SolarPlant, SolarPlantParams, VirtualPowerPlant,
                         WindPlant, WindPlantParams)
from .uncertainty import quantiles_to_stagewise_empirical

MODES = ("pf", "fc", "dr")


def _default_mosek_params():
    return {
        "MSK_DPAR_INTPNT_TOL_PFEAS": 1e-8,
        "MSK_DPAR_INTPNT_TOL_DFEAS": 1e-8,
        "MSK_DPAR_INTPNT_TOL_REL_GAP": 1e-8,
        "MSK_IPAR_INTPNT_MAX_ITERATIONS": 2000,
        "MSK_IPAR_NUM_THREADS": 4,
    }


# Fallback solvers, used only in steps where MOSEK fails (as in the runs behind the published results)
def _default_osqp_params():
    return {"eps_abs": 1e-3, "eps_rel": 1e-3, "max_iter": 300000, "warm_start": True}


def _default_ecos_params():
    return {"feastol": 1e-3, "abstol": 1e-3, "reltol": 1e-3, "max_iters": 300000, "warm_start": True}


@dataclass(frozen=True)
class PaperParams:
    """All model and controller parameters of the paper runs (values as used for the results)."""
    # --- battery (per unit) ---
    battery_e_nom: float = 100.0          # kWh
    battery_p_ch_max: float = 20.0        # kW
    battery_p_dis_max: float = 20.0       # kW
    battery_soc_min: float = 0.2
    battery_soc_max: float = 0.9
    battery_eta_ch: float = 0.95
    battery_eta_dis: float = 0.95
    battery_degr_cost: float = 0.01       # multiplied by objective_weight (100) in the objective
    # --- building, 3R2C (per house) ---
    C1_kWh_per_C: float = 25.0
    C2_kWh_per_C: float = 80.0
    Cz_kWh_per_C: float = 3.0
    R_C_per_kW: float = 2.0
    hA_kW_per_C: float = 2.0
    T_init_C: float = 20.0                # default initial state of the building class (unused, see x_init)
    COP: float = 3.0
    A_win_m2: float = 15.0
    LAT: float = 59.9173
    LON: float = 10.7522
    ALTITUDE: float = 23.0
    internal_gains_base_kW: float = 0.3
    internal_gains_peak_kW: float = 0.8
    # --- renewables ---
    pv_eta: float = 0.18
    pv_area_m2: float = 200.0             # per PV plant
    num_pv_plants: int = 5
    wind_r_blade_m: float = 15.0
    wind_eta: float = 0.42                # paper Tab. 3 states 0.45
    num_wind_turbines: int = 7
    # --- VPP / market ---
    n_houses: int = 25
    n_batteries: int = 15
    beta_sell: float = 0.9                # sell = beta_sell * price
    delta_spread: float = 0.05            # buy = (1 + delta_spread) * price (relative markup)
    grid_max_kW: float = 1000.0
    # --- controller ---
    horizon_H: int = 24
    tau_hours: int = 1
    T_set_C: float = 20.0
    w_comfort: float = 1.0
    objective_weight: float = 100.0       # factor on (comfort + degradation)
    hvac_q_max_kW: float = 10.0
    hvac_ramp_kW: float = 3.5             # paper Tab. 3 states 2
    # --- DR-MPC: quantiles -> empirical distribution ---
    tri_alpha: float = 1.5
    tri_min_w: float = 0.02
    n_per_t: int = 300
    # --- closed-loop simulation ---
    soc_init: float = 0.5
    x_init_C: tuple = (18.0, 18.0, 18.0)
    n_days: int = 30
    # --- forecasting (only for regenerating data/forecasts) ---
    tirex_window_days: int = 10
    # --- solver ---
    mosek_params: dict = field(default_factory=_default_mosek_params)
    osqp_params: dict = field(default_factory=_default_osqp_params)     # fallback 1
    ecos_params: dict = field(default_factory=_default_ecos_params)     # fallback 2


def build_vpp(store, params: PaperParams = PaperParams(), forecaster=None) -> VirtualPowerPlant:
    """Construct the VPP of the paper (25 houses, 15 batteries, 5 PV plants, 7 wind turbines)."""
    p = params
    battery = BatteryModel(BatteryParams(
        e_nom=p.battery_e_nom, p_ch_max=p.battery_p_ch_max, p_dis_max=p.battery_p_dis_max,
        soc_min=p.battery_soc_min, soc_max=p.battery_soc_max,
        eta_ch=p.battery_eta_ch, eta_dis=p.battery_eta_dis, degr_cost=p.battery_degr_cost))
    building = Building3R2C_SS(RC3R2CParams(
        C1_kWh_per_C=p.C1_kWh_per_C, C2_kWh_per_C=p.C2_kWh_per_C, Cz_kWh_per_C=p.Cz_kWh_per_C,
        R_C_per_kW=p.R_C_per_kW, hA_kW_per_C=p.hA_kW_per_C,
        T1_0_C=p.T_init_C, T2_0_C=p.T_init_C, Tz_0_C=p.T_init_C,
        COP=p.COP, A_m2=p.A_win_m2, LAT=p.LAT, LON=p.LON, ALTITUDE=p.ALTITUDE))
    renewables = RenewablePortfolio(
        SolarPlant(SolarPlantParams(eta_pv=p.pv_eta, alpha_solar=p.pv_area_m2)),
        WindPlant(WindPlantParams(r_blade=p.wind_r_blade_m, eta_wind=p.wind_eta)),
        num_solar_plants=p.num_pv_plants, num_wind_turbines=p.num_wind_turbines)
    return VirtualPowerPlant(building=building, battery=battery, renewables=renewables,
                             datastore=store, forecaster=forecaster,
                             tau_hours=p.tau_hours, horizon_H=p.horizon_H)


class SolverError(RuntimeError):
    """MOSEK failed or returned a non-optimal status (optimal_inaccurate counts as success)."""
    def __init__(self, message, start_time=None, status=None):
        super().__init__(message)
        self.start_time = start_time
        self.status = status


def check_mosek():
    """Abort early with a clear message if MOSEK is not usable (not installed or no license)."""
    if "MOSEK" not in cp.installed_solvers():
        raise SolverError("MOSEK is not installed (pip install Mosek). The paper runs require MOSEK; "
                          "OSQP/ECOS are only used as per-step fallback when MOSEK fails.")
    x = cp.Variable()
    try:
        cp.Problem(cp.Minimize(cp.square(x - 1))).solve(solver=cp.MOSEK)
    except Exception as e:
        raise SolverError(f"MOSEK is installed but cannot solve (license missing or invalid?): {e}. "
                          "The paper runs require MOSEK (OSQP/ECOS are only a per-step fallback).") from e


class MPCController:
    """
    Receding-horizon controller for the VPP.

    mode="pf": perfect foresight (true data for all signals)
    mode="fc": forecast-based MPC, median price forecast
    mode="dr": distributionally robust MPC, Wasserstein radius `eps` [EUR/MWh] around the
               triangular-weighted empirical price distribution
    price_only=True : temperature, irradiance and wind are taken from the true data
                      ("price-only" regime); False: from the forecast file ("full-uncertainty").
    """

    def __init__(self, vpp: VirtualPowerPlant, mode: str, eps: float = 0.0, price_only: bool = True,
                 forecast_file=None, params: PaperParams = PaperParams()):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode in ("fc", "dr") and forecast_file is None:
            raise ValueError("mode 'fc'/'dr' needs a forecast_file")
        self.vpp = vpp
        self.vpp.H = params.horizon_H
        self.mode = mode
        self.epsilon = eps
        self.price_only = price_only
        self.forecast_file = forecast_file
        self.p = params

    def get_buy_sell_prices(self, beta_sell, delta_spread, price: pd.Series):
        buy = (price * (1 + delta_spread))
        sell = (beta_sell * price)
        return price, buy, sell

    def _solve_with_fallback(self, prob: cp.Problem, start_time: str) -> str:
        """MOSEK; only if it fails: OSQP, then ECOS (settings and order as for the published results).

        Returns the status stored per step: the cvxpy status for MOSEK ("optimal",
        "optimal_inaccurate"), otherwise "fallback_osqp"/"fallback_ecos" (with suffix
        "_inaccurate" for optimal_inaccurate). Raises SolverError if all three fail.
        """
        p = self.p
        ok = ["optimal", "optimal_inaccurate"]
        tag = f"{start_time} ({self.mode}, eps={self.epsilon})"
        try:
            prob.solve(solver=cp.MOSEK, mosek_params=dict(p.mosek_params), verbose=False)
            if prob.status not in ok:
                raise cp.SolverError(f"MOSEK returned status {prob.status!r}")
            return prob.status
        except Exception as e:
            mosek_msg = str(e)

        def fallback_status(name):
            return f"fallback_{name}" + ("_inaccurate" if prob.status == "optimal_inaccurate" else "")

        try:
            prob.solve(solver=cp.OSQP, verbose=False, **p.osqp_params)
            if prob.status not in ok:
                raise cp.SolverError("Relaxed OSQP also failed")
            status = fallback_status("osqp")
        except cp.SolverError as e_osqp:
            try:
                prob.solve(solver=cp.ECOS, verbose=False, **p.ecos_params)
            except Exception as e_ecos:
                raise SolverError(f"MOSEK, OSQP and ECOS failed at {tag}: MOSEK: {mosek_msg} | "
                                  f"OSQP: {e_osqp} | ECOS: {e_ecos}",
                                  start_time=start_time, status=getattr(prob, "status", None)) from e_ecos
            if prob.status not in ok:
                raise SolverError(f"MOSEK, OSQP and ECOS failed at {tag}: MOSEK: {mosek_msg} | "
                                  f"OSQP: {e_osqp} | ECOS returned status {prob.status!r}",
                                  start_time=start_time, status=prob.status)
            status = fallback_status("ecos")
        print(f"\nWARNING: MOSEK failed at {tag} ({mosek_msg}); solved with {status}",
              file=sys.stderr, flush=True)
        return status

    def solve(self, start_time: str, soc_k: float, x_k: np.ndarray) -> dict:
        """Build and solve the MPC problem for the horizon starting at `start_time` ("YYYY-MM-DD HH:MM")."""
        H, tau = self.vpp.H, self.vpp.tau
        p = self.p

        if self.mode == "pf":
            data = self.vpp.prepare_data(start_time, use_forecast=False)
            uncertainty = None
        else:
            data, uncertainty = self.vpp.prepare_precomputed_data(start_time, self.forecast_file)

        # SIMULATION PARAMETERS
        N_houses = p.n_houses
        N_batteries = p.n_batteries
        beta_sell = p.beta_sell
        delta_spread = p.delta_spread

        # pull signals
        price = data["price"]
        temperature = data["temperature"]
        solar_irradiance = data["solar_irradiance"]
        wind_speed = data["wind_speed"]
        internal_gains = data['internal_gains']
        t_des = np.full(H, p.T_set_C)
        price_act, buy, sell = self.get_buy_sell_prices(beta_sell, delta_spread, price)

        if self.price_only:
            data_true = self.vpp.prepare_data(start_time, use_forecast=False)
            temperature = data_true["temperature"]
            solar_irradiance = data_true["solar_irradiance"]
            wind_speed = data_true["wind_speed"]

        # compute renewable generation (not a decision variable)
        P_wc, P_sol, P_wind = self.vpp.renewables.get_generation_forecast(
            solar_irradiance, temperature, wind_speed, unit="kW"
        )

        # --- Build optimization problem ---
        constraints = []
        total_cost = 0.0

        R = p.hvac_ramp_kW
        q_max = p.hvac_q_max_kW
        # building block
        vars_bld, cons_bld, cost_bld = self.vpp.building.cvx_block(
            temperature, solar_irradiance, internal_gains=internal_gains, dt_h=tau,
            price=buy, Tz_des=t_des, wT=p.w_comfort, q_max=q_max,
            R_up=R, R_down=R, x0=x_k
        )
        constraints += cons_bld
        total_cost += cost_bld * N_houses   # scale cost with number of houses
        Pel_build_rep = vars_bld["Pel"]     # kW consumption from one house
        P_el_build_total = N_houses * Pel_build_rep  # total building load for N_houses

        # battery block
        vars_bat, cons_bat, cost_bat = self.vpp.battery.cvx_block(H=H, dt_h=tau, soc0=soc_k,)
        constraints += cons_bat
        total_cost += cost_bat * N_batteries  # scale cost with number of batteries
        Pel_bat_total = vars_bat["Pel"] * N_batteries  # kW (+charge import, -discharge export)

        P_grid_export = cp.Variable(H, nonneg=True)   # export to grid
        P_grid_import = cp.Variable(H, nonneg=True)   # import from grid

        # Power balance (affine constraint)
        constraints += [
            P_wc - (P_el_build_total + Pel_bat_total) == P_grid_export - P_grid_import]

        constraints += [
            P_grid_import <= p.grid_max_kW,
            P_grid_export <= p.grid_max_kW,
        ]

        if self.mode in ("pf", "fc"):
            revenue = tau * cp.sum(cp.multiply(sell, P_grid_export))
            cost = tau * cp.sum(cp.multiply(buy, P_grid_import))
            total_obj = cp.Minimize(cost - revenue + p.objective_weight * total_cost)
        else:
            # --------------- DRO market price part ---------------
            df_price = uncertainty["price"]["quantiles"]
            empirical_price, pmf_values, pmf_probs = quantiles_to_stagewise_empirical(
                df_price, n_per_t=p.n_per_t, min_w=p.tri_min_w, alpha=p.tri_alpha, weights='triangular'
            )
            pmf_keys = list(empirical_price.keys())

            # stage-wise cost terms
            price_cost_terms = []
            for k in range(H):
                lambda_k_scen = pmf_values[pmf_keys[k]]  # shape (N,)
                weights_k = pmf_probs[pmf_keys[k]]      # shape (N,)

                exposure_k = (1 + delta_spread) * P_grid_import[k] - beta_sell * P_grid_export[k]

                # nominal expected cost
                mean_lambda_k = cp.sum(weights_k * lambda_k_scen)
                exp_price_cost_k = tau * mean_lambda_k * exposure_k

                # DRO penalty
                a_k = tau * exposure_k
                dro_penalty_k = self.epsilon * cp.abs(a_k)

                price_cost_terms.append(exp_price_cost_k + dro_penalty_k)

            J_price = cp.sum(price_cost_terms)
            total_obj = cp.Minimize(J_price + p.objective_weight * total_cost)

        prob = cp.Problem(total_obj, constraints)
        status = self._solve_with_fallback(prob, start_time)

        return {
            "status": status,
            "objective": prob.value,
            "building": {
                "Tz": vars_bld["Tz"].value,
                "x": vars_bld["x"].value,
                "q_hvac": vars_bld["q_hvac"].value,
                "Pel": vars_bld["Pel"].value * N_houses if N_houses > 1 else vars_bld["Pel"].value,
            },
            "battery": {
                "soc": vars_bat["soc"].value,
                "soc_energy_kWh": vars_bat["soc"].value * self.vpp.battery.p.e_nom * N_batteries if N_batteries > 1 else vars_bat["soc"].value * self.vpp.battery.p.e_nom,
                "p_ch": vars_bat["p_ch"].value * N_batteries if N_batteries > 1 else vars_bat["p_ch"].value,
                "p_dis": vars_bat["p_dis"].value * N_batteries if N_batteries > 1 else vars_bat["p_dis"].value,
                "Pel": vars_bat["Pel"].value * N_batteries if N_batteries > 1 else vars_bat["Pel"].value,
            },
            "grid": {
                "export": P_grid_export.value,
                "import": P_grid_import.value,
            },
            "generation": {
                "solar": P_sol,
                "wind": P_wind,
                "renewables": P_wc,
            },
            "data": {
                "price": price,
                "buy": buy,
                "sell": sell,
                "P_wc": P_wc,
                "temperature": temperature,
                "solar_irradiance": solar_irradiance,
                "wind_speed": wind_speed,
                "internal_gains": internal_gains,
                "t_des": t_des,
            }
        }
