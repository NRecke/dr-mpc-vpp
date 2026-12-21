"""Closed-loop simulation and revenue evaluation, as in the paper runs."""
import numpy as np
import pandas as pd
from tqdm import tqdm


def run_mpc(controller, start_time: str, end_time: str,
            soc_init: float = 0.5,
            x_init: np.ndarray = np.array([18.0, 18.0, 18.0]),
            plant_step: bool = False) -> dict:
    """
    Run receding-horizon MPC simulation over [start_time, end_time).

    Parameters
    ----------
    start_time : str
        Start timestamp (e.g., "2024-04-15 00:00")
    end_time : str
        End timestamp, exclusive (e.g., "2024-05-15 00:00")
    plant_step : bool
        False (default, paper): next state taken from the plan.
        True: plant step with realized weather, see `_plant_step`.
    """

    tau = controller.vpp.tau
    H = controller.vpp.H

    # initialize states
    soc_k = soc_init
    x_k = x_init.copy()
    current_time = pd.Timestamp(start_time)

    # storage containers
    timestamps, soc_list, T_list = [], [], []
    Pel_bat_list, Pel_bld_list = [], []
    P_grid_import_list, P_grid_export_list = [], []
    objective_list = []
    renewable_list, price_list = [], []
    status_list = []
    plant_rows = []

    # main MPC loop
    # generate all timestamps
    timestamps_full = pd.date_range(start=start_time, end=end_time, freq=f"{tau}h", inclusive="left")

    for current_time in tqdm(timestamps_full, desc=f"MPC {controller.mode}", ncols=100):
        res = controller.solve(start_time=current_time.strftime("%Y-%m-%d %H:%M"),
                               soc_k=soc_k,
                               x_k=x_k)

        if plant_step:
            pl = _plant_step(controller, current_time, res, soc_k, x_k)
            timestamps.append(current_time)
            soc_list.append(soc_k)
            T_list.append(np.array(x_k, dtype=float))
            Pel_bat_list.append(pl["Pel_bat"])
            Pel_bld_list.append(pl["Pel_bld"])
            P_grid_import_list.append(pl["P_grid_import"])
            P_grid_export_list.append(pl["P_grid_export"])
            renewable_list.append(pl["renewables"])
            price_list.append(res["data"]["price"].iloc[0])
            objective_list.append(res["objective"])
            status_list.append(res["status"])
            plant_rows.append(pl)
            soc_k, x_k = pl["soc_next"], pl["x_next"]
            current_time += pd.Timedelta(hours=tau)
            continue

        # store results for first step of horizon
        timestamps.append(current_time)
        soc_list.append(res["battery"]["soc"][0])
        T_list.append(res["building"]["x"][:, 0])
        Pel_bat_list.append(res["battery"]["Pel"][0])
        Pel_bld_list.append(res["building"]["Pel"][0])
        P_grid_import_list.append(res["grid"]["import"][0])
        P_grid_export_list.append(res["grid"]["export"][0])
        renewable_list.append(res["generation"]["renewables"][0])
        price_list.append(res["data"]["price"].iloc[0])
        objective_list.append(res["objective"])
        status_list.append(res["status"])

        # update states for next iteration
        soc_k = float(res["battery"]["soc"][1])
        x_k = res["building"]["x"][:, 1]

        # advance time
        current_time += pd.Timedelta(hours=tau)

    # package results
    timestamps = [t + pd.Timedelta(hours=tau) for t in timestamps]

    out = {
        "time": np.array(timestamps),
        "soc": np.array(soc_list),
        "T_i": np.array(T_list),
        "Pel_bat": np.array(Pel_bat_list),
        "Pel_bld": np.array(Pel_bld_list),
        "P_grid_import": np.array(P_grid_import_list),
        "P_grid_export": np.array(P_grid_export_list),
        "renewables": np.array(renewable_list),
        "price": np.array(price_list),
        "objective": np.array(objective_list),
        "status": np.array(status_list),
    }
    if plant_step:
        out["plant"] = {k: np.array([r[k] for r in plant_rows]) for k in plant_rows[0]}
        out["metrics"] = comfort_grid_metrics(out, controller.p.T_set_C, controller.p.grid_max_kW)
    return out


def _plant_step(controller, current_time: pd.Timestamp, res: dict, soc_k: float, x_k: np.ndarray) -> dict:
    """One plant step with realized weather (optional mode, not the paper mode).

    * Controls of the first plan step are applied exactly: HVAC heat q_hvac[0] (Pel = q/COP per
      house) and battery charge/discharge power p_ch[0], p_dis[0] (the battery never deviates).
    * Building: same discretized 3R2C model as in the plan, x+ = Ad x + Bd [T0, Q_sol, Q_ihg, q],
      with REALIZED outdoor temperature and solar gains at the same time index as the plan
      (first row of the horizon data = value at t+1); internal gains as in the plan.
    * SoC: battery dynamics of the plan applied to p_ch[0], p_dis[0].
    * Renewables: realized PV + wind from the realized weather (first row).
    * Grid exchange = balancing quantity: net = generation - building load - battery power;
      net > 0 export, net < 0 import (no grid limit applied).
    """
    vpp, p = controller.vpp, controller.p
    tau = vpp.tau
    N_h, N_b = p.n_houses, p.n_batteries
    bld, bat = vpp.building, vpp.battery.p

    # controls of the first plan step (per house / per battery unit)
    q0 = float(res["building"]["q_hvac"][0])
    p_ch0 = float(res["battery"]["p_ch"][0]) / N_b
    p_dis0 = float(res["battery"]["p_dis"][0]) / N_b

    # realized data for the same horizon index as the plan
    start = current_time.strftime("%Y-%m-%d %H:%M")
    data_true = vpp.prepare_data(start, use_forecast=False)
    T0_true = float(data_true["temperature"].iloc[0])
    eff_sol_true, _ = bld.compute_effective_solar_gains(data_true["solar_irradiance"])
    Qsol_true = float(eff_sol_true[0])
    Qihg = float(np.asarray(res["data"]["internal_gains"]).reshape(-1)[0])   # as in the plan

    # building
    Ad, Bd = bld._discretize(tau)
    x_next = Ad @ np.asarray(x_k, dtype=float) + Bd @ np.array([T0_true, Qsol_true, Qihg, q0])

    # battery
    soc_next = soc_k + (bat.eta_ch * p_ch0 - (1.0 / bat.eta_dis) * p_dis0) * tau / bat.e_nom

    # realized renewables
    P_wc_true, _, _ = vpp.renewables.get_generation_forecast(
        data_true["solar_irradiance"], data_true["temperature"], data_true["wind_speed"], unit="kW")
    P_ren = float(np.asarray(P_wc_true).reshape(-1)[0])

    # power balance, grid as balancing quantity
    Pel_bld = N_h * q0 / bld.p.COP
    Pel_bat = N_b * (p_ch0 - p_dis0)
    net = P_ren - Pel_bld - Pel_bat

    return {
        "Pel_bat": Pel_bat, "Pel_bld": Pel_bld,
        "P_grid_export": max(net, 0.0), "P_grid_import": max(-net, 0.0),
        "renewables": P_ren,
        "soc_next": float(soc_next), "x_next": x_next,
        # details for checks
        "q_hvac": q0, "p_ch": p_ch0, "p_dis": p_dis0,
        "T_out_true": T0_true, "Q_sol_true": Qsol_true, "Q_ihg": Qihg,
        "soc_plan_next": float(res["battery"]["soc"][1]),
        "x_plan_next": np.asarray(res["building"]["x"][:, 1], dtype=float),
        "renewables_plan": float(np.asarray(res["generation"]["renewables"]).reshape(-1)[0]),
        "P_grid_import_plan": float(res["grid"]["import"][0]),
        "P_grid_export_plan": float(res["grid"]["export"][0]),
    }


def comfort_grid_metrics(result: dict, T_set: float = 20.0, grid_max_kW: float = 1000.0) -> dict:
    """Comfort and grid metrics of one run, computed from the stored arrays.

    Room temperature = T_i[:, 2] (stored state at the start of each step, k = 0..N-1).
    Grid exchange = P_grid_export - P_grid_import.
    """
    Tz = np.asarray(result["T_i"], dtype=float)[:, 2]
    net = np.asarray(result["P_grid_export"], dtype=float) - np.asarray(result["P_grid_import"], dtype=float)
    mse = float(np.mean((Tz - T_set) ** 2))
    return {
        "Tz_mse_K2": mse,
        "Tz_rmse_K": float(np.sqrt(mse)),
        "Tz_min_C": float(Tz.min()),
        "Tz_max_C": float(Tz.max()),
        "n_steps_grid_above_limit": int(np.sum(np.abs(net) > grid_max_kW)),
    }


def cumulative_revenue(result: dict, prices: pd.Series,
                       beta_sell: float = 0.9, delta_spread: float = 0.05) -> np.ndarray:
    """Cumulative revenue [EUR] with the realized prices (sell at beta*lambda, buy at (1+delta)*lambda).

    `prices` are the realized day-ahead prices [EUR/MWh] at result["time"]; power in kW.
    The paper tables report cum[-2] (last step excluded).
    """
    p_grid_import = np.asarray(result["P_grid_import"])
    p_grid_export = np.asarray(result["P_grid_export"])
    buy_vals = np.asarray(prices * (1 + delta_spread))
    sell_vals = np.asarray(beta_sell * prices)
    p_grid_net = p_grid_export - p_grid_import

    revenue_correct = sell_vals * np.maximum(0, p_grid_net) \
        - buy_vals * np.maximum(0, -p_grid_net)

    return revenue_correct.cumsum() / 1000  # to EUR
