"""
Energy & Carbon scorer.
Estimates kWh wasted due to failures and CO₂ avoided by fixing them.
Uses Indian grid emission factor: 0.82 kg CO₂ / kWh (CEA 2023 average)
"""
from __future__ import annotations
import pandas as pd

# Indian grid emission factor (kg CO₂ per kWh)
INDIA_GRID_EMISSION_FACTOR = 0.82          # kg CO₂ / kWh
# Average coal price used for monetary valuation
ELECTRICITY_COST_INR_PER_KWH = 8.5         # ₹ per kWh


def calculate_energy_waste(
    power_kw: float,
    operating_hours_per_day: float = 8.0,
    efficiency_loss_pct: float = 15.0,
) -> dict:
    """
    Estimate daily kWh wasted given a machine's power rating
    and an assumed efficiency-loss % due to degradation/failure risk.

    Args:
        power_kw: Machine rated power in kW
        operating_hours_per_day: Hours the machine runs per day
        efficiency_loss_pct: % efficiency lost due to degraded state

    Returns:
        dict with kwh_wasted, co2_kg, cost_inr keys
    """
    kwh_wasted = power_kw * operating_hours_per_day * (efficiency_loss_pct / 100)
    co2_kg = kwh_wasted * INDIA_GRID_EMISSION_FACTOR
    cost_inr = kwh_wasted * ELECTRICITY_COST_INR_PER_KWH

    return {
        "kwh_wasted": round(kwh_wasted, 2),
        "co2_kg": round(co2_kg, 2),
        "cost_inr": round(cost_inr, 2),
    }


def score_fleet_energy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a DataFrame containing the latest snapshot per machine,
    compute energy waste scores for each machine and add columns.

    Expected columns: machine_id, power_kw, risk_level
    """
    if df.empty:
        return df

    efficiency_loss_map = {"Low": 5.0, "Medium": 15.0, "High": 30.0}

    results = []
    for _, row in df.iterrows():
        loss_pct = efficiency_loss_map.get(row.get("risk_level", "Low"), 10.0)
        power = float(row.get("power_kw", 10.0))
        score = calculate_energy_waste(power, efficiency_loss_pct=loss_pct)
        score["machine_id"] = row.get("machine_id", "Unknown")
        score["risk_level"] = row.get("risk_level", "Low")
        results.append(score)

    return pd.DataFrame(results)
