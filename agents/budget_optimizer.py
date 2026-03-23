"""
Budget Optimizer: Selects optimal set of machines to repair within a budget constraint.
Uses a greedy knapsack approach weighted by risk-score / repair-cost ratio.
"""
from __future__ import annotations
import pandas as pd
from typing import List, Dict
from agents.scheduler import rank_machines

# Estimated repair costs per machine type (₹)
REPAIR_COST_MAP = {
    "CNC Milling":       25000,
    "CNC Lathe":         20000,
    "Hydraulic Press":   18000,
    "Conveyor Belt":     12000,
    "Industrial Robot":  45000,
    "Air Compressor":    15000,
    "Welding Robot":     30000,
    "Centrifugal Pump":  10000,
    "Laser Cutter":      35000,
    "Injection Molding": 50000,
    "Surface Grinder":   22000,
    "Drill Press":        8000,
    "Default":           20000,
}

# Average downtime saved (hours) if a High/Medium risk machine is repaired
DOWNTIME_SAVED_MAP = {
    "High":   24.0,
    "Medium": 12.0,
    "Low":     4.0,
}

# Revenue per hour of uptime (₹)
REVENUE_PER_HOUR_INR = 50000


def estimate_repair_cost(machine_type: str, risk_level: str) -> float:
    """Return estimated repair cost with a risk-level multiplier."""
    base = REPAIR_COST_MAP.get(machine_type, REPAIR_COST_MAP["Default"])
    multiplier = {"High": 1.4, "Medium": 1.1, "Low": 0.9}.get(risk_level, 1.0)
    return round(base * multiplier)


def optimize_budget(
    df: pd.DataFrame,
    total_budget_inr: float,
    num_engineers: int = 2,
) -> Dict:
    """
    Greedy knapsack budget optimizer.

    Args:
        df: Full maintenance logs DataFrame
        total_budget_inr: Total budget in INR
        num_engineers: Number of available engineers (limits parallel jobs)

    Returns:
        dict with selected_machines, total_cost, downtime_saved_hours,
        revenue_recovered_inr, and unselected_machines
    """
    ranked = rank_machines(df)

    # Add repair cost and value (downtime saved)
    ranked["repair_cost"] = ranked.apply(
        lambda r: estimate_repair_cost(r["machine_type"], r["risk_level"]), axis=1
    )
    ranked["downtime_hours"] = ranked["risk_level"].map(DOWNTIME_SAVED_MAP).fillna(4.0)
    ranked["revenue_saved"]  = ranked["downtime_hours"] * REVENUE_PER_HOUR_INR
    ranked["value_ratio"]    = ranked["composite_score"] / ranked["repair_cost"]

    # Sort by value ratio (best bang per rupee)
    candidates = ranked.sort_values("value_ratio", ascending=False).reset_index(drop=True)

    selected       = []
    remaining      = total_budget_inr
    engineers_used = 0
    total_cost     = 0.0
    total_downtime = 0.0

    for _, row in candidates.iterrows():
        cost = row["repair_cost"]
        if remaining >= cost and engineers_used < num_engineers:
            selected.append({
                "machine_id":       row["machine_id"],
                "machine_name":     row["machine_name"],
                "machine_type":     row["machine_type"],
                "risk_level":       row["risk_level"],
                "composite_score":  row["composite_score"],
                "repair_cost_inr":  int(cost),
                "downtime_saved_h": row["downtime_hours"],
                "revenue_saved_inr":int(row["revenue_saved"]),
            })
            remaining      -= cost
            total_cost     += cost
            total_downtime += row["downtime_hours"]
            engineers_used += 1

    unselected = [
        r["machine_id"]
        for _, r in candidates.iterrows()
        if r["machine_id"] not in [s["machine_id"] for s in selected]
    ]

    return {
        "selected_machines":      selected,
        "total_machines_selected":len(selected),
        "total_cost_inr":         int(total_cost),
        "budget_remaining_inr":   int(remaining),
        "downtime_saved_hours":   round(total_downtime, 1),
        "revenue_recovered_inr":  int(total_downtime * REVENUE_PER_HOUR_INR),
        "engineers_needed":       engineers_used,
        "unselected_machines":    unselected,
    }
