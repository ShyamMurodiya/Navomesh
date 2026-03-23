"""
Scheduler: Ranks machines by failure risk and returns prioritized maintenance schedule.
Uses rule-based scoring + ML feature weighting.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import List, Dict


# Risk level numeric mapping
RISK_SCORE = {"Low": 1, "Medium": 3, "High": 5}

# Failure type severity multiplier
FAILURE_SEVERITY = {
    "No Failure":              1.0,
    "Tool Wear Failure":       2.0,
    "Heat Dissipation Failure":2.5,
    "Power Failure":           3.0,
    "Overstrain Failure":      3.5,
    "Random Failures":         4.0,
}


def compute_risk_score(row: pd.Series) -> float:
    """
    Compute a composite risk score for a single machine snapshot.
    Factors:
    - Risk level (1-5)
    - Failure type severity (1-4)
    - Tool wear % (normalized 0-1)
    - Temperature delta above baseline (scaled)
    - Vibration level
    - Operating hours (long = higher risk)
    """
    base         = RISK_SCORE.get(str(row.get("risk_level", "Low")), 1)
    severity     = FAILURE_SEVERITY.get(str(row.get("failure_type", "No Failure")), 1.0)
    tool_wear    = min(float(row.get("tool_wear_min", 0)) / 300.0, 1.0)
    temp_delta   = max(float(row.get("process_temperature_k", 310)) - 305, 0) / 60.0
    vibration    = min(float(row.get("vibration_mms", 0)) / 20.0, 1.0)
    op_hours     = min(float(row.get("operating_hours", 0)) / 5000.0, 1.0)

    score = (
        base        * 0.30 +
        severity    * 0.25 +
        tool_wear   * 0.20 +
        temp_delta  * 0.10 +
        vibration   * 0.10 +
        op_hours    * 0.05
    ) * 20   # scale to 0-100

    return round(min(score, 100), 1)


def get_latest_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Return the most recent row per machine."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return (
        df.sort_values("timestamp")
          .groupby("machine_id")
          .last()
          .reset_index()
    )


def rank_machines(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank all machines by computed risk score descending.
    Returns DataFrame with added 'composite_score' and 'rank' columns.
    """
    latest = get_latest_snapshot(df)
    latest["composite_score"] = latest.apply(compute_risk_score, axis=1)
    latest = latest.sort_values("composite_score", ascending=False).reset_index(drop=True)
    latest["rank"] = range(1, len(latest) + 1)
    return latest


def get_maintenance_schedule(df: pd.DataFrame) -> List[Dict]:
    """
    Return a prioritized maintenance schedule as list of dicts.
    Each dict contains machine info, risk score, and recommended action.
    """
    ranked = rank_machines(df)
    schedule = []

    for _, row in ranked.iterrows():
        score = row["composite_score"]
        if score >= 70:
            action = "IMMEDIATE: Stop machine and perform emergency maintenance."
            priority = "P1 - Critical"
        elif score >= 45:
            action = "URGENT: Schedule maintenance within 24 hours."
            priority = "P2 - High"
        elif score >= 25:
            action = "PLANNED: Schedule maintenance this week."
            priority = "P3 - Medium"
        else:
            action = "ROUTINE: Include in next planned maintenance cycle."
            priority = "P4 - Low"

        schedule.append({
            "rank":              int(row["rank"]),
            "machine_id":        row["machine_id"],
            "machine_name":      row["machine_name"],
            "machine_type":      row["machine_type"],
            "location":          row["location"],
            "risk_level":        row["risk_level"],
            "composite_score":   score,
            "failure_type":      row["failure_type"],
            "operating_hours":   int(row.get("operating_hours", 0)),
            "priority":          priority,
            "recommended_action":action,
            "last_maintenance":  str(row.get("last_maintenance", "Unknown")),
        })

    return schedule
