"""
business_impact.py
-------------------
Two dollar-denominated questions a detection accuracy table (precision/
recall) doesn't answer on its own:

  1. COST AVOIDANCE: if we detect an anomaly N days after it starts
     instead of letting it run to the end of a billing cycle (~30 days,
     the realistic status quo without any monitoring), how much spend
     does early detection avoid? This uses each injected anomaly's OWN
     ground-truth excess-spend trajectory, so it's the same "oracle
     evaluation" technique used in project 1's business-impact script.

  2. ALERT FATIGUE: the naive detector flags more points than the BH
     detector, but how much analyst time does that actually cost, and is
     the extra recall worth it? We convert flagged-point counts into a
     rough "analyst-hours per year" figure using a standard 15-minutes-
     per-alert triage assumption.
"""

import sys
sys.path.insert(0, "/home/claude/finops_project/src")
import numpy as np
import pandas as pd

MINUTES_PER_ALERT_TRIAGE = 15
ANALYST_HOURLY_COST = 75  # fully loaded cost, $/hour
STATUS_QUO_DETECTION_LAG_DAYS = 30  # assume no monitoring = caught at month-end billing review


def compute_cost_avoidance(df_scored: pd.DataFrame, anomaly_log: pd.DataFrame, flagged_col: str):
    """
    For each injected anomaly, find the first day (after its start) that
    the detector flagged that specific leaf series. Compare the actual
    excess spend accumulated up to that detection day vs. the excess that
    would have accumulated if left unnoticed until the status-quo lag.
    """
    results = []
    for _, a in anomaly_log.iterrows():
        leaf = df_scored[
            (df_scored["service"] == a["service"]) &
            (df_scored["team"] == a["team"]) &
            (df_scored["region"] == a["region"])
        ].sort_values("date").reset_index(drop=True)

        window = leaf[(leaf["date"] >= a["start_date"])]
        if window.empty or window["baseline_median"].isna().all():
            continue

        window = window.copy()
        window["excess"] = (window["daily_cost"] - window["baseline_median"]).clip(lower=0)
        window["cum_excess"] = window["excess"].cumsum()

        flagged_days = window[window[flagged_col]]
        detected_day_offset = None
        if not flagged_days.empty:
            detected_day_offset = (flagged_days.iloc[0]["date"] - a["start_date"]).days

        true_duration = (a["end_date"] - a["start_date"]).days + 1
        # "left unnoticed" scenario: runs for min(true_duration, status quo lag)
        # (can't accumulate more excess than the anomaly actually had)
        status_quo_days = min(true_duration, STATUS_QUO_DETECTION_LAG_DAYS)
        excess_if_undetected = window.iloc[:status_quo_days]["excess"].sum() if len(window) >= 1 else 0.0

        if detected_day_offset is not None:
            caught_days = min(detected_day_offset + 1, len(window))
            excess_if_detected = window.iloc[:caught_days]["excess"].sum()
        else:
            # never detected within this anomaly's actual window -- treat as
            # running its full true duration (worse than status quo lag if
            # the anomaly outlives 30 days, e.g. an undetected slow_leak)
            excess_if_detected = window["excess"].sum()

        cost_avoided = excess_if_undetected - excess_if_detected if detected_day_offset is not None else \
            (excess_if_undetected - window["excess"].sum())

        results.append({
            "anomaly_type": a["anomaly_type"], "service": a["service"], "team": a["team"], "region": a["region"],
            "detected": detected_day_offset is not None,
            "detection_lag_days": detected_day_offset,
            "excess_if_undetected_30d": excess_if_undetected,
            "excess_if_detected": excess_if_detected,
            "cost_avoided": cost_avoided,
        })
    return pd.DataFrame(results)


def compute_alert_fatigue(df_scored: pd.DataFrame):
    n_days_covered = df_scored["date"].nunique()
    years_covered = n_days_covered / 365.25

    fatigue = {}
    for col, label in [("flagged_naive", "Naive (|z|>3, no correction)"), ("flagged_bh", "BH-corrected (q=0.10)")]:
        n_flagged = int(df_scored[col].sum())
        n_flagged_per_year = n_flagged / years_covered
        analyst_hours_per_year = n_flagged_per_year * MINUTES_PER_ALERT_TRIAGE / 60
        analyst_cost_per_year = analyst_hours_per_year * ANALYST_HOURLY_COST
        fatigue[label] = {
            "total_alerts": n_flagged,
            "alerts_per_year": round(n_flagged_per_year, 1),
            "analyst_hours_per_year": round(analyst_hours_per_year, 1),
            "analyst_cost_per_year": round(analyst_cost_per_year, 2),
        }
    return fatigue


if __name__ == "__main__":
    df_scored = pd.read_csv("/home/claude/finops_project/data/billing_data_scored.csv", parse_dates=["date"])
    anomaly_log = pd.read_csv("/home/claude/finops_project/data/ground_truth_anomalies.csv", parse_dates=["start_date", "end_date"])

    print("=== Cost avoidance: BH-corrected detector ===")
    avoidance_bh = compute_cost_avoidance(df_scored, anomaly_log, "flagged_bh")
    print(avoidance_bh[["anomaly_type", "detected", "detection_lag_days", "cost_avoided"]].to_string(index=False))
    total_avoided_bh = avoidance_bh["cost_avoided"].sum()
    detection_rate = avoidance_bh["detected"].mean()
    print(f"\nTotal cost avoided across {len(avoidance_bh)} injected anomalies: ${total_avoided_bh:,.0f}")
    print(f"Detection rate (caught at all within its own window): {detection_rate:.1%}")
    median_lag = avoidance_bh.loc[avoidance_bh["detected"], "detection_lag_days"].median()
    print(f"Median detection lag (when caught): {median_lag:.0f} days")

    print("\n=== Alert fatigue: naive vs BH-corrected ===")
    fatigue = compute_alert_fatigue(df_scored)
    fatigue_df = pd.DataFrame(fatigue).T
    print(fatigue_df.to_string())

    avoidance_bh.to_csv("/home/claude/finops_project/outputs/_cost_avoidance.csv", index=False)
    fatigue_df.to_csv("/home/claude/finops_project/outputs/_alert_fatigue.csv")
    print("\nSaved business impact tables.")
