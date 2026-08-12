"""
root_cause.py
--------------
Real FinOps alerting rarely starts at the leaf level ("EC2 / Platform /
us-east-1 is anomalous") -- it starts with a company-wide or team-wide
total spend alert, and the actual work is drilling down to find WHICH
service/team/region combination is driving it. This module does that
two-stage workflow:

  1. Aggregate the 60 leaf series into a single TOTAL daily spend series
     and run the same trend/seasonality-adjusted detector on it.
  2. When the aggregate is flagged anomalous on a given day, attribute
     the excess spend across leaf combinations: for each leaf, compute
     its own expected value (from its own baseline) vs. actual, rank by
     absolute excess, and report the minimal set of leaves that explain
     >=80% of the day's total excess (a Pareto-style attribution, which
     is what a human on-call engineer actually wants: "which 1-3 things
     do I look at first").

This also lets us check something the leaf-level evaluation in
detect_anomalies.py can't: does the attributed root cause actually match
the TRUE injected anomalous leaf on days when we know the ground truth?
"""

import sys
sys.path.insert(0, "/home/claude/finops_project/src")
import numpy as np
import pandas as pd
from scipy import stats

from detect_anomalies import SAME_WEEKDAY_WINDOW, MIN_WEEKDAY_PERIODS


def build_aggregate_series(df: pd.DataFrame) -> pd.DataFrame:
    agg = df.groupby("date", as_index=False)["daily_cost"].sum()
    agg = agg.sort_values("date").reset_index(drop=True)
    return agg


def detect_on_aggregate(agg: pd.DataFrame) -> pd.DataFrame:
    """Same trend-adjusted, same-weekday robust-z method as the leaf detector,
    applied to the single aggregate series."""
    agg = agg.copy()
    agg["day_of_week"] = agg["date"].dt.dayofweek

    def _trend_adjusted(costs):
        n = len(costs)
        if n < MIN_WEEKDAY_PERIODS:
            return np.nan, np.nan
        x = np.arange(n)
        try:
            slope, intercept, _, _ = stats.theilslopes(costs, x)
        except Exception:
            return np.nan, np.nan
        fitted = intercept + slope * x
        resid = costs - fitted
        mad = np.median(np.abs(resid - np.median(resid)))
        return intercept + slope * n, mad

    def _per_weekday(wg):
        wg = wg.copy()
        n = len(wg)
        expected = np.full(n, np.nan)
        mad = np.full(n, np.nan)
        costs = wg["daily_cost"].values
        for i in range(n):
            lo = max(0, i - SAME_WEEKDAY_WINDOW)
            hist = costs[lo:i]
            if len(hist) >= MIN_WEEKDAY_PERIODS:
                e, m = _trend_adjusted(hist)
                expected[i], mad[i] = e, m
        wg["baseline_expected"] = expected
        wg["baseline_mad"] = mad
        return wg

    agg = agg.groupby(agg["day_of_week"].values, group_keys=False).apply(_per_weekday)
    agg = agg.sort_values("date").reset_index(drop=True)
    mad_safe = agg["baseline_mad"].replace(0, np.nan)
    raw_z = (agg["daily_cost"] - agg["baseline_expected"]) / (1.4826 * mad_safe)
    testable = raw_z.notna()
    scale = stats.median_abs_deviation(raw_z[testable], scale="normal")
    agg["robust_z"] = raw_z / scale
    agg["flagged"] = (agg["robust_z"].abs() > 3) & testable
    return agg


def attribute_root_cause(df_scored: pd.DataFrame, target_date: pd.Timestamp, pareto_threshold: float = 0.80):
    """
    For a given date the aggregate detector flagged, rank leaf series by
    their own excess (actual - own baseline expected) and return the
    minimal set explaining >= pareto_threshold of the total excess.
    df_scored must be the LEAF-level scored dataframe (has baseline_median
    == expected value per leaf, from detect_anomalies.compute_robust_z_scores).
    """
    day_rows = df_scored[df_scored["date"] == target_date].copy()
    day_rows = day_rows.dropna(subset=["baseline_median"])
    day_rows["excess"] = day_rows["daily_cost"] - day_rows["baseline_median"]
    day_rows["abs_excess"] = day_rows["excess"].abs()

    total_excess = day_rows["excess"].sum()
    day_rows = day_rows.sort_values("abs_excess", ascending=False).reset_index(drop=True)

    if abs(total_excess) < 1e-6:
        return day_rows.iloc[0:0], total_excess

    day_rows["cum_excess_frac"] = day_rows["excess"].cumsum() / total_excess
    # find minimal prefix reaching pareto_threshold of the (signed) total excess
    n_needed = 1
    for i in range(len(day_rows)):
        if day_rows.loc[i, "cum_excess_frac"] >= pareto_threshold:
            n_needed = i + 1
            break
        n_needed = i + 1

    top_contributors = day_rows.iloc[:n_needed][
        ["service", "team", "region", "daily_cost", "baseline_median", "excess"]
    ]
    return top_contributors, total_excess


if __name__ == "__main__":
    df_scored = pd.read_csv("/home/claude/finops_project/data/billing_data_scored.csv", parse_dates=["date"])
    anomaly_log = pd.read_csv("/home/claude/finops_project/data/ground_truth_anomalies.csv", parse_dates=["start_date", "end_date"])

    df_raw = df_scored[["date", "service", "team", "region", "daily_cost"]].copy()
    agg = build_aggregate_series(df_raw)
    agg_scored = detect_on_aggregate(agg)

    n_flagged = agg_scored["flagged"].sum()
    print(f"Aggregate-level anomalies flagged: {n_flagged} / {agg_scored['robust_z'].notna().sum()} testable days")

    flagged_dates = agg_scored.loc[agg_scored["flagged"], "date"].tolist()

    # Validate root-cause attribution: for flagged aggregate days that
    # coincide with a KNOWN injected anomaly's start date, does the top
    # attributed leaf match the true injected leaf?
    hits, misses, checked = 0, 0, 0
    examples = []
    for _, a in anomaly_log.iterrows():
        # check if aggregate flagged anywhere in the first 5 days of the true anomaly window
        window = pd.date_range(a["start_date"], a["start_date"] + pd.Timedelta(days=4), freq="D")
        overlap = [d for d in window if d in flagged_dates]
        if not overlap:
            continue
        target_date = overlap[0]
        top, total_excess = attribute_root_cause(df_scored, target_date)
        checked += 1
        if len(top) > 0:
            top_match = (
                (top.iloc[0]["service"] == a["service"]) and
                (top.iloc[0]["team"] == a["team"]) and
                (top.iloc[0]["region"] == a["region"])
            )
            if top_match:
                hits += 1
            else:
                misses += 1
            if len(examples) < 3:
                examples.append((a, target_date, top, total_excess))

    print(f"\nRoot-cause attribution validation (aggregate anomaly near a TRUE injected event):")
    print(f"  Checked: {checked}   Top-attributed leaf matches true leaf: {hits}   Mismatch: {misses}")
    if checked > 0:
        print(f"  Attribution accuracy: {hits/checked:.1%}")

    print("\nExample attributions:")
    for a, target_date, top, total_excess in examples:
        print(f"\n  Aggregate anomaly on {target_date.date()} (true anomaly: {a['anomaly_type']} in "
              f"{a['service']}/{a['team']}/{a['region']}, started {a['start_date'].date()})")
        print(f"  Total excess spend that day: ${total_excess:,.0f}")
        print(f"  Top attributed contributor(s):")
        print(top.to_string(index=False))

    agg_scored.to_csv("/home/claude/finops_project/data/aggregate_scored.csv", index=False)
