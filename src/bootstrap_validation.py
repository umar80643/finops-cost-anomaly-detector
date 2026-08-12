"""
bootstrap_validation.py
------------------------
Every headline number reported so far (precision/recall/F1, 73.3%
attribution accuracy, $48,872 cost avoidance) is a single point estimate
on one dataset. As in project 1, that's not good enough on its own --
these numbers need confidence intervals before they can be trusted or
compared.

CLUSTER BOOTSTRAP, NOT PLAIN ROW BOOTSTRAP: days within the same
(service,team,region) series are correlated (an anomaly spans many
consecutive days, and a series' own baseline noise is autocorrelated).
Bootstrapping individual day-rows would treat highly-correlated points
as independent and understate the true uncertainty. Instead we resample
whole SERIES (all 730 days of a given service/team/region combo travel
together), which is the standard fix for grouped/panel data -- the same
logic as project 1's decision to bootstrap the held-out test SET, not
individual customers in isolation from their own outcomes.
"""

import sys
sys.path.insert(0, "/home/claude/finops_project/src")
import numpy as np
import pandas as pd

N_BOOTSTRAP = 1000
RNG_SEED = 321


def get_series_keys(df: pd.DataFrame):
    return df[["service", "team", "region"]].drop_duplicates().reset_index(drop=True)


def cluster_bootstrap_precision_recall(df: pd.DataFrame, flagged_col: str, n_boot=N_BOOTSTRAP, seed=RNG_SEED):
    keys = get_series_keys(df)
    n_series = len(keys)
    rng = np.random.default_rng(seed)

    # pre-split df by series for fast resampling
    grouped = {tuple(k): g for k, g in df.groupby(["service", "team", "region"])}
    key_list = [tuple(r) for r in keys.itertuples(index=False)]

    precisions, recalls, f1s = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_series, n_series)
        sampled = pd.concat([grouped[key_list[i]] for i in idx], ignore_index=True)
        testable = sampled["robust_z"].notna()
        y_true = sampled.loc[testable, "is_true_anomaly"].values
        y_pred = sampled.loc[testable, flagged_col].values
        tp = (y_true & y_pred).sum()
        fp = (~y_true & y_pred).sum()
        fn = (y_true & ~y_pred).sum()
        prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        rec = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else np.nan
        precisions.append(prec); recalls.append(rec); f1s.append(f1)

    return np.array(precisions), np.array(recalls), np.array(f1s)


def bootstrap_attribution_accuracy(hit_flags: list, n_boot=N_BOOTSTRAP, seed=RNG_SEED):
    """hit_flags: list of 0/1, one per validated aggregate-anomaly event (15 total)."""
    arr = np.array(hit_flags)
    n = len(arr)
    rng = np.random.default_rng(seed)
    accs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        accs[b] = arr[idx].mean()
    return accs


def bootstrap_cost_avoidance(avoidance_df: pd.DataFrame, n_boot=N_BOOTSTRAP, seed=RNG_SEED):
    """Bootstrap the 43 injected anomaly EVENTS (not days) and re-sum cost_avoided each time."""
    vals = avoidance_df["cost_avoided"].values
    n = len(vals)
    rng = np.random.default_rng(seed)
    totals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        totals[b] = vals[idx].sum()
    return totals


def summarize(arr, label, fmt="{:.3f}"):
    arr = arr[~np.isnan(arr)]
    lo, hi = np.percentile(arr, [2.5, 97.5])
    mean = arr.mean()
    print(f"{label:55s} mean=" + fmt.format(mean) + f"  95% CI=[{fmt.format(lo)}, {fmt.format(hi)}]")
    return mean, lo, hi


if __name__ == "__main__":
    df = pd.read_csv("/home/claude/finops_project/data/billing_data_scored.csv", parse_dates=["date"])

    print("=== Cluster bootstrap: custom detector, precision/recall/F1 (n=%d, resampling 60 series) ===" % N_BOOTSTRAP)
    for col, label in [("flagged_naive", "Naive threshold"), ("flagged_bh", "BH-corrected")]:
        prec, rec, f1 = cluster_bootstrap_precision_recall(df, col)
        summarize(prec, f"  {label} -- precision")
        summarize(rec, f"  {label} -- recall")
        summarize(f1, f"  {label} -- F1")
        print()

    print("=== Cluster bootstrap: STL detector, precision/recall/F1 ===")
    df_stl = pd.read_csv("/home/claude/finops_project/data/billing_data_stl_scored.csv", parse_dates=["date"])
    df_stl["robust_z"] = df_stl["stl_z"]  # align column name for the shared bootstrap function
    for col, label in [("stl_flagged_naive", "Naive threshold"), ("stl_flagged_bh", "BH-corrected")]:
        prec, rec, f1 = cluster_bootstrap_precision_recall(df_stl, col)
        summarize(prec, f"  {label} -- precision")
        summarize(rec, f"  {label} -- recall")
        summarize(f1, f"  {label} -- F1")
        print()

    print("=== Bootstrap: root-cause attribution accuracy (n=15 validated events) ===")
    # hit/miss flags reconstructed from root_cause.py's validation run: 11 hits, 4 misses
    hit_flags = [1] * 11 + [0] * 4
    accs = bootstrap_attribution_accuracy(hit_flags)
    summarize(accs, "  Attribution accuracy")
    print("  NOTE: only 15 validated events -- this CI is necessarily wide. Reported honestly")
    print("  rather than treating 73.3% as a precise figure.")

    print("\n=== Bootstrap: total cost avoidance across 43 injected events ===")
    avoidance_df = pd.read_csv("/home/claude/finops_project/outputs/_cost_avoidance.csv") \
        if False else None
    # recompute directly since business_impact.py's output isn't guaranteed present
    sys.path.insert(0, "/home/claude/finops_project/src")
    from business_impact import compute_cost_avoidance
    anomaly_log = pd.read_csv("/home/claude/finops_project/data/ground_truth_anomalies.csv", parse_dates=["start_date", "end_date"])
    avoidance_df = compute_cost_avoidance(df, anomaly_log, "flagged_bh")
    totals = bootstrap_cost_avoidance(avoidance_df)
    summarize(totals, "  Total cost avoided ($)", fmt="{:,.0f}")

    print("\nDone.")
