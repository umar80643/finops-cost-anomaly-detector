"""
generate_data.py
-----------------
Simulates 2 years of daily AWS-style billing data across a
(service x team x region) grid -- the same shape real AWS Cost Explorer /
Cost and Usage Report (CUR) data comes in.

WHY SYNTHETIC: real cloud billing exports are account-specific and not
publicly downloadable in a form this environment can reach. As in
project 1, we build a population with a KNOWN ground truth (here:
exactly which day/dimension-combo each injected anomaly starts and
ends) so detection quality can be measured against a real answer key,
not eyeballed on a chart.

DIMENSIONS:
  5 services x 4 teams x 3 regions = 60 independent daily cost series,
  730 days each (43,800 rows total).

EACH SERIES HAS:
  - a baseline spend level (varies by service -- EC2/RDS cost more than
    CloudWatch, e.g.)
  - weekly seasonality (compute services dip on weekends; storage/RDS
    don't, matching real cloud spend patterns)
  - slow organic growth trend (~15-40% over 2 years, varies by team)
  - lognormal-ish daily noise

THREE INJECTED ANOMALY TYPES (the real FinOps failure modes this
project is built to catch):
  1. "forgotten_resource" -- a step change that jumps spend up and holds
     it there for N days (e.g. an idle EC2 instance nobody terminated).
  2. "runaway_spike"      -- a short, large multiplicative spike lasting
     1-3 days then returning to baseline (e.g. a Lambda retry storm).
  3. "slow_leak"          -- a gradual linear ramp over ~30 days that
     does NOT revert (e.g. silently growing cross-region data transfer).
"""

import numpy as np
import pandas as pd

RNG_SEED = 7
N_DAYS = 730
SERVICES = ["EC2", "S3", "Lambda", "RDS", "EBS"]
TEAMS = ["Platform", "DataEng", "ML", "Growth"]
REGIONS = ["us-east-1", "us-west-2", "eu-west-1"]

# rough relative daily cost levels, $ (before noise/trend), realistic-ish ratios
SERVICE_BASE_COST = {"EC2": 850, "S3": 220, "Lambda": 90, "RDS": 480, "EBS": 140}
# compute-ish services dip on weekends (dev/test workloads scale down); storage doesn't
WEEKEND_DIP_SERVICES = {"EC2": 0.75, "Lambda": 0.65, "RDS": 0.90, "EBS": 0.95, "S3": 1.0}


def generate_billing_data(seed: int = RNG_SEED):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=N_DAYS, freq="D")
    is_weekend = dates.weekday.isin([5, 6])

    rows = []
    anomaly_log = []  # ground truth: one row per injected anomaly event

    combo_id = 0
    for service in SERVICES:
        for team in TEAMS:
            for region in REGIONS:
                combo_id += 1
                # per-combo scale factor: teams/regions don't spend identically
                team_scale = rng.uniform(0.5, 1.8)
                region_scale = {"us-east-1": 1.3, "us-west-2": 1.0, "eu-west-1": 0.75}[region]
                base_level = SERVICE_BASE_COST[service] * team_scale * region_scale / len(TEAMS)

                # organic growth trend over 2 years
                total_growth = rng.uniform(1.10, 1.45)
                trend = np.linspace(1.0, total_growth, N_DAYS)

                weekend_mult = np.where(is_weekend, WEEKEND_DIP_SERVICES[service], 1.0)

                noise = rng.lognormal(mean=0, sigma=0.09, size=N_DAYS)

                daily_cost = base_level * trend * weekend_mult * noise

                # --- inject 0-2 anomaly events into this series ---
                n_anomalies = rng.choice([0, 0, 0, 1, 1, 2], size=1)[0]  # most series stay clean
                for _ in range(n_anomalies):
                    anomaly_type = rng.choice(["forgotten_resource", "runaway_spike", "slow_leak"])
                    start = rng.integers(60, N_DAYS - 60)

                    if anomaly_type == "forgotten_resource":
                        duration = rng.integers(10, 45)
                        magnitude = rng.uniform(0.4, 1.5)  # +40% to +150% step up
                        end = min(start + duration, N_DAYS - 1)
                        daily_cost[start:end] *= (1 + magnitude)

                    elif anomaly_type == "runaway_spike":
                        duration = rng.integers(1, 4)
                        magnitude = rng.uniform(2.0, 6.0)  # 2x-6x spike
                        end = min(start + duration, N_DAYS - 1)
                        daily_cost[start:end] *= (1 + magnitude)

                    elif anomaly_type == "slow_leak":
                        duration = rng.integers(20, 40)
                        end_magnitude = rng.uniform(0.5, 1.3)
                        end = min(start + duration, N_DAYS - 1)
                        ramp = np.linspace(0, end_magnitude, end - start)
                        daily_cost[start:end] *= (1 + ramp)
                        # slow_leak does NOT revert -- cost stays elevated after ramp

                    anomaly_log.append({
                        "service": service, "team": team, "region": region,
                        "anomaly_type": anomaly_type,
                        "start_date": dates[start], "end_date": dates[min(end, N_DAYS - 1)],
                        "start_day_idx": start, "end_day_idx": min(end, N_DAYS - 1),
                    })

                for i, d in enumerate(dates):
                    rows.append({
                        "date": d, "service": service, "team": team, "region": region,
                        "daily_cost": round(daily_cost[i], 2),
                    })

    df = pd.DataFrame(rows)
    anomaly_df = pd.DataFrame(anomaly_log)

    # Build a day-level ground truth flag per (service,team,region,date) for
    # easy precision/recall scoring later.
    df["is_true_anomaly"] = False
    df = df.set_index(["service", "team", "region", "date"])
    for _, a in anomaly_df.iterrows():
        date_range = pd.date_range(a["start_date"], a["end_date"], freq="D")
        idx = pd.MultiIndex.from_product(
            [[a["service"]], [a["team"]], [a["region"]], date_range]
        )
        idx = idx.intersection(df.index)
        df.loc[idx, "is_true_anomaly"] = True
    df = df.reset_index()

    return df, anomaly_df


if __name__ == "__main__":
    df, anomaly_df = generate_billing_data()
    out_dir = "/home/claude/finops_project/data"
    df.to_csv(f"{out_dir}/billing_data.csv", index=False)
    anomaly_df.to_csv(f"{out_dir}/ground_truth_anomalies.csv", index=False)

    print(f"Billing rows: {len(df):,} across {df.groupby(['service','team','region']).ngroups} series")
    print(f"Injected anomaly events: {len(anomaly_df)}")
    print(anomaly_df["anomaly_type"].value_counts())
    print(f"\nDay-level anomaly rate: {df['is_true_anomaly'].mean():.2%}")
    print(f"\nTotal daily spend range: ${df.groupby('date')['daily_cost'].sum().min():,.0f} - "
          f"${df.groupby('date')['daily_cost'].sum().max():,.0f}")
