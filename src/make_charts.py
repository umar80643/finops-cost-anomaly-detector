import sys
sys.path.insert(0, "/home/claude/finops_project/src")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({"font.size": 11, "figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False})

out_dir = "/home/claude/finops_project/outputs"
df = pd.read_csv("/home/claude/finops_project/data/billing_data_scored.csv", parse_dates=["date"])
anomaly_log = pd.read_csv("/home/claude/finops_project/data/ground_truth_anomalies.csv", parse_dates=["start_date", "end_date"])
agg_scored = pd.read_csv("/home/claude/finops_project/data/aggregate_scored.csv", parse_dates=["date"])

# ---------------------------------------------------------------
# Chart 1: aggregate spend over time with flagged anomaly days marked
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 5.5))
ax.plot(agg_scored["date"], agg_scored["daily_cost"], color="#374151", linewidth=1, alpha=0.85, label="Total daily spend")
ax.plot(agg_scored["date"], agg_scored["baseline_expected"], color="#60A5FA", linewidth=1.3, linestyle="--", label="Trend-adjusted expected baseline")
flagged = agg_scored[agg_scored["flagged"]]
ax.scatter(flagged["date"], flagged["daily_cost"], color="#DC2626", s=45, zorder=5, label="Flagged anomaly (aggregate level)")
ax.set_ylabel("Total daily cloud spend ($)")
ax.set_title("Company-Wide Daily Cloud Spend, with Flagged Anomalies", fontsize=13, fontweight="bold")
ax.legend(loc="upper left", fontsize=9, frameon=False)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(f"{out_dir}/01_aggregate_spend_timeline.png")
plt.close(fig)
print("Saved 01_aggregate_spend_timeline.png")

# ---------------------------------------------------------------
# Chart 2: calibration before/after (null z-score histograms)
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
null_z_raw = df.loc[~df["is_true_anomaly"] & df["robust_z_raw"].notna(), "robust_z_raw"]
null_z_calibrated = df.loc[~df["is_true_anomaly"] & df["robust_z"].notna(), "robust_z"]
x = np.linspace(-6, 6, 300)

ax = axes[0]
ax.hist(null_z_raw, bins=80, density=True, color="#DC2626", alpha=0.55, label=f"Raw z (mean={null_z_raw.mean():.2f}, std={null_z_raw.std():.2f})")
ax.plot(x, stats.norm.pdf(x), color="#111827", linewidth=1.5, linestyle="--", label="Theoretical N(0,1)")
ax.set_title("Before Calibration\n(after fixing seasonality+trend bugs)", fontsize=11, fontweight="bold")
ax.set_xlabel("z-score on known-null (non-anomalous) points")
ax.legend(fontsize=8.5, frameon=False)
ax.grid(alpha=0.2)

ax = axes[1]
ax.hist(null_z_calibrated, bins=80, density=True, color="#059669", alpha=0.55, label=f"Calibrated z (mean={null_z_calibrated.mean():.2f}, std={null_z_calibrated.std():.2f})")
ax.plot(x, stats.norm.pdf(x), color="#111827", linewidth=1.5, linestyle="--", label="Theoretical N(0,1)")
ax.set_title("After Empirical Variance Calibration", fontsize=11, fontweight="bold")
ax.set_xlabel("z-score on known-null (non-anomalous) points")
ax.legend(fontsize=8.5, frameon=False)
ax.grid(alpha=0.2)

fig.suptitle("Is the Null Distribution Actually N(0,1)? (required for p-values to be trustworthy)", fontsize=12.5, fontweight="bold", y=1.03)
fig.tight_layout()
fig.savefig(f"{out_dir}/02_calibration_check.png", bbox_inches="tight")
plt.close(fig)
print("Saved 02_calibration_check.png")

# ---------------------------------------------------------------
# Chart 3: precision/recall comparison across the 3 debugging stages
# ---------------------------------------------------------------
stages = [
    ("Buggy v1\n(plain calendar window)", 0.257, 0.282),
    ("Buggy v2\n(day-of-week fix only,\nsmall window)", 0.162, 0.657),
    ("Final\n(trend+seasonal+\nvariance calibrated)", 0.557, 0.662),
]
fig, ax = plt.subplots(figsize=(8, 5.5))
x_pos = np.arange(len(stages))
width = 0.35
precisions = [s[1] for s in stages]
recalls = [s[2] for s in stages]
ax.bar(x_pos - width/2, precisions, width, label="Precision", color="#2563EB")
ax.bar(x_pos + width/2, recalls, width, label="Recall", color="#9CA3AF")
for i, (p, r) in enumerate(zip(precisions, recalls)):
    ax.text(i - width/2, p + 0.02, f"{p:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.text(i + width/2, r + 0.02, f"{r:.2f}", ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x_pos)
ax.set_xticklabels([s[0] for s in stages], fontsize=9)
ax.set_ylabel("Score")
ax.set_ylim(0, 0.85)
ax.set_title("Detection Quality Across Debugging Stages\n(naive |z|>3 threshold, same ground truth throughout)", fontsize=12, fontweight="bold")
ax.legend(fontsize=9, frameon=False)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(f"{out_dir}/03_debugging_progression.png")
plt.close(fig)
print("Saved 03_debugging_progression.png")

# ---------------------------------------------------------------
# Chart 4: root-cause attribution example (waterfall-style bar)
# ---------------------------------------------------------------
sys.path.insert(0, "/home/claude/finops_project/src")
from root_cause import attribute_root_cause

example_date = pd.Timestamp("2024-06-23")  # the multi-contributor example from root_cause.py output
top, total_excess = attribute_root_cause(df, example_date)

fig, ax = plt.subplots(figsize=(8, 5))
labels = [f"{r.service}\n{r.team}\n{r.region}" for r in top.itertuples()]
excess_vals = top["excess"].values
colors_bar = ["#DC2626" if v == max(excess_vals) else "#F59E0B" for v in excess_vals]
bars = ax.bar(labels, excess_vals, color=colors_bar)
for b, v in zip(bars, excess_vals):
    ax.text(b.get_x() + b.get_width()/2, v + 3, f"${v:,.0f}", ha="center", fontsize=9, fontweight="bold")
ax.set_ylabel("Excess spend vs. own baseline ($)")
ax.set_title(f"Root-Cause Attribution Example: {example_date.date()}\nTotal aggregate excess: ${total_excess:,.0f}", fontsize=12, fontweight="bold")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(f"{out_dir}/04_root_cause_example.png")
plt.close(fig)
print("Saved 04_root_cause_example.png")

# ---------------------------------------------------------------
# Chart 5: cost avoidance by anomaly type + alert fatigue comparison
# ---------------------------------------------------------------
avoidance = pd.read_csv(f"{out_dir}/_cost_avoidance.csv")
fatigue = pd.read_csv(f"{out_dir}/_alert_fatigue.csv", index_col=0)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

ax = axes[0]
by_type = avoidance.groupby("anomaly_type")["cost_avoided"].sum().sort_values(ascending=True)
colors_type = {"forgotten_resource": "#DC2626", "slow_leak": "#D97706", "runaway_spike": "#2563EB"}
bar_colors = [colors_type[t] for t in by_type.index]
ax.barh(by_type.index, by_type.values, color=bar_colors)
for i, v in enumerate(by_type.values):
    ax.text(v + 200, i, f"${v:,.0f}", va="center", fontsize=9, fontweight="bold")
ax.set_xlabel("Total cost avoided ($)")
ax.set_title(f"Cost Avoided by Early Detection\n(total: ${avoidance['cost_avoided'].sum():,.0f} across {len(avoidance)} events)", fontsize=11.5, fontweight="bold")
ax.grid(axis="x", alpha=0.25)

ax = axes[1]
methods = fatigue.index.tolist()
alert_counts = fatigue["alerts_per_year"].astype(float).values
analyst_costs = fatigue["analyst_cost_per_year"].astype(float).values
x_pos = np.arange(len(methods))
bars = ax.bar(x_pos, alert_counts, color=["#9CA3AF", "#2563EB"], width=0.5)
for i, (a, c) in enumerate(zip(alert_counts, analyst_costs)):
    ax.text(i, a + 8, f"{a:.0f} alerts/yr\n(${c:,.0f}/yr triage)", ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x_pos)
ax.set_xticklabels([m.replace(" (", "\n(") for m in methods], fontsize=9)
ax.set_ylabel("Alerts per year")
ax.set_title("Alert Fatigue: Naive vs. BH-Corrected", fontsize=12, fontweight="bold")
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(f"{out_dir}/05_business_impact.png")
plt.close(fig)
print("Saved 05_business_impact.png")

print("\nAll charts generated.")
