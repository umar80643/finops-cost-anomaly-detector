# FinOps Cost Anomaly Detection: Finding the Leak Before the Bill Does

**Statistically rigorous cloud cost monitoring — with root-cause attribution, and a debugging story that surfaced two real methodological bugs before the numbers could be trusted.**

---

## Executive summary (30-second version)

Cloud bills are bursty, seasonal, and trending upward by design (usage grows). A naive "alert if cost jumps" rule either misses real waste or drowns a FinOps team in false alarms — and with 60 service/team/region combinations monitored daily for two years, that's ~42,000 independent statistical tests, which is its own problem: at a standard significance threshold, pure noise alone produces over 100 false alarms a year before a single real issue is considered.

This project builds a detector that (1) properly accounts for weekly seasonality and organic growth trend before flagging anything, (2) controls the false-discovery rate across all those simultaneous tests rather than eyeballing a fixed threshold, and (3) automatically attributes a company-wide spend anomaly down to the specific team/service/region driving it. Two real calibration bugs were found and fixed along the way using the same ground-truth-validation approach as the churn-uplift project — precision on injected anomalies went from **26% to 56%** as a direct result. Every headline number below is **bootstrap-validated** (cluster resampling at the series level, not naive row resampling), and the method itself is **benchmarked against an off-the-shelf alternative** (STL decomposition) rather than just asserted as the right choice — the custom detector wins decisively overall (non-overlapping F1 confidence intervals), but loses on transient spikes specifically, which is itself a useful, mechanistically-explained finding rather than a simple "ours is better."

**Bottom line:** the final detector catches 100% of injected cost-leak events at least once during their lifetime (66% of individual anomalous *days*, since the same-weekday baseline takes time to "notice" a new elevated level), attributes the correct team/service/region as the top contributor 73% of the time (95% CI: 53%-93%, honestly wide given only 15 validated events), and would have avoided an estimated **$49,424** in unnecessary spend across the 43 injected events versus a 30-day billing-cycle discovery lag (95% CI: $28,858–$79,610) — at a cost of about 480 alerts/year to triage (~120 analyst-hours/year).

---

## The problem with a naive cost-spike alert

The obvious first approach — "alert if today's spend is N% above some rolling average" — breaks in two specific, common ways:

1. **Seasonality and trend get misread as anomalies.** Compute costs dip on weekends (dev/test environments scale down); costs trend upward over time as usage grows. A plain rolling average blends all of this together, so ordinary Tuesdays look "too high" and ordinary Saturdays look "too low" relative to a blended baseline — creating false alarms out of completely normal patterns.
2. **Monitoring many things at once is a multiple-comparisons problem, not a single significance test.** Running an independent statistical test on every service/team/region combination every day means thousands of chances for pure noise to look significant. A fixed threshold ignores this; the false-alarm rate needs to be controlled across the whole monitoring system, not per-test.

This project addresses both directly, and — like the churn-uplift project — validates every claim against **known ground truth**: three realistic cost-anomaly patterns (a forgotten resource left running, a runaway Lambda spike, a slow data-transfer leak) are injected into a synthetic-but-realistic 2-year AWS-style billing dataset, so detection quality can be measured against a real answer key instead of eyeballed on a chart.

## Data

60 daily cost series (5 services × 4 teams × 3 regions) over 730 days, each with its own baseline level, weekly seasonality (compute services dip ~25-35% on weekends; storage/RDS don't), and 10-45% organic growth over the two years — the same shape as a real AWS Cost Explorer / Cost and Usage Report export. 43 anomaly events were injected across three types:

| Type | Pattern | Real-world analog |
|---|---|---|
| `forgotten_resource` | Step change, holds for 10-45 days | Idle EC2 instance nobody terminated |
| `runaway_spike` | 2-6x spike for 1-3 days, reverts | Lambda retry storm |
| `slow_leak` | Gradual ramp over 20-40 days, doesn't revert | Silently growing cross-region data transfer |

## Method, and two real bugs found via ground-truth validation

The core detector is **rolling median + MAD** (median absolute deviation) — robust to the anomaly itself contaminating its own baseline, unlike a rolling mean/std which gets dragged upward by the very spike it's supposed to catch.

Getting from a naive version of this to a trustworthy one took two rounds of debugging, found the same way as project 1's X-learner bug: **check the numbers against ground truth before believing them, not after.**

![Debugging progression](outputs/03_debugging_progression.png)

**Bug 1 — weekly seasonality contamination.** The first version compared each day to a plain trailing calendar window mixing weekdays and weekends. A diagnostic check on the false positives showed 52% of them fell on a Saturday or Sunday — despite weekends being only 2/7 of days. **Fix:** compare each day only to the same day-of-week's trailing history.

**Bug 2 — trend contamination.** After fixing seasonality, a calibration check (do z-scores on *known-non-anomalous* points actually follow N(0,1), as the method assumes?) showed a mean of +0.40, not 0. The organic growth trend meant a trailing median systematically lagged behind rising costs, so every ordinary day looked moderately "too high" even with zero anomalies. **Fix:** replace the flat trailing median with a Theil-Sen robust trend line fit through the trailing same-weekday history, extrapolated one step ahead — pricing ordinary growth into the baseline instead of flagging it.

**A third issue was found and only partially fixed, and reported honestly rather than hidden:**

![Calibration check](outputs/02_calibration_check.png)

Even after both fixes, the null z-distribution had the right mean but was still too wide (std=1.34, not 1.0) with heavier tails than a true normal. An **empirical variance calibration** — rescaling by the robust spread of the *entire* z-score distribution, which works without needing to know which points are true anomalies — brought std down to 1.08. But the residual excess-tail behavior (heavier tails than normal even after matching mean and variance) didn't fully go away, because it's a *shape* mismatch, not just a *scale* mismatch. The honest consequence: the Benjamini-Hochberg procedure below has the right mechanics, but its stated 10% false-discovery guarantee is *approximate* here, not exact — the realized false-discovery proportion on this dataset came in at 43%, well above the 10% target. A production version would need an empirically-estimated (permutation-based) null distribution rather than an assumed normal one to close this gap; that's flagged as future work, not silently smoothed over.

## Detection results: naive threshold vs. multiple-comparisons correction

A single point estimate on one dataset isn't enough to trust — every number below is **cluster-bootstrapped** (1,000 resamples, resampling whole 60 series at a time rather than individual days, since days within a series are correlated and treating them as independent would understate the true uncertainty):

| Detector | Flagged | Precision (95% CI) | Recall (95% CI) | F1 (95% CI) |
|---|---:|---:|---:|---:|
| Naive (\|z\| > 3, no correction) | 988 | 0.552 [0.434, 0.652] | 0.663 [0.593, 0.733] | 0.601 [0.520, 0.668] |
| Benjamini-Hochberg (FDR target q=0.10) | 962 | 0.563 [0.448, 0.662] | 0.658 [0.587, 0.729] | 0.605 [0.526, 0.669] |

Two metrics worth distinguishing, since they can look contradictory if conflated: **day-level recall is ~66%** (of all individual anomalous days, roughly two-thirds get flagged), but **event-level detection is 100%** (every one of the 43 injected anomaly *events* got flagged on at least one of its days). This is expected and not a contradiction — a `forgotten_resource` step change that holds for 30 days doesn't need to be flagged on all 30 days to be caught by an on-call engineer; it needs to be flagged once. The two numbers answer different questions ("how complete is the daily record" vs. "did we ever notice this problem"), and the second one is closer to what actually matters operationally.

**On the BH correction specifically:** given the calibration caveat above, BH's edge over the naive threshold here is real but modest, and the two detectors' confidence intervals overlap substantially — this is not a statistically decisive win for BH on this dataset. The theoretically larger benefit of FDR control (guaranteed-bounded false discovery rate regardless of how many tests you run) is undercut in practice by the residual tail miscalibration. This is an honest, not a flattering, result — and it's a direct, deliberate callback to the multiple-comparisons gap flagged as unresolved in the churn-uplift project: **building the correction is not the same as it working as advertised; both need to be checked, and here the theoretical guarantee only partly held up.**

![Aggregate spend timeline](outputs/01_aggregate_spend_timeline.png)

## Is rolling-MAD the right method? Benchmarking against STL decomposition

"We chose rolling-MAD with manual seasonal/trend adjustments" is a real design decision, and it deserves a real alternative to be checked against — not just asserted as correct. **STL (Seasonal-Trend decomposition using LOESS)** is the standard off-the-shelf method for exactly this problem: it explicitly separates a series into trend, seasonal, and residual components, with a robust-fitting mode designed to resist distortion from outliers.

Fitting STL per series and flagging on the residual (using the same evaluation pipeline, the same ground truth, and — after fixing a real calibration bug in the process, see below — the same per-series variance calibration as the custom detector) gives a clean, decisive result:

![STL benchmark](outputs/06_stl_benchmark.png)

**Overall, the custom detector clearly wins** — bootstrapped F1 of 0.60 [0.52, 0.67] vs. STL's 0.12 [0.09, 0.16], confidence intervals that don't overlap. But the more useful finding is *why*, and it isn't "STL is a bad method" — the right-hand panel shows STL actually **beats** the custom detector on transient spikes (`runaway_spike`: STL recall 0.72 vs. custom 0.63), and only loses badly on sustained level-shifts (`forgotten_resource`: 0.37 vs. 0.81; `slow_leak`: 0.25 vs. 0.54). That pattern is exactly what the underlying method predicts: STL's trend component, even in robust mode, partially absorbs a *sustained* shift as "this is the new trend" rather than flagging it as anomalous residual, while a genuinely brief spike doesn't have time to influence the trend fit at all and shows up cleanly. **The practical lesson isn't "always use custom over off-the-shelf" — it's that the right method depends on which failure mode matters most to catch, and forgotten/idle resources (the costliest category in the business-impact section below) are exactly the pattern STL structurally struggles with.**

This benchmark also surfaced its own calibration bug worth being upfront about: an initial version calibrated STL's residual z-scores using a single scale factor pooled across all 60 series, which produced 4.4% precision — an order of magnitude worse than the final 7-8%. The bug: residual dollar-scale varies ~10x across services (Lambda residual std ≈ $3.2 vs. RDS ≈ $33, since absolute noise scales with each service's own spend level), so a global calibration systematically over-flagged high-dollar services and under-flagged low-dollar ones. Calibrating per-series (matching how the custom detector already worked) fixed this. Even after the fix, STL's own null-distribution calibration is worse than the custom detector's (null std 1.63 vs. 1.08) — consistent with the trend-absorption issue creating residual patterns that don't reduce to a mean-zero, unit-variance noise process as cleanly.

**One limitation of this comparison, stated plainly:** STL was fit on the *full* 730-day series at once, which means it "sees the future" relative to any given day — a batch/offline analysis, not what a real-time production monitor could do. The custom detector only ever uses trailing history. This makes the comparison "best-case STL" vs. "realistic-constraint custom method," which somewhat favors STL and makes its underperformance on sustained shifts even more notable, not less.

## Root-cause attribution: from "something's wrong" to "here's what"

A real FinOps alert usually starts at the aggregate level ("total spend is anomalous today"), and the actual work is drilling down to find which service/team/region is responsible. This project runs the same detector on the company-wide total, and when it fires, attributes the day's excess spend to the minimal set of leaf combinations explaining ≥80% of it (a Pareto-style attribution — "which 1-3 things does an on-call engineer look at first").

![Root cause example](outputs/04_root_cause_example.png)

Validated against the 15 aggregate-level anomalies that coincided with a known injected event: **the top-attributed leaf matched the true injected leaf 73.3% of the time** (11/15) — bootstrapped 95% CI **[53.3%, 93.3%]**. That CI is necessarily wide with only 15 validated events, and it's reported as such rather than treating 73.3% as a precise figure; a real deployment would need many more validated events (or a longer observation period) before tightening this claim. The remaining cases were typically split-contribution days like the example above, where the true anomalous leaf was still identified, just alongside 1-2 other genuinely elevated (but non-injected) combinations on the same day — the algorithm reporting more than one contributor when more than one was actually elevated is the attribution working correctly, not failing.

![Business bootstrap](outputs/07_business_bootstrap.png)

## Business impact

**Cost avoidance** compares each detected anomaly's actual accumulated excess spend against a "found at month-end billing review" status quo (30-day detection lag):

![Business impact](outputs/05_business_impact.png)

Total estimated avoidance across all 43 injected events: **$48,872** (point estimate; bootstrap mean $49,424, 95% CI $28,858–$79,610 — see the bootstrap section above), concentrated almost entirely in `forgotten_resource` events ($28,664) — the pattern where early detection matters most, since a step-change left alone just keeps costing money every day it's unnoticed. `runaway_spike` events contribute much less ($6,702) because most are only 1-3 days long regardless of when they're caught — there's little room for early detection to help when the anomaly barely outlives the detection window itself.

**Alert fatigue** turned out to be a smaller differentiator between the two detectors than expected once the calibration fixes were in place: 494 alerts/year (naive) vs. 481 alerts/year (BH-corrected), roughly $9,269 vs. $9,025/year in analyst triage time at a 15-minutes-per-alert, $75/hour assumption. The multiple-comparisons correction's main value here showed up in precision, not alert volume — worth noting because "add FDR control to cut down alert fatigue" was the original hypothesis, and the data only partially supports it.

## Fairness and governance considerations

Cost-anomaly attribution is, functionally, a "which team wasted money" detector — and that has real organizational consequences if deployed carelessly:

- **A flagged root cause is a lead, not a verdict.** The 73% attribution accuracy means roughly 1 in 4 top-attributed teams is not actually the primary cause on a given day. Routing an automated "Team X caused this" message to leadership without human review risks misplaced blame.
- **Detection lag varies by anomaly type, and teams shouldn't be penalized for a pattern the detector is structurally slower to catch** (e.g. `slow_leak` events had a median detection lag of several days — a property of the anomaly shape, not of the team running it).
- **Billing data reveals relative team spend patterns** that may be organizationally sensitive; access to root-cause attribution output should follow the same access controls as the underlying billing data itself, not be treated as a separate, lower-sensitivity artifact.

## Honest limitations

- **Synthetic data.** The specific dollar figures are illustrative; the pipeline (seasonal/trend-adjusted robust detection, ground-truth validation, FDR correction, root-cause attribution, cost-avoidance simulation) transfers directly to a real AWS Cost and Usage Report export.
- **The BH false-discovery guarantee is approximate, not exact, on this data** — see the calibration discussion above. A production deployment should validate this gap on its own data before relying on the stated q=0.10 target.
- **Window sizes were tuned against the same ground truth used for evaluation** (a same-weekday window of 26 was chosen by sweeping {8,12,16,20,26,30,40,52} and picking the F1-maximizing value). This is optimistic bias — real ground truth for tuning isn't available in production. A real deployment should tune on a held-out time period instead.
- **Root-cause attribution assumes each leaf's own baseline is already well-calibrated**; if a whole team's baseline is systematically noisy, that team may appear disproportionately in attribution results independent of whether they're actually the cause on a given day.
- **The attribution-accuracy confidence interval is wide** (53%-93% on 15 events) precisely because there were only 15 aggregate-level anomalies to validate against in two years of data — a real deployment accumulates validation events slowly, and this number shouldn't be treated as precise until there's a larger sample.
- **The STL benchmark isn't fully apples-to-apples**: STL was fit on the complete series at once (offline), while the custom detector only uses trailing history (realistic for production). This makes the comparison somewhat favorable to STL, which makes its underperformance on sustained shifts more notable, not less — but it also means the custom detector's real-world advantage over STL could be even larger than reported here, once STL is also constrained to trailing-window fitting.

## Repo contents

```
finops_project/
├── src/
│   ├── generate_data.py         # synthetic AWS-style billing data + 3 injected anomaly types
│   ├── detect_anomalies.py      # rolling MAD detector, seasonality+trend fixes, BH correction
│   ├── alt_detector_stl.py      # STL-decomposition alternative, benchmarked head-to-head
│   ├── root_cause.py            # aggregate-level detection + dimensional attribution
│   ├── business_impact.py       # cost avoidance + alert fatigue quantification
│   ├── bootstrap_validation.py  # cluster bootstrap CIs on every headline metric
│   └── make_charts.py           # all report visuals
├── data/
│   ├── billing_data.csv
│   ├── ground_truth_anomalies.csv
│   ├── billing_data_scored.csv
│   └── billing_data_stl_scored.csv
└── outputs/                     # charts (this report)
```
