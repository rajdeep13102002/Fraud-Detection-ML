"""
Population Stability Index (PSI): a standard way to answer "does this
feature still mean what it meant when we trained on it?" without needing
fresh labels — which matters because in a real system, fraud labels
(confirmed chargebacks) arrive days or weeks late, but distribution shift
is visible immediately.

How it works, per feature:
  1. Cut the TRAINING distribution into 10 buckets of equal population
     (deciles) — so by construction each bucket holds ~10% of training data.
  2. Count what fraction of the LIVE distribution falls into those same
     bucket boundaries.
  3. PSI = sum over buckets of (live_pct - train_pct) * ln(live_pct / train_pct)

If live data lines up with training, every bucket has ~10% in both, PSI
stays near 0. If the live distribution has shifted, some buckets are
over-represented and some under-represented, and PSI grows.

Rule-of-thumb alert bands (industry convention, not something we invented):
  PSI < 0.10            no significant shift
  0.10 <= PSI < 0.25     moderate shift, worth watching
  PSI >= 0.25            significant shift, investigate / consider retraining
"""

import numpy as np
import pandas as pd

ALERT_THRESHOLD = 0.25
WATCH_THRESHOLD = 0.10
EPS = 1e-4  # floor so a bucket with 0 observations doesn't cause log(0) / divide-by-0


def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """PSI for one feature: `expected` = training values, `actual` = live values."""
    quantiles = np.linspace(0, 1, buckets + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    # low-cardinality features (e.g. binary 0/1) can collapse to <2 unique
    # edges; with nothing to compare, there's no meaningful shift to measure.
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf  # catch live values outside training's range

    expected_counts = np.histogram(expected, bins=edges)[0]
    actual_counts = np.histogram(actual, bins=edges)[0]

    expected_pct = np.maximum(expected_counts / len(expected), EPS)
    actual_pct = np.maximum(actual_counts / len(actual), EPS)

    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def psi_report(train_df: pd.DataFrame, live_df: pd.DataFrame, feature_cols: list) -> dict:
    """PSI for every feature in feature_cols. Returns {feature: psi_value}."""
    return {col: psi(train_df[col].to_numpy(), live_df[col].to_numpy()) for col in feature_cols}


def alert_level(psi_value: float) -> str:
    if psi_value >= ALERT_THRESHOLD:
        return "ALERT"
    if psi_value >= WATCH_THRESHOLD:
        return "watch"
    return "ok"


if __name__ == "__main__":
    # demo: training-time feature distribution vs. a live stream where fraud
    # bursts have slowed down to beat velocity_5min.
    from simulator import generate_stream
    from train_model import FEATURE_COLS, build_feature_table

    print("building training-window features (normal fraud pattern)...")
    train_stream = generate_stream(seed=42)
    train_df = build_feature_table(train_stream)

    print("building live-window features (slowed-down fraud bursts)...")
    live_stream = generate_stream(seed=777, burst_gap_seconds=(400, 700))
    live_df = build_feature_table(live_stream)

    # Population-level PSI (all traffic, fraud + legitimate together). This
    # is the standard covariate-shift check, but fraud is ~0.4% of traffic
    # here — a shift confined to that sliver barely moves population-wide
    # deciles. Expect this to show ~nothing, and that's the point: it's a
    # real blind spot of PSI for rare-event problems, not a bug in the code.
    print(f"\npopulation-wide PSI (all transactions, {len(train_df)} vs {len(live_df)}):")
    print(f"{'feature':<20} {'PSI':>8}  status")
    for feature, value in sorted(psi_report(train_df, live_df, FEATURE_COLS).items(),
                                  key=lambda kv: -kv[1]):
        print(f"{feature:<20} {value:>8.3f}  {alert_level(value)}")

    # Fraud-conditional PSI: same computation, restricted to rows we know
    # are fraud. This requires labels, which in reality arrive late
    # (confirmed chargebacks) — but once they do, this is what actually
    # catches "the fraud pattern itself has changed."
    train_fraud = train_df[train_df["is_fraud"] == 1]
    live_fraud = live_df[live_df["is_fraud"] == 1]
    print(f"\nfraud-conditional PSI (fraud-labeled rows only, "
          f"{len(train_fraud)} vs {len(live_fraud)}):")
    print(f"{'feature':<20} {'PSI':>8}  status")
    for feature, value in sorted(psi_report(train_fraud, live_fraud, FEATURE_COLS).items(),
                                  key=lambda kv: -kv[1]):
        print(f"{feature:<20} {value:>8.3f}  {alert_level(value)}")
