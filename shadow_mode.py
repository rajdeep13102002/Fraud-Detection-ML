"""
Ties Phases 1-4 together into one story: a live stream that starts normal,
then drifts (fraud bursts slow down to beat velocity_5min), scored by TWO
models at once —

  - the PRODUCTION model (from Phase 1, trained on the original pattern):
    its decisions are what actually "blocks" a transaction.
  - a SHADOW model, retrained on fresher data that includes examples of the
    drifted pattern: it scores every transaction too, but its decisions are
    only logged, never enforced. This is the standard way to test a
    candidate model on real traffic without risking it.

Nothing here changes feature computation — both models score the exact
same 7-feature vector, compute-then-update, same as every earlier phase.
Only which trained weights turn those features into a decision differs.

Output: phase4_checkpoints.csv (rolling metrics + PSI + latency over time,
for the dashboard's line charts), phase4_scores.csv (per-transaction
probabilities, for the score-distribution chart), and phase4_meta.json
(when drift starts, thresholds, feature list — for chart annotations).
"""

import json
import time
from collections import deque
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from drift import psi_report
from features import FeatureStore
from simulator import generate_stream
from train_model import (
    FEATURE_COLS,
    build_feature_table,
    load_model_and_threshold,
    train_and_save,
)

FRAUD_PROB = 0.002   # higher than Phases 1-3's default (0.0007) so this demo
                      # accumulates enough fraud examples to plot smooth,
                      # readable curves without an enormous stream
N_DAYS_PER_SEGMENT = 4
DRIFTED_BURST_GAP_SECONDS = (400, 700)  # > 300s, so bursts mostly miss velocity_5min's window

SHADOW_MODEL_PATH = "shadow_model.json"
SHADOW_THRESHOLD_PATH = "shadow_threshold.json"

ROLLING_WINDOW = 3000     # transactions used for rolling precision/recall
CHECKPOINT_EVERY = 1000   # how often to log a row
MIN_FRAUD_FOR_PSI = 10    # need at least this many fraud examples before
                           # fraud-conditional PSI is stable enough to trust

CHECKPOINTS_PATH = "phase4_checkpoints.csv"
SCORES_PATH = "phase4_scores.csv"
META_PATH = "phase4_meta.json"


def _drift_stream(seed: int) -> tuple[list[dict], "pd.Timestamp"]:
    """
    One continuous stream, one user population throughout: normal-pattern
    fraud for the first N_DAYS_PER_SEGMENT days, then drifted (slow-burst)
    fraud for the next N_DAYS_PER_SEGMENT days. Returns (stream, drift_start_ts).

    Deliberately a SINGLE generate_stream() call (not two streams
    concatenated) so the same users continue seamlessly across the drift
    point — see generate_stream's docstring for why that matters.
    """
    total_days = 2 * N_DAYS_PER_SEGMENT
    stream = generate_stream(seed=seed, n_days=total_days,
                              fraud_burst_probability=FRAUD_PROB,
                              drift_after_day=N_DAYS_PER_SEGMENT,
                              drifted_burst_gap_seconds=DRIFTED_BURST_GAP_SECONDS)
    drift_start = datetime(2026, 1, 1) + timedelta(days=N_DAYS_PER_SEGMENT)
    return stream, drift_start


def _rolling_precision_recall(window: deque, model_key: str):
    """model_key is 'prod' or 'shadow'; window holds dicts with both."""
    if not window:
        return 0.0, 0.0
    y_true = np.array([row["is_fraud"] for row in window])
    y_pred = np.array([row[model_key] for row in window])
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return precision, recall


def main():
    print("loading production model (Phase 1)...")
    prod_model, prod_threshold, _ = load_model_and_threshold()

    print("building shadow training stream (normal period, then drifted period)...")
    shadow_train_stream, _ = _drift_stream(seed=601)
    print(f"  {len(shadow_train_stream)} transactions, "
          f"{sum(t['is_fraud'] for t in shadow_train_stream)} fraud")

    print("\nretraining shadow model (train_days=6 of 8, so training sees "
          "both fast and slow bursts, test is drifted-only)...")
    shadow_model, shadow_threshold = train_and_save(
        shadow_train_stream, SHADOW_MODEL_PATH, SHADOW_THRESHOLD_PATH, train_days=6)

    print("\nbuilding the PSI reference distribution (prod's original training data)...")
    original_train_stream = generate_stream()  # same defaults train_model.py used
    original_train_df = build_feature_table(original_train_stream)
    train_fraud_df = original_train_df[original_train_df["is_fraud"] == 1]

    print("\nbuilding the live evaluation stream (normal, then drifted; different "
          "seed from shadow's training stream, so shadow isn't evaluated on its own data)...")
    live_stream, drift_start = _drift_stream(seed=501)
    print(f"  {len(live_stream)} transactions, "
          f"{sum(t['is_fraud'] for t in live_stream)} fraud, "
          f"drift begins at {drift_start}")

    store = FeatureStore()
    window = deque(maxlen=ROLLING_WINDOW)
    live_fraud_feats = []          # accumulates fraud-labeled feature rows, for PSI
    latencies_this_checkpoint = []
    checkpoint_rows = []
    score_rows = []

    print("\nscoring every transaction with BOTH models (prod enforced, shadow logged)...")
    for i, txn in enumerate(live_stream, start=1):
        t0 = time.perf_counter()
        feats = store.compute_features(txn)
        row = pd.DataFrame([[feats[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)

        prod_prob = float(prod_model.predict_proba(row)[0, 1])
        prod_decision = int(prod_prob >= prod_threshold)
        shadow_prob = float(shadow_model.predict_proba(row)[0, 1])
        shadow_decision = int(shadow_prob >= shadow_threshold)

        latencies_this_checkpoint.append((time.perf_counter() - t0) * 1000.0)
        store.update(txn)

        segment = "drifted" if txn["ts"] >= drift_start else "baseline"
        window.append({"is_fraud": txn["is_fraud"], "prod": prod_decision,
                        "shadow": shadow_decision})
        if txn["is_fraud"]:
            live_fraud_feats.append(feats)

        score_rows.append({
            "ts": txn["ts"], "segment": segment, "is_fraud": txn["is_fraud"],
            "prod_prob": prod_prob, "shadow_prob": shadow_prob,
            "prod_decision": prod_decision, "shadow_decision": shadow_decision,
        })

        if i % CHECKPOINT_EVERY == 0:
            prod_p, prod_r = _rolling_precision_recall(window, "prod")
            shadow_p, shadow_r = _rolling_precision_recall(window, "shadow")

            psi_row = {}
            if len(live_fraud_feats) >= MIN_FRAUD_FOR_PSI:
                live_fraud_df = pd.DataFrame(live_fraud_feats)
                report = psi_report(train_fraud_df, live_fraud_df, FEATURE_COLS)
                psi_row = {f"psi_{k}": v for k, v in report.items()}

            checkpoint_rows.append({
                "txn_count": i,
                "ts": txn["ts"],
                "segment": segment,
                "prod_precision": prod_p, "prod_recall": prod_r,
                "shadow_precision": shadow_p, "shadow_recall": shadow_r,
                "fraud_seen_so_far": len(live_fraud_feats),
                "latency_p50": float(np.percentile(latencies_this_checkpoint, 50)),
                "latency_p95": float(np.percentile(latencies_this_checkpoint, 95)),
                **psi_row,
            })
            latencies_this_checkpoint = []
            print(f"  [{i:>6}/{len(live_stream)}] segment={segment:<8} "
                  f"prod recall={prod_r:.2f}  shadow recall={shadow_r:.2f}")

    pd.DataFrame(checkpoint_rows).to_csv(CHECKPOINTS_PATH, index=False)
    pd.DataFrame(score_rows).to_csv(SCORES_PATH, index=False)
    with open(META_PATH, "w") as f:
        json.dump({
            "drift_start_ts": drift_start.isoformat(),
            "prod_threshold": prod_threshold,
            "shadow_threshold": shadow_threshold,
            "feature_cols": FEATURE_COLS,
        }, f, indent=2)
    print(f"\nsaved {CHECKPOINTS_PATH}, {SCORES_PATH}, {META_PATH}")

    # --- comparison report: did the shadow model actually help? ---
    scores_df = pd.DataFrame(score_rows)
    drifted = scores_df[scores_df["segment"] == "drifted"]

    def _precision_recall(df, col):
        tp = ((df[col] == 1) & (df["is_fraud"] == 1)).sum()
        fp = ((df[col] == 1) & (df["is_fraud"] == 0)).sum()
        fn = ((df[col] == 0) & (df["is_fraud"] == 1)).sum()
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        return precision, recall

    prod_p, prod_r = _precision_recall(drifted, "prod_decision")
    shadow_p, shadow_r = _precision_recall(drifted, "shadow_decision")

    print("\n=== comparison report: drifted segment only ===")
    print(f"production model : precision={prod_p:.3f}  recall={prod_r:.3f}")
    print(f"shadow model     : precision={shadow_p:.3f}  recall={shadow_r:.3f}")
    if shadow_r > prod_r + 0.05 and shadow_p >= prod_p - 0.05:
        print("-> RECOMMEND PROMOTION: shadow recovers recall on the drifted "
              "pattern without meaningfully hurting precision.")
    else:
        print("-> DO NOT PROMOTE YET: shadow doesn't clearly beat production "
              "on drifted traffic.")


if __name__ == "__main__":
    main()
