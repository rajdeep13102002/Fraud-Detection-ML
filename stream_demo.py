"""
Replays a FRESH transaction stream (different random seed from training)
one transaction at a time, the way a live system would see it: score it,
then move on. Reports running precision/recall and per-transaction scoring
latency (p50/p95) against the 100ms SLA.

Using a different seed than train_model.py matters: it produces different
users and a different draw of fraud bursts, so good numbers here mean the
model generalized rather than having memorized the training stream.

Backend is selectable with --backend memory|redis. Same stream, same model,
same feature math either way — the only thing that changes is where
FeatureStore keeps its state. That's the point of Phase 2: everything above
this line is unchanged, only which store gets constructed differs.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import precision_score, recall_score

from simulator import generate_stream
from train_model import MODEL_PATH, THRESHOLD_PATH

DEMO_SEED = 123           # different from training's default seed (42)
CHECKPOINT_EVERY = 2000   # print running metrics every N transactions


def load_model_and_threshold():
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    with open(THRESHOLD_PATH) as f:
        cfg = json.load(f)
    return model, cfg["threshold"], cfg["feature_cols"]


def make_store(backend: str):
    if backend == "redis":
        from redis_features import RedisFeatureStore
        return RedisFeatureStore()
    from features import FeatureStore
    return FeatureStore()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["memory", "redis"], default="memory")
    args = parser.parse_args()

    model, threshold, feature_cols = load_model_and_threshold()
    print(f"backend={args.backend}  loaded model + threshold={threshold:.2f}")

    stream = generate_stream(seed=DEMO_SEED)
    print(f"replaying a fresh stream: {len(stream)} transactions, "
          f"{sum(t['is_fraud'] for t in stream)} fraud (seed={DEMO_SEED})\n")

    store = make_store(args.backend)
    # scoring_latencies is what the 100ms SLA applies to: compute_features +
    # predict, i.e. the work a live request would block on. update_latencies
    # is tracked separately since a live system can fold state in after
    # responding (fire-and-forget) — it's not on the response's critical path,
    # but it's still real cost worth seeing, especially for the redis backend.
    scoring_latencies_ms = []
    update_latencies_ms = []
    y_true, y_pred = [], []

    for i, txn in enumerate(stream, start=1):
        t0 = time.perf_counter()
        feats = store.compute_features(txn)                       # pre-txn state only
        row = pd.DataFrame([[feats[c] for c in feature_cols]], columns=feature_cols)
        prob = model.predict_proba(row)[0, 1]
        decision = int(prob >= threshold)
        t1 = time.perf_counter()
        scoring_latencies_ms.append((t1 - t0) * 1000.0)

        store.update(txn)                                         # THEN fold txn in
        update_latencies_ms.append((time.perf_counter() - t1) * 1000.0)

        y_true.append(txn["is_fraud"])
        y_pred.append(decision)

        if i % CHECKPOINT_EVERY == 0 or i == len(stream):
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            p50 = np.percentile(scoring_latencies_ms, 50)
            p95 = np.percentile(scoring_latencies_ms, 95)
            print(f"[{i:>6}/{len(stream)}] running precision={precision:.3f} "
                  f"recall={recall:.3f}  |  scoring latency p50={p50:.3f}ms p95={p95:.3f}ms")

    scoring_p50 = np.percentile(scoring_latencies_ms, 50)
    scoring_p95 = np.percentile(scoring_latencies_ms, 95)
    update_p50 = np.percentile(update_latencies_ms, 50)
    update_p95 = np.percentile(update_latencies_ms, 95)
    sla_ok = "OK" if scoring_p95 < 100 else "MISSED"

    print(f"\nfinal scoring latency (compute_features + predict): "
          f"p50={scoring_p50:.3f}ms p95={scoring_p95:.3f}ms (SLA < 100ms: {sla_ok})")
    print(f"final update latency (folding txn into feature state): "
          f"p50={update_p50:.3f}ms p95={update_p95:.3f}ms")


if __name__ == "__main__":
    main()
