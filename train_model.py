"""
End-to-end training script for Phase 1.

Pipeline:
  1. Generate one chronological transaction stream from the simulator.
  2. Walk it transaction-by-transaction through a FeatureStore, exactly like
     a live system would: compute_features(txn) THEN update(txn). This is
     what turns raw transactions into a feature matrix without leakage.
  3. Split the resulting table BY TIME (first 5 days train, last 2 days
     test) — never randomly, because a random split would let a user's
     future transactions leak into features used to predict their past ones.
  4. Train an XGBoost classifier with scale_pos_weight to counter the
     ~0.3-0.5% fraud rate (otherwise the model just predicts "not fraud"
     for everything and still gets >99% accuracy — which is why we don't
     look at accuracy at all).
  5. Evaluate with precision/recall + PR-AUC (accuracy is meaningless here).
  6. Run a COST SWEEP over decision thresholds: a false positive costs a
     flat Rs 50 (a wrongly-blocked customer / support call), a false
     negative costs the full transaction amount (the fraud goes through).
     We pick whichever threshold minimizes total rupees lost, not the
     default 0.5 cutoff.
  7. Save the trained model and chosen threshold to disk for stream_demo.py.
"""

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_score, recall_score

from features import FeatureStore
from simulator import generate_stream

FEATURE_COLS = [
    "velocity_5min",
    "amount_ratio",
    "is_new_device",
    "geo_mismatch",
    "minutes_since_last",
    "hour",
    "is_night",
]

FALSE_POSITIVE_COST = 50.0  # Rs, flat cost of wrongly blocking a legit transaction
TRAIN_DAYS = 5              # first N days -> train, remainder -> test

MODEL_PATH = "model.json"
THRESHOLD_PATH = "threshold.json"


def build_feature_table(stream: list[dict]) -> pd.DataFrame:
    """
    Walk the chronological stream through a fresh FeatureStore, one
    transaction at a time, and return a DataFrame with one row per
    transaction: its 7 features, plus ts/amount/is_fraud for splitting,
    evaluation, and the cost sweep.
    """
    store = FeatureStore()
    rows = []
    for txn in stream:
        feats = store.compute_features(txn)  # pre-transaction state only
        store.update(txn)                    # THEN fold this txn in
        feats["ts"] = txn["ts"]
        feats["amount"] = txn["amount"]
        feats["is_fraud"] = txn["is_fraud"]
        rows.append(feats)
    return pd.DataFrame(rows)


def time_based_split(df: pd.DataFrame, train_days: int = TRAIN_DAYS):
    """First `train_days` of the stream -> train, everything after -> test."""
    cutoff = df["ts"].min() + pd.Timedelta(days=train_days)
    train_df = df[df["ts"] < cutoff]
    test_df = df[df["ts"] >= cutoff]
    return train_df, test_df


def cost_sweep(y_true: np.ndarray, probs: np.ndarray, amounts: np.ndarray):
    """
    Try thresholds 0.01..0.99 and compute total rupee cost at each:
      cost = (# false positives) * FALSE_POSITIVE_COST
           + sum(amount of every missed fraud, i.e. false negatives)
    Returns (best_threshold, results) where results is a list of
    (threshold, n_fp, n_fn, total_cost) for every threshold tried.
    """
    results = []
    for threshold in np.arange(0.01, 1.0, 0.01):
        preds = (probs >= threshold).astype(int)
        is_fp = (preds == 1) & (y_true == 0)
        is_fn = (preds == 0) & (y_true == 1)
        total_cost = is_fp.sum() * FALSE_POSITIVE_COST + amounts[is_fn].sum()
        results.append((round(threshold, 2), int(is_fp.sum()), int(is_fn.sum()), total_cost))

    best = min(results, key=lambda r: r[3])
    return best[0], results


def train_and_save(stream: list[dict], model_path: str, threshold_path: str,
                    train_days: int = TRAIN_DAYS):
    """
    The full train+evaluate+save pipeline, parameterized by which stream to
    train on and where to save the result. main() calls this for the
    production model; shadow_mode.py (Phase 4) calls it again on a
    different, fresher stream to produce a shadow model — same pipeline,
    different data, so there's exactly one place this logic can drift.
    """
    print("building feature matrix (compute-then-update, chronological)...")
    df = build_feature_table(stream)

    train_df, test_df = time_based_split(df, train_days=train_days)
    print(f"  train: {len(train_df)} rows ({train_df['is_fraud'].sum()} fraud) "
          f"| test: {len(test_df)} rows ({test_df['is_fraud'].sum()} fraud)")

    X_train, y_train = train_df[FEATURE_COLS], train_df["is_fraud"].to_numpy()
    X_test, y_test = test_df[FEATURE_COLS], test_df["is_fraud"].to_numpy()

    n_pos = max(int(y_train.sum()), 1)
    n_neg = int(len(y_train) - n_pos)
    scale_pos_weight = n_neg / n_pos
    print(f"scale_pos_weight = {n_neg}/{n_pos} = {scale_pos_weight:.1f}")

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]

    pr_auc = average_precision_score(y_test, probs)
    print(f"\nPR-AUC (test): {pr_auc:.4f}")

    print("\ncost sweep (FP costs Rs 50, FN costs the transaction amount):")
    print(f"{'threshold':>9} {'FP':>6} {'FN':>6} {'total cost (Rs)':>16}")
    best_threshold, sweep_results = cost_sweep(y_test, probs, test_df["amount"].to_numpy())
    for threshold, n_fp, n_fn, total_cost in sweep_results[::10]:  # print every 10th row
        marker = " <-- best" if threshold == best_threshold else ""
        print(f"{threshold:>9.2f} {n_fp:>6} {n_fn:>6} {total_cost:>16.0f}{marker}")

    final_preds = (probs >= best_threshold).astype(int)
    precision = precision_score(y_test, final_preds, zero_division=0)
    recall = recall_score(y_test, final_preds, zero_division=0)
    print(f"\nchosen threshold: {best_threshold:.2f}")
    print(f"  precision: {precision:.3f}  recall: {recall:.3f}")

    model.save_model(model_path)
    with open(threshold_path, "w") as f:
        json.dump({"threshold": best_threshold, "feature_cols": FEATURE_COLS}, f, indent=2)
    print(f"\nsaved model -> {model_path}, threshold -> {threshold_path}")

    return model, best_threshold


def main():
    print("generating transaction stream...")
    stream = generate_stream()
    print(f"  {len(stream)} transactions, {sum(t['is_fraud'] for t in stream)} fraud")

    train_and_save(stream, MODEL_PATH, THRESHOLD_PATH)


def load_model_and_threshold():
    """Shared by stream_demo.py, app.py, and consumer.py so all three agree
    on which model/threshold/feature order to use."""
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    with open(THRESHOLD_PATH) as f:
        cfg = json.load(f)
    return model, cfg["threshold"], cfg["feature_cols"]


if __name__ == "__main__":
    main()
