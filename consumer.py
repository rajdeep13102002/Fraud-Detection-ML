"""
Reads transactions off the Kafka topic one at a time, computes features via
Redis, calls the FastAPI scoring service over HTTP, and folds the
transaction into feature state — the full real-time path, four separate
processes talking over a network instead of one Python script.

This is what "end-to-end latency" actually means in Phase 3: Redis feature
lookups + an HTTP round trip to app.py (the part a live request would
actually block on). Phase 1 measured ~2ms (pure in-process), Phase 2
measured ~6ms (Redis added, no network call), this adds the HTTP hop and
checks the total against the 100ms SLA.

Requires: docker compose up -d (Kafka + Redis), and
`uvicorn app:app --port 8000` running separately.
"""

import argparse
import json
import time
from datetime import datetime

import numpy as np
import requests
from kafka import KafkaConsumer
from sklearn.metrics import precision_score, recall_score

from redis_features import RedisFeatureStore

BOOTSTRAP_SERVERS = "localhost:9092"
TOPIC = "transactions"
SCORE_URL = "http://127.0.0.1:8000/score"
CHECKPOINT_EVERY = 2000

# stop consuming after this many ms of no new messages, i.e. once the
# producer's stream has fully drained, instead of blocking forever
IDLE_TIMEOUT_MS = 15_000


def deserialize(raw: bytes) -> dict:
    txn = json.loads(raw.decode("utf-8"))
    txn["ts"] = datetime.fromisoformat(txn["ts"])  # undo producer.py's isoformat
    return txn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="fraud-consumer-group",
                         help="Kafka consumer group id")
    args = parser.parse_args()

    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers=BOOTSTRAP_SERVERS,
        group_id=args.group,
        auto_offset_reset="earliest",
        value_deserializer=deserialize,
        consumer_timeout_ms=IDLE_TIMEOUT_MS,
    )
    store = RedisFeatureStore()
    session = requests.Session()  # reuse the TCP connection to app.py

    print(f"consuming '{TOPIC}' (group={args.group}), scoring via {SCORE_URL} ...")

    # scoring_latencies is what the 100ms SLA applies to: Redis feature
    # lookup + the HTTP round trip to app.py, i.e. what a live request
    # would block on. update_latencies is separate, same reasoning as
    # stream_demo.py — folding state in can happen after responding.
    scoring_latencies_ms = []
    update_latencies_ms = []
    y_true, y_pred = [], []
    i = 0

    for message in consumer:
        txn = message.value
        t0 = time.perf_counter()

        feats = store.compute_features(txn)                  # pre-txn state only, via Redis
        resp = session.post(SCORE_URL, json=feats, timeout=5)
        resp.raise_for_status()
        decision = resp.json()["decision"]
        t1 = time.perf_counter()
        scoring_latencies_ms.append((t1 - t0) * 1000.0)

        store.update(txn)                                    # THEN fold txn in
        update_latencies_ms.append((time.perf_counter() - t1) * 1000.0)

        y_true.append(txn["is_fraud"])
        y_pred.append(decision)
        i += 1

        if i % CHECKPOINT_EVERY == 0:
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            p50 = np.percentile(scoring_latencies_ms, 50)
            p95 = np.percentile(scoring_latencies_ms, 95)
            print(f"[{i:>6}] running precision={precision:.3f} recall={recall:.3f}  |  "
                  f"scoring latency p50={p50:.2f}ms p95={p95:.2f}ms")

    if not scoring_latencies_ms:
        print("no messages consumed — is the producer running / topic empty?")
        return

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    scoring_p50 = np.percentile(scoring_latencies_ms, 50)
    scoring_p95 = np.percentile(scoring_latencies_ms, 95)
    update_p50 = np.percentile(update_latencies_ms, 50)
    update_p95 = np.percentile(update_latencies_ms, 95)
    sla_ok = "OK" if scoring_p95 < 100 else "MISSED"

    print(f"\nfinal: {i} transactions | precision={precision:.3f} recall={recall:.3f}")
    print(f"scoring latency (Redis features + HTTP score): "
          f"p50={scoring_p50:.2f}ms p95={scoring_p95:.2f}ms (SLA < 100ms: {sla_ok})")
    print(f"update latency (Redis update): p50={update_p50:.2f}ms p95={update_p95:.2f}ms")


if __name__ == "__main__":
    main()
