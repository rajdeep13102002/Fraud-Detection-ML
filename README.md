# Real-Time Fraud Detection Pipeline

A portfolio project simulating a real-time credit card fraud detection system,
built in phases from a pure-Python prototype up to a streaming service with
Redis, Kafka, and a live dashboard.

## Problem

Detect fraudulent card transactions **as they happen**, using only information
known *before* each transaction (no leakage from the future), under a tight
latency budget (p95 < 100ms per transaction once serving is real-time).

## Transaction schema

| field       | meaning                                  |
|-------------|-------------------------------------------|
| `txn_id`    | unique transaction id                      |
| `user_id`   | which user made the transaction            |
| `ts`        | timestamp                                  |
| `amount`    | transaction amount (INR)                   |
| `merchant`  | merchant name/category                     |
| `device_id` | device used                                |
| `city`      | city the transaction occurred in           |
| `is_fraud`  | ground-truth label (known because data is simulated) |

## Fraud pattern (injected by the simulator)

A card gets compromised, then a burst of 3-8 rapid transactions (20-180s apart)
fires from a **new device**, in a **different city** than the user's home city,
for amounts **2-8x** the user's average spend, usually **at night**.

## Features (computed online, per transaction)

1. `velocity_5min` — number of transactions by this user in the last 5 minutes
2. `amount_ratio` — this amount vs. the user's running average spend
3. `is_new_device` — device not previously seen for this user
4. `geo_mismatch` — city differs from the user's previous transaction
5. `minutes_since_last` — time since this user's last transaction
6. `hour` — hour of day (0-23)
7. `is_night` — whether the transaction happened at night

All features are computed from state **before** the current transaction is
folded in — see "ordering rule" below.

## Ordering rule (critical)

For every transaction: **`compute_features(txn)` first, `update(txn)` second.**
Reversing this order lets the transaction leak into its own features (e.g. its
own amount would inflate the running average used to score it).

## Model & evaluation

- XGBoost classifier, `scale_pos_weight = negatives / positives` to handle the
  ~0.3-0.5% fraud rate.
- Evaluated on **precision/recall and the PR curve** — accuracy is meaningless
  on this class imbalance.
- Decision threshold chosen by a **cost sweep**: a false positive costs Rs 50
  (blocked customer / support call), a false negative costs the transaction
  amount.
- **Time-based train/test split** (first 5 days train, last 2 days test) —
  never random, since random splits leak future user behavior into training.

## Build phases

- [x] **Phase 1 — Walking skeleton.** Pure Python, no infrastructure.
  `simulator.py` generates the transaction stream, `features.py` computes
  features from in-memory dicts/deques, `train_model.py` trains and evaluates
  the model, `stream_demo.py` replays a fresh stream transaction-by-transaction
  like a live system and reports running metrics + latency.
- [x] **Phase 2 — Real feature store.** Move `FeatureStore` state into Redis
  behind the same interface; measure the latency cost of moving state out of
  process.
- [ ] **Phase 3 — Real stream + serving.** Kafka producer/consumer, FastAPI
  scoring service, end-to-end p95 latency under 100ms.
- [ ] **Phase 4 — Feedback loop + dashboard.** Drift detection (PSI), shadow
  mode, Streamlit dashboard, simulated drift and recovery.

## Phase 1 — how to run

```bash
python3 -m pip install -r requirements.txt

# generate a stream, engineer features, train + evaluate XGBoost, save model+threshold
python3 train_model.py

# replay a fresh stream (different seed) one transaction at a time, like a live system
python3 stream_demo.py
```

### Phase 1 results

On a simulated 7-day stream (~22k transactions, ~0.4% fraud), time-split 5
days train / 2 days test:

- Test PR-AUC: 1.00. Cost sweep picked threshold 0.86 (precision 1.00,
  recall 1.00 on the held-out test days).
- Replayed on a **second, independently-seeded stream** (proxy for
  "new live traffic"): precision 0.92, recall 0.96 — confirms the model
  generalizes rather than having memorized the training stream.
- Per-transaction scoring latency (pure in-process Python): p50 ≈ 1.7ms,
  p95 ≈ 2.3ms — comfortably under the 100ms SLA. This number will go up in
  Phase 2/3 once feature lookups and the API call cross process boundaries;
  that's the point of measuring it now as a baseline.

Note on why the scores are this clean: in this simulation, legitimate users
never change device or city, so `is_new_device` + `geo_mismatch` firing
together is an almost perfect fraud signal. Real transaction data has noise
(e.g. genuine travel) that would soften this — worth calling out explicitly
rather than presenting 1.00 PR-AUC as if it were the real-world number.

## Phase 2 — how to run

```bash
docker compose up -d          # starts Redis on localhost:6379

python3 redis_features.py     # sanity check: same output as features.py

# same replay as Phase 1, but state lives in Redis instead of a Python dict
python3 stream_demo.py --backend redis

docker compose down           # stop Redis when done
```

`redis_features.py` implements the exact same `compute_features`/`update`
interface as `features.py`, just backed by Redis instead of in-memory
dicts/deques (sorted set for the velocity window, a set for known devices,
a hash for running sum/count/last-city/last-ts). `stream_demo.py` didn't
change at all except for a `--backend` flag that picks which store to
construct — proving the interface boundary actually holds.

### Phase 2 results

Same fresh stream, same model, same threshold as the Phase 1 demo — only the
feature store's backend changed:

| | memory (Phase 1) | redis (Phase 2) |
|---|---|---|
| scoring latency p50 | 1.73ms | 6.04ms |
| scoring latency p95 | 2.40ms | 13.08ms |
| update latency p50 | 0.009ms | 1.48ms |
| update latency p95 | 0.014ms | 2.97ms |
| precision / recall | 0.923 / 0.960 | 0.923 / 0.960 |

Precision and recall are unchanged, as expected — only *where feature state
lives* changed, not the feature math. Scoring latency is ~3.5x higher at p50
and ~5.5x higher at p95: `compute_features` now makes 3 network round trips
per transaction (ZCOUNT, HGETALL, SISMEMBER) instead of touching local
memory, and `update` makes 1 pipelined round trip instead of a few
dict/deque writes. Both stay far under the 100ms SLA here, but this is the
real, measurable cost of moving state out of process — the number to watch
once Phase 3 adds a network hop for the scoring request itself.
