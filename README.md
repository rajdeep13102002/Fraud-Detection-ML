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
- [x] **Phase 3 — Real stream + serving.** Kafka producer/consumer, FastAPI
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

## Phase 3 — how to run

Four processes talk to each other over the network for this phase: Kafka,
Redis, the FastAPI scoring service, and the consumer. Start them in this
order, each in its own terminal:

```bash
docker compose up -d                              # Kafka + ZooKeeper + Redis

uvicorn app:app --host 127.0.0.1 --port 8000       # scoring service (terminal 2)

python3 producer.py --rate 3000 --seed 123         # publishes the stream (terminal 3)

python3 consumer.py                                # reads it, scores it (terminal 4)

docker compose down                                # stop everything when done
```

`producer.py` publishes the same seeded stream `stream_demo.py` replays,
keyed by `user_id` so each user's transactions stay in order within a Kafka
partition (feature computation depends on seeing a user's own history in
order). `consumer.py` reads the topic, computes features via
`RedisFeatureStore`, POSTs them to `app.py`'s `/score` endpoint, and folds
the transaction into feature state — the same compute-then-update ordering
as every earlier phase, just spread across four processes instead of one.

`app.py` is the piece that's actually new: a FastAPI service that loads the
trained model **once** at startup and holds it in memory, exposing
`POST /score` (features in, probability + decision out). This is what
"serving" means in a real system — Phases 1/2 faked it with a plain
function call in the same process.

### Phase 3 results

Same seeded stream (seed=123, 21,645 transactions), same model, same
threshold, run back-to-back in the same warmed-up environment so all three
phases are directly comparable:

| | memory (Phase 1) | redis (Phase 2) | kafka+redis+fastapi (Phase 3) |
|---|---|---|---|
| scoring latency p50 | 2.56ms | 4.43ms | 7.52ms |
| scoring latency p95 | 3.19ms | 5.77ms | 8.84ms |
| update latency p50 | 0.012ms | 0.94ms | 1.27ms |
| update latency p95 | 0.017ms | 1.38ms | 1.56ms |
| precision / recall | 0.923 / 0.960 | 0.923 / 0.960 | 0.923 / 0.960 |

("scoring latency" in Phase 3 = Redis feature lookup + the HTTP round trip
to `app.py` — the part a live request actually blocks on, same definition
used in Phases 1/2.)

Precision/recall hold exactly steady across all three phases — the feature
math and model haven't changed, only how many network hops it takes to
produce a decision. Each phase adds real, measurable latency (memory →
redis → redis+HTTP roughly doubles p50 each step), but the total is still
under 9ms at p95, an order of magnitude inside the 100ms SLA. No tuning was
needed to hit the SLA here; the budget has enormous headroom left for
Phase 4's drift checks and dashboard to consume without endangering it.

**A methodology note worth keeping**: an earlier, separate measurement of
the Redis backend (right after a cold Docker restart) showed p95 latency
of 13ms — noticeably worse than the 5.77ms shown above from the same code,
same stream, run again in a warmed-up environment. Latency numbers are
sensitive to when you measure them, not just what you measure. The numbers
in this table were captured in one session, back-to-back, specifically so
the cross-phase comparison is apples-to-apples; don't trust a latency
number pulled from a single cold-start run.
