"""
RedisFeatureStore: same 7-feature logic as features.FeatureStore, but state
lives in Redis instead of Python dicts/deques. Same interface on purpose:

    store.compute_features(txn)   # read-only, uses only past state
    store.update(txn)             # folds this transaction into that state

so everything downstream (train_model.py's build_feature_table,
stream_demo.py) works unchanged regardless of which store it's handed.

Redis layout, per user_id:
  vel:{user_id}   sorted set, member=txn_id, score=unix timestamp
                  -> the velocity_5min window. A range-scored set is the
                     natural way to answer "how many in the last N seconds".
  dev:{user_id}   set of known device_ids -> is_new_device membership check
  meta:{user_id}  hash: amount_sum, count, last_city, last_ts
                  -> everything else needed for amount_ratio / geo_mismatch /
                     minutes_since_last

Same ordering rule as Phase 1 applies: compute_features(txn) must run BEFORE
update(txn), or the transaction leaks into the state used to score it.
"""

import redis

from features import FIRST_TXN_MINUTES_SINCE_LAST, VELOCITY_WINDOW_SECONDS, is_night_hour


class RedisFeatureStore:
    def __init__(self, host="localhost", port=6379, db=0,
                 velocity_window_seconds: int = VELOCITY_WINDOW_SECONDS,
                 flush_on_init: bool = True):
        self.r = redis.Redis(host=host, port=port, db=db, decode_responses=True)
        self.velocity_window_seconds = velocity_window_seconds
        if flush_on_init:
            # this Redis is dedicated, disposable demo state (see
            # docker-compose.yml: no persistence) — start every run clean,
            # same as a freshly-constructed in-memory FeatureStore would.
            self.r.flushdb()

    @staticmethod
    def _vel_key(user_id):
        return f"vel:{user_id}"

    @staticmethod
    def _dev_key(user_id):
        return f"dev:{user_id}"

    @staticmethod
    def _meta_key(user_id):
        return f"meta:{user_id}"

    def compute_features(self, txn: dict) -> dict:
        user_id = txn["user_id"]
        ts = txn["ts"]
        amount = txn["amount"]
        device_id = txn["device_id"]
        city = txn["city"]
        epoch = ts.timestamp()

        # velocity_5min: entries strictly newer than the cutoff, same as the
        # in-memory version's `t > cutoff`. "(" makes the ZCOUNT bound exclusive.
        cutoff = epoch - self.velocity_window_seconds
        velocity_5min = self.r.zcount(self._vel_key(user_id), f"({cutoff}", "+inf")

        meta = self.r.hgetall(self._meta_key(user_id))
        count = int(meta.get("count", 0))
        if count > 0:
            running_avg = float(meta["amount_sum"]) / count
            amount_ratio = amount / running_avg if running_avg > 0 else 1.0
        else:
            amount_ratio = 1.0

        is_new_device = int(not self.r.sismember(self._dev_key(user_id), device_id))

        last_city = meta.get("last_city")
        geo_mismatch = int(last_city is not None and last_city != city)

        last_ts = meta.get("last_ts")
        if last_ts is not None:
            minutes_since_last = (epoch - float(last_ts)) / 60.0
        else:
            minutes_since_last = FIRST_TXN_MINUTES_SINCE_LAST

        hour = ts.hour

        return {
            "velocity_5min": velocity_5min,
            "amount_ratio": amount_ratio,
            "is_new_device": is_new_device,
            "geo_mismatch": geo_mismatch,
            "minutes_since_last": minutes_since_last,
            "hour": hour,
            "is_night": is_night_hour(hour),
        }

    def update(self, txn: dict) -> None:
        user_id = txn["user_id"]
        epoch = txn["ts"].timestamp()
        cutoff = epoch - self.velocity_window_seconds

        # one round trip instead of 5: latency is the whole point of Phase 2
        pipe = self.r.pipeline()
        pipe.zadd(self._vel_key(user_id), {str(txn["txn_id"]): epoch})
        pipe.zremrangebyscore(self._vel_key(user_id), "-inf", cutoff)
        pipe.sadd(self._dev_key(user_id), txn["device_id"])
        pipe.hincrbyfloat(self._meta_key(user_id), "amount_sum", txn["amount"])
        pipe.hincrby(self._meta_key(user_id), "count", 1)
        pipe.hset(self._meta_key(user_id), mapping={"last_city": txn["city"], "last_ts": epoch})
        pipe.execute()


if __name__ == "__main__":
    # same sanity check as features.py's __main__, so the two backends can be
    # eyeballed side by side and should print identical feature dicts.
    from datetime import datetime, timedelta

    store = RedisFeatureStore()
    base = datetime(2026, 1, 1, 12, 0, 0)

    txns = [
        {"txn_id": 1, "user_id": "u1", "ts": base, "amount": 500,
         "device_id": "phone", "city": "Mumbai"},
        {"txn_id": 2, "user_id": "u1", "ts": base + timedelta(hours=5), "amount": 520,
         "device_id": "phone", "city": "Mumbai"},
        {"txn_id": 3, "user_id": "u1", "ts": base + timedelta(hours=5, minutes=2),
         "amount": 3000, "device_id": "unknown_laptop", "city": "Delhi"},
    ]

    for tx in txns:
        feats = store.compute_features(tx)  # compute FIRST
        store.update(tx)                    # update SECOND
        print(tx["ts"], "->", feats)
