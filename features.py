"""
FeatureStore: turns a raw transaction into the 7 online fraud-detection
features, using only state seen BEFORE that transaction.

This is Phase 1's in-memory implementation (plain dicts/deques, one process).
Phase 2 will re-implement the internals with Redis (sorted set for the
velocity window, a set for known devices, a hash for the running
sum/count/last-city/last-ts) but keep this exact same interface:

    store.compute_features(txn)   # read-only, uses only past state
    store.update(txn)             # folds this transaction into that state

CRITICAL ORDERING: always call compute_features() before update() for a given
transaction. If you update() first, the transaction's own amount/device/city
get mixed into the very state used to score it — e.g. its own amount would
shift the running average used to compute its amount_ratio, silently hiding
the fraud signal. A live system scores a transaction before it knows the
outcome, so compute-then-update also matches how production actually works.
"""

from collections import defaultdict, deque
from datetime import timedelta

VELOCITY_WINDOW_SECONDS = 5 * 60  # velocity_5min looks back this far

# Sentinel for a user's very first-ever transaction, where there is no
# "previous transaction" to measure a gap from. A large value reads to the
# model as "not recently active" rather than colliding with a real gap.
FIRST_TXN_MINUTES_SINCE_LAST = 24 * 60.0  # 1 day


def is_night_hour(hour: int) -> int:
    """Night = 22:00-05:59, matching the window the simulator favors for fraud.

    Public (no leading underscore) because redis_features.py reuses it too —
    both backends must agree on what "night" means.
    """
    return int(hour >= 22 or hour < 6)


class FeatureStore:
    def __init__(self, velocity_window_seconds: int = VELOCITY_WINDOW_SECONDS):
        self.velocity_window_seconds = velocity_window_seconds

        # per-user rolling state, all keyed by user_id
        self._recent_ts = defaultdict(deque)   # timestamps within the velocity window
        self._amount_sum = defaultdict(float)   # -> running average = sum / count
        self._amount_count = defaultdict(int)
        self._known_devices = defaultdict(set)
        self._last_city = {}
        self._last_ts = {}

    def compute_features(self, txn: dict) -> dict:
        """Compute all 7 features for txn using only pre-txn state. No side effects."""
        user_id = txn["user_id"]
        ts = txn["ts"]
        amount = txn["amount"]
        device_id = txn["device_id"]
        city = txn["city"]

        # velocity_5min: how many of this user's transactions fall inside the
        # trailing window, not counting the current one (state is pre-update).
        cutoff = ts - timedelta(seconds=self.velocity_window_seconds)
        velocity_5min = sum(1 for t in self._recent_ts[user_id] if t > cutoff)

        # amount_ratio: this amount vs. the user's running average so far.
        count = self._amount_count[user_id]
        if count > 0:
            running_avg = self._amount_sum[user_id] / count
            amount_ratio = amount / running_avg if running_avg > 0 else 1.0
        else:
            amount_ratio = 1.0  # no history yet: neither high nor low signal

        is_new_device = int(device_id not in self._known_devices[user_id])

        last_city = self._last_city.get(user_id)
        geo_mismatch = int(last_city is not None and last_city != city)

        last_ts = self._last_ts.get(user_id)
        if last_ts is not None:
            minutes_since_last = (ts - last_ts).total_seconds() / 60.0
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
        """Fold txn into this user's state. Call AFTER compute_features(txn)."""
        user_id = txn["user_id"]
        ts = txn["ts"]

        window = self._recent_ts[user_id]
        window.append(ts)
        cutoff = ts - timedelta(seconds=self.velocity_window_seconds)
        while window and window[0] <= cutoff:
            window.popleft()

        self._amount_sum[user_id] += txn["amount"]
        self._amount_count[user_id] += 1
        self._known_devices[user_id].add(txn["device_id"])
        self._last_city[user_id] = txn["city"]
        self._last_ts[user_id] = ts


if __name__ == "__main__":
    # tiny sanity check: two normal transactions, then an obviously-fraudy one
    from datetime import datetime

    store = FeatureStore()
    base = datetime(2026, 1, 1, 12, 0, 0)

    txns = [
        {"user_id": "u1", "ts": base, "amount": 500, "device_id": "phone", "city": "Mumbai"},
        {"user_id": "u1", "ts": base + timedelta(hours=5), "amount": 520,
         "device_id": "phone", "city": "Mumbai"},
        {"user_id": "u1", "ts": base + timedelta(hours=5, minutes=2), "amount": 3000,
         "device_id": "unknown_laptop", "city": "Delhi"},
    ]

    for tx in txns:
        feats = store.compute_features(tx)  # compute FIRST
        store.update(tx)                    # update SECOND
        print(tx["ts"], "->", feats)
