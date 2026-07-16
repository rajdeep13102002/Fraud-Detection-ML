"""
Generates a synthetic, chronologically-ordered stream of card transactions,
with a small fraction of them labeled as fraud.

Why simulate instead of using a real dataset? We need ground truth (is_fraud)
for every transaction to train and evaluate against, and we need to KNOW the
exact fraud pattern so we can verify our features actually catch it. Real
fraud datasets are either unlabeled, tiny, or NDA'd by banks.

Design:
  - A pool of Users, each with a home city, a small set of "known" devices,
    and a running average spend (their normal habit).
  - Normal transactions: home city, a known device, amount near their average.
  - Fraud bursts: once in a while, a user's card gets "compromised". We then
    emit 3-8 rapid-fire transactions (20-180s apart) from a brand-new device,
    in a city that is NOT their home city, at 2-8x their average spend,
    biased towards nighttime hours. This mirrors "someone stole the card
    number and is burning through it fast before it gets blocked."

Everything here is pure Python + stdlib `random` (seeded for reproducibility)
so Phase 1 has zero infrastructure dependencies.
"""

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

CITIES = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Pune", "Kolkata"]
MERCHANTS = [
    "Amazon", "Flipkart", "Swiggy", "Zomato", "BigBasket", "Uber",
    "Reliance Trends", "IRCTC", "Netflix", "PVR Cinemas", "Apollo Pharmacy",
]


@dataclass
class User:
    user_id: str
    home_city: str
    avg_spend: float          # typical transaction amount for this user (INR)
    known_devices: list = field(default_factory=list)

    def new_device_id(self) -> str:
        return f"dev_{self.user_id}_{len(self.known_devices)}"


def make_users(n_users: int, rng: random.Random) -> list[User]:
    """Build a population of users with distinct spending habits."""
    users = []
    for i in range(n_users):
        user = User(
            user_id=f"user_{i:04d}",
            home_city=rng.choice(CITIES),
            avg_spend=rng.uniform(300, 4000),  # INR, varies a lot person to person
        )
        # everyone starts with 1-2 devices they normally transact from
        for _ in range(rng.randint(1, 2)):
            user.known_devices.append(user.new_device_id())
        users.append(user)
    return users


def _make_txn(txn_id, user, ts, amount, merchant, device_id, city, is_fraud, rng):
    return {
        "txn_id": txn_id,
        "user_id": user.user_id,
        "ts": ts,
        "amount": round(amount, 2),
        "merchant": merchant,
        "device_id": device_id,
        "city": city,
        "is_fraud": int(is_fraud),
    }


def _normal_txn(txn_id, user, ts, rng):
    """A transaction consistent with the user's normal habits."""
    amount = max(50.0, rng.gauss(user.avg_spend, user.avg_spend * 0.3))
    return _make_txn(
        txn_id, user, ts,
        amount=amount,
        merchant=rng.choice(MERCHANTS),
        device_id=rng.choice(user.known_devices),
        city=user.home_city,
        is_fraud=False,
        rng=rng,
    )


def _fraud_burst(txn_id_start, user, start_ts, rng):
    """
    A burst of 3-8 rapid fraudulent transactions: new device, different city,
    inflated amount, biased towards night. Returns (list_of_txns, next_txn_id).
    """
    burst_len = rng.randint(3, 8)
    fraud_device = f"dev_{user.user_id}_fraud_{rng.randint(1000, 9999)}"
    fraud_city = rng.choice([c for c in CITIES if c != user.home_city])

    # bias the burst towards nighttime (22:00-05:00) most of the time
    if rng.random() < 0.8:
        night_hour = rng.choice([22, 23, 0, 1, 2, 3, 4])
        ts = start_ts.replace(hour=night_hour, minute=rng.randint(0, 59), second=0)
        if ts < start_ts:
            ts += timedelta(days=1)
    else:
        ts = start_ts

    txns = []
    txn_id = txn_id_start
    for _ in range(burst_len):
        amount = user.avg_spend * rng.uniform(2.0, 8.0)
        txns.append(_make_txn(
            txn_id, user, ts,
            amount=amount,
            merchant=rng.choice(MERCHANTS),
            device_id=fraud_device,
            city=fraud_city,
            is_fraud=True,
            rng=rng,
        ))
        txn_id += 1
        ts = ts + timedelta(seconds=rng.randint(20, 180))
    return txns, txn_id


def generate_stream(
    n_users: int = 1000,
    n_days: int = 7,
    avg_txns_per_user_per_day: float = 3.0,
    fraud_burst_probability: float = 0.0007,
    seed: int = 42,
) -> list[dict]:
    """
    Generate a full chronological transaction stream across n_days.

    fraud_burst_probability is the chance, each time a user is about to
    transact normally, that their card gets compromised instead and we emit
    a fraud burst in place of that single normal transaction.

    Returns a list of transaction dicts sorted by ts (this is what a live
    system would see, in order, one at a time).
    """
    rng = random.Random(seed)
    users = make_users(n_users, rng)

    start = datetime(2026, 1, 1, 0, 0, 0)
    end = start + timedelta(days=n_days)

    all_txns = []
    txn_id = 0

    for user in users:
        t = start + timedelta(seconds=rng.randint(0, 3600))
        while t < end:
            if rng.random() < fraud_burst_probability:
                burst, txn_id = _fraud_burst(txn_id, user, t, rng)
                all_txns.extend(burst)
                # card is "blocked" after the burst — move on further out
                t = burst[-1]["ts"] + timedelta(hours=rng.uniform(6, 48))
            else:
                all_txns.append(_normal_txn(txn_id, user, t, rng))
                txn_id += 1
                # gap until this user's next transaction
                gap_hours = rng.expovariate(avg_txns_per_user_per_day / 24)
                t = t + timedelta(hours=gap_hours)

    all_txns.sort(key=lambda tx: tx["ts"])
    return all_txns


if __name__ == "__main__":
    # quick sanity check when run directly: how much fraud did we inject?
    stream = generate_stream()
    n_fraud = sum(tx["is_fraud"] for tx in stream)
    print(f"generated {len(stream)} transactions, {n_fraud} fraudulent "
          f"({100 * n_fraud / len(stream):.2f}%)")
    print("first 3 transactions:")
    for tx in stream[:3]:
        print(" ", tx)
