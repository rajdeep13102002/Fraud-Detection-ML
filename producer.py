"""
Pushes one simulated transaction stream onto a Kafka topic, at a
configurable rate, the way a real payments system would publish each
transaction as it happens instead of handing you a batch file.

Keyed by user_id: Kafka guarantees ordering only within a partition, and
messages with the same key always land on the same partition. Keying by
user_id means each user's transactions arrive in order, which is exactly
what the feature store's compute-then-update logic assumes.
"""

import argparse
import json
import time

from kafka import KafkaProducer

from simulator import generate_stream

BOOTSTRAP_SERVERS = "localhost:9092"
TOPIC = "transactions"


def serialize(txn: dict) -> bytes:
    # datetime isn't JSON-native; store it as ISO-8601 and parse it back
    # on the consumer side.
    txn = {**txn, "ts": txn["ts"].isoformat()}
    return json.dumps(txn).encode("utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, default=200.0,
                         help="transactions per second to publish")
    parser.add_argument("--seed", type=int, default=123,
                         help="stream seed (123 = same fresh stream stream_demo.py uses)")
    args = parser.parse_args()

    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP_SERVERS,
        value_serializer=serialize,
        key_serializer=lambda k: k.encode("utf-8"),
    )

    stream = generate_stream(seed=args.seed)
    print(f"publishing {len(stream)} transactions to '{TOPIC}' at {args.rate}/s "
          f"(seed={args.seed})")

    delay = 1.0 / args.rate if args.rate > 0 else 0.0
    t_start = time.perf_counter()

    for i, txn in enumerate(stream, start=1):
        producer.send(TOPIC, key=txn["user_id"], value=txn)
        if delay:
            time.sleep(delay)
        if i % 2000 == 0:
            elapsed = time.perf_counter() - t_start
            print(f"  sent {i}/{len(stream)} ({i / elapsed:.0f} actual/s)")

    producer.flush()
    elapsed = time.perf_counter() - t_start
    print(f"done: {len(stream)} transactions in {elapsed:.1f}s "
          f"({len(stream) / elapsed:.0f} actual/s)")


if __name__ == "__main__":
    main()
