"""gRPC synthetic event producer supporting clustered and skewed traffic modes."""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Iterator
from pathlib import Path

import grpc

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from proto import pipeline_pb2, pipeline_pb2_grpc


def generate_synthetic_events(
    total_rows: int = 100_000,
    mode: str = "clustered",
    batch_size: int = 50_000,
    base_timestamp: int = 1700000000,
    seed: int = 42,
) -> Iterator[pipeline_pb2.EventRecord]:
    """Yield EventRecord protobuf messages in 'clustered' or 'skewed' distribution mode."""
    if mode not in ("clustered", "skewed"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'clustered' or 'skewed'.")

    rng = random.Random(seed)
    num_partitions = max(1, (total_rows + batch_size - 1) // batch_size)
    target_partition = int(num_partitions * 0.75)  # e.g. partition 15 out of 20
    nearby_partitions = {max(0, target_partition - 1), min(num_partitions - 1, target_partition + 1)}

    base_regions = ("us-east-1", "us-west-2", "eu-west-1", "eu-central-1")
    base_statuses = (200, 201, 204, 400, 404)

    for idx in range(total_rows):
        part_idx = idx // batch_size

        if mode == "clustered":
            window_start = base_timestamp + part_idx * 3600
            timestamp = window_start + (idx % 3599)

            if part_idx == target_partition:
                if idx % 100 == 0:
                    region = "ap-south-1"
                    status_code = 500
                elif idx % 5 == 0:
                    region = "ap-south-1"
                    status_code = base_statuses[idx % len(base_statuses)]
                else:
                    region = base_regions[idx % len(base_regions)]
                    status_code = base_statuses[idx % len(base_statuses)]
            elif part_idx in nearby_partitions:
                region = "ap-south-1" if idx % 10 == 0 else base_regions[idx % len(base_regions)]
                status_code = base_statuses[idx % len(base_statuses)]
            else:
                region = base_regions[idx % len(base_regions)]
                status_code = base_statuses[idx % len(base_statuses)]
        else:
            # Skewed mode: 80% hot traffic in us-east-1 / 200 within a tight time burst
            if rng.random() < 0.80:
                timestamp = base_timestamp + rng.randint(0, 7200)
                region = "us-east-1"
                status_code = 200
            else:
                timestamp = base_timestamp + rng.randint(0, num_partitions * 3600 - 1)
                region = rng.choice(("us-west-2", "eu-west-1", "ap-south-1"))
                status_code = rng.choice((400, 404, 500))

        yield pipeline_pb2.EventRecord(
            timestamp=timestamp,
            user_id=1000 + (idx % 100_000),
            region=region,
            amount=round(10.0 + (idx % 500) + rng.random(), 2),
            status_code=status_code,
        )


def stream_events(
    target: str = "localhost:50051",
    total_rows: int = 100_000,
    mode: str = "clustered",
    batch_size: int = 50_000,
    base_timestamp: int = 1700000000,
    seed: int = 42,
) -> pipeline_pb2.IngestBatchResponse:
    """Stream synthetic events to the gRPC OLAPEngine.StreamIngest endpoint."""
    with grpc.insecure_channel(target, options=[("grpc.enable_http_proxy", 0)]) as channel:
        stub = pipeline_pb2_grpc.OLAPEngineStub(channel)
        events = generate_synthetic_events(
            total_rows=total_rows,
            mode=mode,
            batch_size=batch_size,
            base_timestamp=base_timestamp,
            seed=seed,
        )
        return stub.StreamIngest(events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stream synthetic OLAP events via gRPC.")
    parser.add_argument("--target", default="localhost:50051")
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--mode", choices=["clustered", "skewed"], default="clustered")
    parser.add_argument("--batch-size", type=int, default=50_000)
    args = parser.parse_args()

    resp = stream_events(
        target=args.target,
        total_rows=args.count,
        mode=args.mode,
        batch_size=args.batch_size,
    )
    print(
        f"Streamed {resp.rows_ingested} rows into {resp.partitions_created} partitions "
        f"in {resp.processing_time_ms:.2f} ms"
    )
