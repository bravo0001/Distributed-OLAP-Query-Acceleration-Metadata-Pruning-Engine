"""Automated 1,000,000-row benchmark comparing Naive Full Scan vs Metadata Pruned Scan."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import grpc

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from api.grpc_server import create_server
from benchmarks.stream_producer import stream_events
from proto import pipeline_pb2, pipeline_pb2_grpc

TOTAL_ROWS = 1_000_000
BATCH_SIZE = 50_000
BASE_TIMESTAMP = 1700000000


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB ({num_bytes:,} B)"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.2f} KB ({num_bytes:,} B)"
    return f"{num_bytes:,} B"


def run_benchmark() -> dict[str, object]:
    """Ingest 1M rows over gRPC and benchmark Naive Full Scan vs Metadata Pruned Scan."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        db_path = tmp_path / "catalog.db"
        lake_dir = tmp_path / "data_lake"

        server, servicer, catalog, port = create_server(
            host="127.0.0.1",
            port=0,
            db_path=db_path,
            storage_dir=lake_dir,
            batch_size=BATCH_SIZE,
        )
        target = f"127.0.0.1:{port}"

        try:
            print(f"Streaming {TOTAL_ROWS:,} synthetic events across {TOTAL_ROWS // BATCH_SIZE} partitions via gRPC ({target})...")
            ingest_resp = stream_events(
                target=target,
                total_rows=TOTAL_ROWS,
                mode="clustered",
                batch_size=BATCH_SIZE,
                base_timestamp=BASE_TIMESTAMP,
            )
            print(
                f"Ingested {ingest_resp.rows_ingested:,} rows into "
                f"{ingest_resp.partitions_created} partitions in {ingest_resp.processing_time_ms:.2f} ms.\n"
            )

            # Selective query covering partitions 13..16 in time, region="ap-south-1", status_code=500
            query_kwargs = {
                "min_timestamp": BASE_TIMESTAMP + 13 * 3600,
                "max_timestamp": BASE_TIMESTAMP + 17 * 3600 - 1,
                "region": "ap-south-1",
                "status_code": 500,
            }

            with grpc.insecure_channel(target, options=[("grpc.enable_http_proxy", 0)]) as channel:
                stub = pipeline_pb2_grpc.OLAPEngineStub(channel)

                naive_resp = stub.ExecuteQuery(
                    pipeline_pb2.QueryRequest(**query_kwargs, use_pruning=False)
                )

                # Ensure strictly cold cache before measuring Metadata Pruned Scan
                servicer.optimizer.clear_cache()
                pruned_resp = stub.ExecuteQuery(
                    pipeline_pb2.QueryRequest(**query_kwargs, use_pruning=True)
                )

            assert naive_resp.matching_rows_count == pruned_resp.matching_rows_count
            assert pruned_resp.matching_rows_count > 0

            naive_skipped_pct = (
                (naive_resp.total_partitions - naive_resp.partitions_scanned)
                / naive_resp.total_partitions
                * 100.0
            )
            pruned_skipped_pct = (
                (pruned_resp.total_partitions - pruned_resp.partitions_scanned)
                / pruned_resp.total_partitions
                * 100.0
            )
            speedup = (
                naive_resp.latency_ms / pruned_resp.latency_ms
                if pruned_resp.latency_ms > 0
                else float("inf")
            )

            print(
                f"Query: min_timestamp={query_kwargs['min_timestamp']}, "
                f"max_timestamp={query_kwargs['max_timestamp']}, "
                f"region='{query_kwargs['region']}', status_code={query_kwargs['status_code']}"
            )
            print(
                f"Matching Rows Verified: {pruned_resp.matching_rows_count:,} "
                f"(Zone-Map Pruned: {pruned_resp.eliminated_by_zonemap}, "
                f"Bloom Pruned: {pruned_resp.eliminated_by_bloom})\n"
            )

            print("| Scan Mode | Partitions Scanned | Files Skipped (%) | Disk Bytes Read | Query Latency (ms) | Speedup Factor |")
            print("|---|---:|---:|---:|---:|---:|")
            print(
                f"| Naive Full Scan | {naive_resp.partitions_scanned} / {naive_resp.total_partitions} "
                f"| {naive_skipped_pct:.2f}% | {_format_bytes(naive_resp.bytes_read_from_disk)} "
                f"| {naive_resp.latency_ms:.2f} ms | 1.00x |"
            )
            print(
                f"| Metadata Pruned Scan (Cold Cache) | {pruned_resp.partitions_scanned} / {pruned_resp.total_partitions} "
                f"| {pruned_skipped_pct:.2f}% | {_format_bytes(pruned_resp.bytes_read_from_disk)} "
                f"| {pruned_resp.latency_ms:.2f} ms | {speedup:.2f}x |"
            )

            return {
                "rows_ingested": ingest_resp.rows_ingested,
                "partitions_created": ingest_resp.partitions_created,
                "matching_rows_count": pruned_resp.matching_rows_count,
                "naive": naive_resp,
                "pruned": pruned_resp,
                "speedup": speedup,
            }
        finally:
            server.stop(grace=1)
            catalog.close()


if __name__ == "__main__":
    run_benchmark()
