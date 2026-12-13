"""gRPC server wrapping MicroBatchIngestor and QueryOptimizer on port 50051."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from engine.catalog import MetadataCatalog
from engine.ingestion import MicroBatchIngestor
from engine.query_optimizer import QueryOptimizer
from proto import pipeline_pb2, pipeline_pb2_grpc


class OLAPEngineServicer(pipeline_pb2_grpc.OLAPEngineServicer):
    """gRPC servicer for streaming ingestion and pruned analytical queries."""

    def __init__(
        self,
        catalog: MetadataCatalog,
        storage_dir: str | Path = "storage/data_lake",
        batch_size: int = 50_000,
        max_cache_entries: int = 32,
    ) -> None:
        self.catalog = catalog
        self.ingestor = MicroBatchIngestor(
            catalog=catalog,
            storage_dir=storage_dir,
            batch_size=batch_size,
        )
        self.optimizer = QueryOptimizer(
            catalog=catalog,
            max_cache_entries=max_cache_entries,
        )
        self._ingest_lock = threading.Lock()

    def StreamIngest(
        self,
        request_iterator: object,
        context: grpc.ServicerContext,
    ) -> pipeline_pb2.IngestBatchResponse:
        """Consume a stream of EventRecord messages and flush sorted Parquet partitions."""
        start = time.perf_counter()
        rows_ingested = 0
        partitions_created = 0

        with self._ingest_lock:
            for record in request_iterator:
                snap_id = self.ingestor.ingest(
                    {
                        "timestamp": int(record.timestamp),
                        "user_id": int(record.user_id),
                        "region": record.region,
                        "amount": float(record.amount),
                        "status_code": int(record.status_code),
                    }
                )
                rows_ingested += 1
                if snap_id is not None:
                    partitions_created += 1

            tail_snap_id = self.ingestor.flush()
            if tail_snap_id is not None:
                partitions_created += 1

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return pipeline_pb2.IngestBatchResponse(
            rows_ingested=rows_ingested,
            partitions_created=partitions_created,
            processing_time_ms=elapsed_ms,
        )

    def ExecuteQuery(
        self,
        request: pipeline_pb2.QueryRequest,
        context: grpc.ServicerContext,
    ) -> pipeline_pb2.QueryResponse:
        """Execute an analytical query with optional metadata pruning."""
        filters: dict[str, object] = {}
        if request.min_timestamp != 0:
            filters["min_timestamp"] = int(request.min_timestamp)
        if request.max_timestamp != 0:
            filters["max_timestamp"] = int(request.max_timestamp)
        if request.min_amount != 0.0:
            filters["min_amount"] = float(request.min_amount)
        if request.region:
            filters["region"] = request.region
        if request.status_code != 0:
            filters["status_code"] = int(request.status_code)

        snapshot_id = int(request.snapshot_id) if request.snapshot_id > 0 else None

        result = self.optimizer.execute_query(
            filters=filters,
            snapshot_id=snapshot_id,
            use_pruning=bool(request.use_pruning),
        )
        plan = result["explain_plan"]

        return pipeline_pb2.QueryResponse(
            matching_rows_count=int(result["matching_rows_count"]),
            total_partitions=int(plan["total_partitions"]),
            partitions_scanned=int(plan["partitions_scanned"]),
            eliminated_by_zonemap=int(plan["eliminated_by_zonemap"]),
            eliminated_by_bloom=int(plan["eliminated_by_bloom"]),
            bytes_read_from_disk=int(plan["bytes_read_from_disk"]),
            io_reduction_pct=float(plan["io_reduction_pct"]),
            latency_ms=float(plan["latency_ms"]),
            explain_plan_json=json.dumps(plan),
        )


def create_server(
    host: str = "[::]",
    port: int = 50051,
    db_path: str | Path = "storage/catalog.db",
    storage_dir: str | Path = "storage/data_lake",
    batch_size: int = 50_000,
    max_workers: int = 4,
) -> tuple[grpc.Server, OLAPEngineServicer, MetadataCatalog, int]:
    """Instantiate, bind, and start the gRPC OLAPEngine server."""
    catalog = MetadataCatalog(db_path=db_path)
    servicer = OLAPEngineServicer(
        catalog=catalog,
        storage_dir=storage_dir,
        batch_size=batch_size,
    )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    pipeline_pb2_grpc.add_OLAPEngineServicer_to_server(servicer, server)
    bound_port = server.add_insecure_port(f"{host}:{port}")
    server.start()
    return server, servicer, catalog, bound_port


def serve(
    host: str = "[::]",
    port: int = 50051,
    db_path: str | Path = "storage/catalog.db",
    storage_dir: str | Path = "storage/data_lake",
    batch_size: int = 50_000,
) -> None:
    """Run the gRPC server until interrupted."""
    server, _, catalog, bound_port = create_server(
        host=host,
        port=port,
        db_path=db_path,
        storage_dir=storage_dir,
        batch_size=batch_size,
    )
    print(f"OLAPEngine gRPC server listening on {host}:{bound_port}")
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(grace=2)
    finally:
        catalog.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the OLAPEngine gRPC server.")
    parser.add_argument("--host", default="[::]")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--db-path", default="storage/catalog.db")
    parser.add_argument("--storage-dir", default="storage/data_lake")
    parser.add_argument("--batch-size", type=int, default=50_000)
    args = parser.parse_args()
    serve(
        host=args.host,
        port=args.port,
        db_path=args.db_path,
        storage_dir=args.storage_dir,
        batch_size=args.batch_size,
    )
