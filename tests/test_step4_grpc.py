"""Integration tests for Step 4: gRPC OLAPEngine server and stream producer."""

from __future__ import annotations

import json
from pathlib import Path

import grpc
import pytest

from api.grpc_server import create_server
from benchmarks.stream_producer import stream_events
from proto import pipeline_pb2, pipeline_pb2_grpc


class TestGRPCService:
    def test_stream_ingest_and_execute_query(self, tmp_path: Path) -> None:
        db_path = tmp_path / "catalog.db"
        lake_dir = tmp_path / "data_lake"

        server, servicer, catalog, port = create_server(
            host="127.0.0.1",
            port=0,
            db_path=db_path,
            storage_dir=lake_dir,
            batch_size=5_000,
        )
        target = f"127.0.0.1:{port}"
        try:
            ingest_resp = stream_events(
                target=target,
                total_rows=20_000,
                mode="clustered",
                batch_size=5_000,
            )
            assert ingest_resp.rows_ingested == 20_000
            assert ingest_resp.partitions_created == 4
            assert ingest_resp.processing_time_ms > 0

            query_req_kwargs = {
                "min_timestamp": 1700000000 + 3 * 3600,
                "max_timestamp": 1700000000 + 4 * 3600 - 1,
                "region": "ap-south-1",
                "status_code": 500,
            }

            with grpc.insecure_channel(target, options=[("grpc.enable_http_proxy", 0)]) as channel:
                stub = pipeline_pb2_grpc.OLAPEngineStub(channel)

                naive = stub.ExecuteQuery(
                    pipeline_pb2.QueryRequest(**query_req_kwargs, use_pruning=False)
                )
                servicer.optimizer.clear_cache()
                pruned = stub.ExecuteQuery(
                    pipeline_pb2.QueryRequest(**query_req_kwargs, use_pruning=True)
                )

            assert pruned.matching_rows_count == naive.matching_rows_count
            assert pruned.matching_rows_count > 0
            assert pruned.total_partitions == 4
            assert pruned.partitions_scanned == 1
            assert pruned.eliminated_by_zonemap == 3
            assert pruned.io_reduction_pct >= 70.0

            plan = json.loads(pruned.explain_plan_json)
            assert plan["mode"] == "pruned_scan"
            assert plan["partitions_scanned"] == 1
        finally:
            server.stop(grace=1)
            catalog.close()

    def test_skewed_stream_mode(self, tmp_path: Path) -> None:
        db_path = tmp_path / "catalog.db"
        lake_dir = tmp_path / "data_lake"

        server, _, catalog, port = create_server(
            host="127.0.0.1",
            port=0,
            db_path=db_path,
            storage_dir=lake_dir,
            batch_size=2_500,
        )
        target = f"127.0.0.1:{port}"
        try:
            ingest_resp = stream_events(
                target=target,
                total_rows=5_000,
                mode="skewed",
                batch_size=2_500,
            )
            assert ingest_resp.rows_ingested == 5_000
            assert ingest_resp.partitions_created == 2

            with grpc.insecure_channel(target, options=[("grpc.enable_http_proxy", 0)]) as channel:
                stub = pipeline_pb2_grpc.OLAPEngineStub(channel)
                resp = stub.ExecuteQuery(
                    pipeline_pb2.QueryRequest(region="us-east-1", status_code=200, use_pruning=True)
                )
            assert resp.matching_rows_count > 0
        finally:
            server.stop(grace=1)
            catalog.close()
