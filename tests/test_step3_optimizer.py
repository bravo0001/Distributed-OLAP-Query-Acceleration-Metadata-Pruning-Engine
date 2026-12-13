"""Unit tests for Step 3: QueryOptimizer, Pruning, EXPLAIN ANALYZE, and LRU Cache."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from engine.catalog import MetadataCatalog
from engine.ingestion import MicroBatchIngestor
from engine.query_optimizer import QueryOptimizer


def _build_partitioned_lake(tmp_path: Path) -> tuple[MetadataCatalog, list[int]]:
    """Ingest 20 sequential time-windowed partitions with distinct region/status distributions."""
    db_path = tmp_path / "catalog.db"
    lake_dir = tmp_path / "data_lake"
    catalog = MetadataCatalog(db_path=db_path)
    ingestor = MicroBatchIngestor(catalog=catalog, storage_dir=lake_dir, batch_size=500)
    rng = random.Random(12345)

    snapshots: list[int] = []
    for p_idx in range(20):
        base_ts = 1700000000 + p_idx * 1000
        # Vary regions/statuses per partition so Bloom filters can prune partitions
        if p_idx in (5, 6):
            regions = ["us-east", "eu-west"]
            statuses = ["COMPLETED", "PENDING"]
        elif p_idx == 12:
            regions = ["ap-south", "us-west"]
            statuses = ["FAILED", "REFUNDED"]
        else:
            regions = ["eu-central", "sa-east"]
            statuses = ["PENDING", "CANCELLED"]

        batch = []
        for i in range(500):
            batch.append(
                {
                    "timestamp": base_ts + (i * 2) % 990,
                    "user_id": (p_idx * 1000) + (i % 900),
                    "region": regions[i % len(regions)],
                    "amount": round(10.0 + p_idx * 25.0 + rng.uniform(0.0, 20.0), 2),
                    "status_code": statuses[i % len(statuses)],
                }
            )
        snapshots.extend(ingestor.ingest_batch(batch))

    return catalog, snapshots


class TestQueryOptimizer:
    def test_pruned_matches_naive_full_scan_100_percent(self, tmp_path: Path) -> None:
        catalog, snapshots = _build_partitioned_lake(tmp_path)
        try:
            optimizer = QueryOptimizer(catalog=catalog, max_cache_entries=32)

            filter_cases = [
                {},
                {"min_timestamp": 1700005100, "max_timestamp": 1700006800},
                {"region": "us-east"},
                {"status_code": "FAILED"},
                {"min_amount": 310.0, "max_amount": 335.0},
                {"min_user_id": 12000, "max_user_id": 12500},
                {
                    "min_timestamp": 1700005000,
                    "max_timestamp": 1700007000,
                    "region": "us-east",
                    "status_code": "COMPLETED",
                    "min_amount": 135.0,
                },
                {"region": "non-existent-region"},
            ]

            for filters in filter_cases:
                optimizer.clear_cache()
                pruned = optimizer.execute_query(
                    filters=filters,
                    columns=["user_id", "amount"],
                    use_pruning=True,
                    use_cache=True,
                )
                naive = optimizer.execute_query(
                    filters=filters,
                    columns=["user_id", "amount"],
                    use_pruning=False,
                    use_cache=False,
                )

                assert pruned["matching_rows_count"] == naive["matching_rows_count"]
                assert len(pruned["records"]) <= 100
                assert len(naive["records"]) <= 100
                if pruned["records"]:
                    assert set(pruned["records"][0].keys()) == {"user_id", "amount"}
                assert pruned["explain_plan"]["mode"] == "pruned_scan"
                assert naive["explain_plan"]["mode"] == "naive_full_scan"
                assert naive["explain_plan"]["eliminated_by_zonemap"] == 0
                assert naive["explain_plan"]["eliminated_by_bloom"] == 0
                assert naive["explain_plan"]["partitions_scanned"] == len(snapshots)
        finally:
            catalog.close()

    def test_selective_pruning_rate_and_lru_cache_hit(self, tmp_path: Path) -> None:
        catalog, snapshots = _build_partitioned_lake(tmp_path)
        try:
            optimizer = QueryOptimizer(catalog=catalog, max_cache_entries=32)

            # Only partition 5 has timestamp in [1700005000, 1700005999] AND region == "us-east"
            selective_filters = {
                "min_timestamp": 1700005000,
                "max_timestamp": 1700006999,
                "region": "us-east",
                "status_code": "COMPLETED",
            }
            cols = ["timestamp", "region", "amount"]

            first_run = optimizer.execute_query(
                filters=selective_filters,
                columns=cols,
                use_pruning=True,
                use_cache=True,
            )
            plan1 = first_run["explain_plan"]

            expected_keys = {
                "mode",
                "snapshot_id",
                "total_partitions",
                "eliminated_by_zonemap",
                "eliminated_by_bloom",
                "partitions_scanned",
                "cache_hits",
                "disk_reads",
                "bytes_read_from_disk",
                "io_reduction_pct",
                "latency_ms",
            }
            assert expected_keys.issubset(plan1.keys())
            assert plan1["snapshot_id"] == snapshots[-1]
            assert plan1["total_partitions"] == 20

            pruned_count = plan1["eliminated_by_zonemap"] + plan1["eliminated_by_bloom"]
            assert pruned_count / plan1["total_partitions"] >= 0.85
            assert plan1["partitions_scanned"] == 2
            assert plan1["disk_reads"] == 2
            assert plan1["cache_hits"] == 0
            assert plan1["bytes_read_from_disk"] > 0
            assert plan1["io_reduction_pct"] >= 85.0

            # Second identical run should be served 100% from LRU cache
            second_run = optimizer.execute_query(
                filters=selective_filters,
                columns=cols,
                use_pruning=True,
                use_cache=True,
            )
            plan2 = second_run["explain_plan"]
            assert second_run["matching_rows_count"] == first_run["matching_rows_count"]
            assert plan2["disk_reads"] == 0
            assert plan2["bytes_read_from_disk"] == 0
            assert plan2["cache_hits"] == plan2["partitions_scanned"]
            assert plan2["io_reduction_pct"] == pytest.approx(100.0)

            # Also verify Bloom pruning directly across all partitions when no timestamp range is set
            bloom_only = optimizer.execute_query(
                filters={"region": "ap-south"},
                columns=["region", "status_code"],
                use_pruning=True,
                use_cache=False,
            )
            bloom_plan = bloom_only["explain_plan"]
            assert bloom_plan["eliminated_by_zonemap"] == 0
            assert bloom_plan["eliminated_by_bloom"] == 19
            assert bloom_plan["partitions_scanned"] == 1
            assert bloom_plan["disk_reads"] == 1
        finally:
            catalog.close()

    def test_lru_cache_eviction_and_time_travel(self, tmp_path: Path) -> None:
        catalog, snapshots = _build_partitioned_lake(tmp_path)
        try:
            optimizer = QueryOptimizer(catalog=catalog, max_cache_entries=2)

            # Time travel to snapshot 10 sees only first 10 partitions
            tt_res = optimizer.execute_query(
                filters={},
                columns=["timestamp"],
                snapshot_id=snapshots[9],
                use_pruning=True,
                use_cache=True,
            )
            assert tt_res["explain_plan"]["snapshot_id"] == snapshots[9]
            assert tt_res["explain_plan"]["total_partitions"] == 10
            assert tt_res["matching_rows_count"] == 5000
            # Cache capacity was 2, so only 2 most-recent entries remain cached
            assert len(optimizer._cache) == 2
        finally:
            catalog.close()
