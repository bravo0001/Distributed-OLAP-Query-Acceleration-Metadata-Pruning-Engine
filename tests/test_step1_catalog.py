"""Unit tests for Step 1: BloomFilter and MetadataCatalog."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from engine.bloom_filter import BloomFilter
from engine.catalog import MetadataCatalog


class TestBloomFilter:
    def test_zero_false_negatives_and_roundtrip_serialization(self) -> None:
        bf = BloomFilter(expected_items=5000, false_positive_rate=0.01)
        items: list[str | int] = [f"region-{i}" for i in range(1000)] + list(range(10000, 11000))

        for item in items:
            bf.add(item)

        for item in items:
            assert bf.might_contain(item) is True

        raw = bf.to_bytes()
        assert isinstance(raw, bytes)

        restored = BloomFilter.from_bytes(raw)
        assert restored.m == bf.m
        assert restored.k == bf.k
        assert restored.expected_items == bf.expected_items
        assert restored.false_positive_rate == pytest.approx(bf.false_positive_rate)

        for item in items:
            assert restored.might_contain(item) is True

    def test_false_positive_rate_within_bounds(self) -> None:
        bf = BloomFilter(expected_items=2000, false_positive_rate=0.01)
        for i in range(2000):
            bf.add(f"present-{i}")

        probes = 2000
        false_positives = sum(1 for i in range(probes) if bf.might_contain(f"absent-{i}"))
        assert false_positives / probes < 0.03

    def test_invalid_init_and_corrupted_bytes(self) -> None:
        with pytest.raises(ValueError):
            BloomFilter(expected_items=0)
        with pytest.raises(ValueError):
            BloomFilter(false_positive_rate=0.0)
        with pytest.raises(ValueError):
            BloomFilter(false_positive_rate=1.0)
        with pytest.raises(ValueError):
            BloomFilter.from_bytes(b"short")
        with pytest.raises(ValueError):
            BloomFilter.from_bytes(b"BAD!" + b"\x00" * 40)


class TestMetadataCatalog:
    def test_wal_mode_enabled(self, tmp_path: Path) -> None:
        db_path = tmp_path / "catalog.db"
        with MetadataCatalog(db_path=db_path) as catalog:
            row = catalog._conn.execute("PRAGMA journal_mode;").fetchone()
            assert row is not None
            assert str(row[0]).lower() == "wal"

    def test_snapshot_isolation_and_bloom_blob_roundtrip(self, tmp_path: Path) -> None:
        db_path = tmp_path / "catalog.db"
        with MetadataCatalog(db_path=db_path) as catalog:
            assert catalog.get_active_partitions() == []

            snap1 = catalog.create_snapshot("Initial load")
            snap2 = catalog.create_snapshot("Second batch")
            assert snap2 > snap1

            region_bf1 = BloomFilter(expected_items=100, false_positive_rate=0.01)
            region_bf1.add("us-east")
            region_bf1.add("eu-west")

            status_bf1 = BloomFilter(expected_items=100, false_positive_rate=0.01)
            status_bf1.add("COMPLETED")
            status_bf1.add("PENDING")

            p1_id = catalog.register_partition(
                {
                    "file_path": "storage/part_0001.parquet",
                    "snapshot_id": snap1,
                    "is_active": 1,
                    "row_count": 10000,
                    "file_size_bytes": 524288,
                    "min_timestamp": 1700000000,
                    "max_timestamp": 1700003600,
                    "min_user_id": 1,
                    "max_user_id": 5000,
                    "min_amount": 1.25,
                    "max_amount": 999.95,
                    "region_bloom": region_bf1.to_bytes(),
                    "status_bloom": status_bf1.to_bytes(),
                }
            )
            assert p1_id >= 1

            region_bf2 = BloomFilter(expected_items=100, false_positive_rate=0.01)
            region_bf2.add("ap-south")
            status_bf2 = BloomFilter(expected_items=100, false_positive_rate=0.01)
            status_bf2.add("FAILED")

            catalog.register_partition(
                {
                    "file_path": "storage/part_0002.parquet",
                    "snapshot_id": snap2,
                    "is_active": 1,
                    "row_count": 15000,
                    "file_size_bytes": 786432,
                    "min_timestamp": 1700003601,
                    "max_timestamp": 1700007200,
                    "min_user_id": 5001,
                    "max_user_id": 10000,
                    "min_amount": 5.00,
                    "max_amount": 2500.00,
                    "region_bloom": region_bf2.to_bytes(),
                    "status_bloom": status_bf2.to_bytes(),
                }
            )

            # Inactive partition should never be returned by get_active_partitions
            catalog.register_partition(
                {
                    "file_path": "storage/part_inactive.parquet",
                    "snapshot_id": snap2,
                    "is_active": 0,
                    "row_count": 500,
                    "file_size_bytes": 1024,
                    "min_timestamp": 1700000000,
                    "max_timestamp": 1700000100,
                    "min_user_id": 1,
                    "max_user_id": 100,
                    "min_amount": 0.5,
                    "max_amount": 10.0,
                    "region_bloom": None,
                    "status_bloom": None,
                }
            )

            # Time travel to snapshot 1 sees only partition 1
            snap1_parts = catalog.get_active_partitions(snapshot_id=snap1)
            assert len(snap1_parts) == 1
            assert snap1_parts[0]["file_path"] == "storage/part_0001.parquet"
            assert snap1_parts[0]["min_amount"] == pytest.approx(1.25)
            assert snap1_parts[0]["max_amount"] == pytest.approx(999.95)

            restored_region = BloomFilter.from_bytes(snap1_parts[0]["region_bloom"])
            assert restored_region.might_contain("us-east") is True
            assert restored_region.might_contain("eu-west") is True
            assert restored_region.might_contain("ap-south") is False

            restored_status = BloomFilter.from_bytes(snap1_parts[0]["status_bloom"])
            assert restored_status.might_contain("COMPLETED") is True
            assert restored_status.might_contain("FAILED") is False

            # Default (latest snapshot) sees both active partitions
            latest_parts = catalog.get_active_partitions()
            assert [p["file_path"] for p in latest_parts] == [
                "storage/part_0001.parquet",
                "storage/part_0002.parquet",
            ]

    def test_schema_columns_present(self, tmp_path: Path) -> None:
        db_path = tmp_path / "schema_check.db"
        with MetadataCatalog(db_path=db_path):
            pass

        conn = sqlite3.connect(str(db_path))
        try:
            snap_cols = {row[1] for row in conn.execute("PRAGMA table_info(snapshots)").fetchall()}
            assert snap_cols == {"snapshot_id", "created_at_ts", "description"}

            part_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(partition_metadata)").fetchall()
            }
            assert part_cols == {
                "id",
                "file_path",
                "snapshot_id",
                "is_active",
                "row_count",
                "file_size_bytes",
                "min_timestamp",
                "max_timestamp",
                "min_user_id",
                "max_user_id",
                "min_amount",
                "max_amount",
                "region_bloom",
                "status_bloom",
            }
        finally:
            conn.close()
