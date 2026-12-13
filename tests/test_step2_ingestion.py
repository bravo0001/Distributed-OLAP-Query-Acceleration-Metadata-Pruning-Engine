"""Unit tests for Step 2: MicroBatchIngestor and CompactionWorker."""

from __future__ import annotations

import random
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from engine.bloom_filter import BloomFilter
from engine.catalog import MetadataCatalog
from engine.compactor import CompactionWorker
from engine.ingestion import MicroBatchIngestor


def _generate_events(count: int, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    regions = ["us-east", "us-west", "eu-central", "ap-south"]
    statuses = ["COMPLETED", "PENDING", "FAILED", "REFUNDED"]
    events = []
    for i in range(count):
        events.append(
            {
                "timestamp": 1700000000 + rng.randint(0, 86400),
                "user_id": 1000 + (i % 5000),
                "region": regions[i % len(regions)],
                "amount": round(rng.uniform(5.0, 1500.0), 2),
                "status_code": statuses[i % len(statuses)],
            }
        )
    rng.shuffle(events)
    return events


class TestMicroBatchIngestorAndCompactor:
    def test_ingest_120k_and_compaction_with_time_travel(self, tmp_path: Path) -> None:
        db_path = tmp_path / "catalog.db"
        lake_dir = tmp_path / "data_lake"

        with MetadataCatalog(db_path=db_path) as catalog:
            ingestor = MicroBatchIngestor(
                catalog=catalog,
                storage_dir=lake_dir,
                batch_size=40_000,
            )

            events = _generate_events(120_000)
            snapshots = ingestor.ingest_batch(events)

            assert snapshots == [1, 2, 3]
            assert ingestor.flush() is None

            active_before = catalog.get_active_partitions()
            assert len(active_before) == 3

            for part in active_before:
                file_path = Path(part["file_path"])
                assert file_path.exists()
                assert file_path.name.startswith(f"partition_{part['snapshot_id']}_")
                assert part["row_count"] == 40_000
                assert part["file_size_bytes"] == file_path.stat().st_size

                pq_meta = pq.ParquetFile(file_path).metadata
                assert pq_meta.row_group(0).column(0).compression == "SNAPPY"

                table = pq.read_table(file_path)
                ts_col = table["timestamp"].to_pylist()
                reg_col = table["region"].to_pylist()
                pairs = list(zip(ts_col, reg_col))
                assert pairs == sorted(pairs)

                assert part["min_timestamp"] == min(ts_col)
                assert part["max_timestamp"] == max(ts_col)

                region_bf = BloomFilter.from_bytes(part["region_bloom"])
                for region in ("us-east", "us-west", "eu-central", "ap-south"):
                    assert region_bf.might_contain(region) is True
                assert region_bf.might_contain("mars-1") is False

                status_bf = BloomFilter.from_bytes(part["status_bloom"])
                for status in ("COMPLETED", "PENDING", "FAILED", "REFUNDED"):
                    assert status_bf.might_contain(status) is True

            # Compact the 3 small (40k < 100k) partitions into 1
            compactor = CompactionWorker(catalog=catalog, storage_dir=lake_dir)
            summary = compactor.compact_small_partitions(
                min_row_threshold=100_000,
                min_files_to_merge=3,
            )

            assert summary["status"] == "compacted"
            assert summary["files_merged"] == 3
            assert summary["rows_compacted"] == 120_000
            assert summary["new_snapshot_id"] == 4

            compacted_path = Path(summary["new_file"])
            assert compacted_path.exists()
            assert compacted_path.name.startswith("compacted_4_")

            # Latest snapshot sees only the 1 compacted partition
            active_after = catalog.get_active_partitions()
            assert len(active_after) == 1
            assert active_after[0]["file_path"] == compacted_path.as_posix()
            assert active_after[0]["row_count"] == 120_000
            assert active_after[0]["snapshot_id"] == 4

            compacted_table = pq.read_table(compacted_path)
            compacted_pairs = list(
                zip(
                    compacted_table["timestamp"].to_pylist(),
                    compacted_table["region"].to_pylist(),
                )
            )
            assert compacted_pairs == sorted(compacted_pairs)

            # Time travel to snapshot 3 still sees the original 3 partitions and files on disk
            snap3_parts = catalog.get_active_partitions(snapshot_id=3)
            assert len(snap3_parts) == 3
            assert [p["file_path"] for p in snap3_parts] == [
                p["file_path"] for p in active_before
            ]
            for part in snap3_parts:
                assert Path(part["file_path"]).exists()

            # Subsequent compaction call skips since < 3 small files remain active
            skipped = compactor.compact_small_partitions(
                min_row_threshold=100_000,
                min_files_to_merge=3,
            )
            assert skipped["status"] == "skipped"
            assert skipped["files_merged"] == 0

    def test_single_event_ingest_and_explicit_flush(self, tmp_path: Path) -> None:
        db_path = tmp_path / "catalog.db"
        lake_dir = tmp_path / "data_lake"

        with MetadataCatalog(db_path=db_path) as catalog:
            ingestor = MicroBatchIngestor(catalog=catalog, storage_dir=lake_dir, batch_size=5)
            assert (
                ingestor.ingest(
                    {
                        "timestamp": 1700000010,
                        "user_id": 7,
                        "region": "eu-west",
                        "amount": 42.5,
                        "status_code": 200,
                    }
                )
                is None
            )
            assert (
                ingestor.ingest(
                    {
                        "timestamp": 1700000005,
                        "user_id": 9,
                        "region": "us-east",
                        "amount": 19.25,
                        "status_code": 404,
                    }
                )
                is None
            )

            snap_id = ingestor.flush()
            assert snap_id == 1

            parts = catalog.get_active_partitions()
            assert len(parts) == 1
            assert parts[0]["row_count"] == 2
            assert parts[0]["min_timestamp"] == 1700000005
            assert parts[0]["max_timestamp"] == 1700000010
            assert parts[0]["min_amount"] == pytest.approx(19.25)
            assert parts[0]["max_amount"] == pytest.approx(42.5)
            assert BloomFilter.from_bytes(parts[0]["status_bloom"]).might_contain(200) is True
            assert BloomFilter.from_bytes(parts[0]["status_bloom"]).might_contain(404) is True
