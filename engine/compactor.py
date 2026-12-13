"""Background small-file compaction worker for merging fragmented Parquet partitions."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from engine.catalog import MetadataCatalog
from engine.ingestion import write_sorted_partition


class CompactionWorker:
    """Merges small active Parquet partitions into larger sorted files with time-travel preservation."""

    def __init__(
        self,
        catalog: MetadataCatalog,
        storage_dir: str | Path = "storage/data_lake",
        false_positive_rate: float = 0.01,
    ) -> None:
        self.catalog = catalog
        self.storage_dir = Path(storage_dir)
        self.false_positive_rate = float(false_positive_rate)

    def compact_small_partitions(
        self,
        min_row_threshold: int = 100_000,
        min_files_to_merge: int = 3,
    ) -> dict[str, Any]:
        """Compact active partitions smaller than min_row_threshold into one sorted file."""
        active_partitions = self.catalog.get_active_partitions()
        small_partitions = [
            p
            for p in active_partitions
            if p.get("row_count") is not None and int(p["row_count"]) < min_row_threshold
        ]

        if len(small_partitions) < min_files_to_merge:
            return {
                "status": "skipped",
                "files_merged": 0,
                "new_file": None,
                "rows_compacted": 0,
                "new_snapshot_id": None,
            }

        tables = [pq.read_table(p["file_path"]) for p in small_partitions]
        combined = pa.concat_tables(tables, promote_options="default")
        sorted_table = combined.sort_by([("timestamp", "ascending"), ("region", "ascending")])

        out_path: Path | None = None
        with self.catalog.transaction():
            new_snapshot_id = self.catalog.create_snapshot(
                f"Compacted {len(small_partitions)} small partitions ({sorted_table.num_rows} rows)"
            )
            out_path = self.storage_dir / f"compacted_{new_snapshot_id}_{uuid.uuid4().hex}.parquet"
            try:
                metadata = write_sorted_partition(
                    table=sorted_table,
                    output_path=out_path,
                    snapshot_id=new_snapshot_id,
                    false_positive_rate=self.false_positive_rate,
                )
                self.catalog.register_partition(metadata)
                self.catalog.deactivate_partitions(
                    [int(p["id"]) for p in small_partitions],
                    snapshot_id=new_snapshot_id,
                )
            except BaseException:
                if out_path is not None and out_path.exists():
                    out_path.unlink(missing_ok=True)
                raise

        return {
            "status": "compacted",
            "files_merged": len(small_partitions),
            "new_file": out_path.as_posix(),
            "rows_compacted": int(sorted_table.num_rows),
            "new_snapshot_id": new_snapshot_id,
        }
