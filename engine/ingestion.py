"""Streaming micro-batch ingestion writer with micro-clustering and metadata stats."""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from engine.bloom_filter import BloomFilter
from engine.catalog import MetadataCatalog


def _build_bloom_filter(column: pa.Array | pa.ChunkedArray, false_positive_rate: float) -> bytes:
    """Populate a BloomFilter from unique non-null values of an Arrow column."""
    unique_values = [val for val in pc.unique(column).to_pylist() if val is not None]
    bf = BloomFilter(
        expected_items=max(1000, len(unique_values)),
        false_positive_rate=false_positive_rate,
    )
    for val in unique_values:
        bf.add(val)
    return bf.to_bytes()


def write_sorted_partition(
    table: pa.Table,
    output_path: Path,
    snapshot_id: int,
    false_positive_rate: float = 0.01,
) -> dict[str, Any]:
    """Write a sorted Arrow table to Snappy Parquet and compute catalog metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path, compression="snappy")

    ts_minmax = pc.min_max(table["timestamp"]).as_py()
    uid_minmax = pc.min_max(table["user_id"]).as_py()
    amt_minmax = pc.min_max(table["amount"]).as_py()

    return {
        "file_path": output_path.as_posix(),
        "snapshot_id": int(snapshot_id),
        "is_active": 1,
        "row_count": int(table.num_rows),
        "file_size_bytes": int(output_path.stat().st_size),
        "min_timestamp": int(ts_minmax["min"]) if ts_minmax["min"] is not None else None,
        "max_timestamp": int(ts_minmax["max"]) if ts_minmax["max"] is not None else None,
        "min_user_id": int(uid_minmax["min"]) if uid_minmax["min"] is not None else None,
        "max_user_id": int(uid_minmax["max"]) if uid_minmax["max"] is not None else None,
        "min_amount": float(amt_minmax["min"]) if amt_minmax["min"] is not None else None,
        "max_amount": float(amt_minmax["max"]) if amt_minmax["max"] is not None else None,
        "region_bloom": _build_bloom_filter(table["region"], false_positive_rate),
        "status_bloom": _build_bloom_filter(table["status_code"], false_positive_rate),
    }


def _records_to_sorted_table(records: list[dict[str, Any]]) -> pa.Table:
    """Sort event records by (timestamp, region) and convert to a typed PyArrow Table."""
    sorted_records = sorted(records, key=lambda r: (int(r["timestamp"]), str(r["region"])))

    timestamps = pa.array([int(r["timestamp"]) for r in sorted_records], type=pa.int64())
    user_ids = pa.array([int(r["user_id"]) for r in sorted_records], type=pa.int64())
    regions = pa.array([str(r["region"]) for r in sorted_records], type=pa.string())
    amounts = pa.array([float(r["amount"]) for r in sorted_records], type=pa.float64())

    raw_statuses = [r["status_code"] for r in sorted_records]
    try:
        statuses = pa.array(raw_statuses)
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError):
        statuses = pa.array(
            [None if val is None else str(val) for val in raw_statuses],
            type=pa.string(),
        )

    return pa.table(
        {
            "timestamp": timestamps,
            "user_id": user_ids,
            "region": regions,
            "amount": amounts,
            "status_code": statuses,
        }
    )


class MicroBatchIngestor:
    """Buffers streaming events and flushes micro-clustered Snappy Parquet partitions."""

    def __init__(
        self,
        catalog: MetadataCatalog,
        storage_dir: str | Path = "storage/data_lake",
        batch_size: int = 50_000,
        false_positive_rate: float = 0.01,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.catalog = catalog
        self.storage_dir = Path(storage_dir)
        self.batch_size = int(batch_size)
        self.false_positive_rate = float(false_positive_rate)
        self._buffer: list[dict[str, Any]] = []

    def ingest(
        self, event_or_events: dict[str, Any] | Iterable[dict[str, Any]]
    ) -> int | list[int] | None:
        """Ingest one event dict or an iterable of event dicts, flushing full batches."""
        if isinstance(event_or_events, dict):
            self._buffer.append(event_or_events)
            if len(self._buffer) >= self.batch_size:
                batch = self._buffer[: self.batch_size]
                del self._buffer[: self.batch_size]
                return self._flush_records(batch)
            return None

        return self.ingest_batch(event_or_events)

    def ingest_batch(self, events: Iterable[dict[str, Any]]) -> list[int]:
        """Accumulate a stream of event dicts and flush each time batch_size is reached."""
        snapshots: list[int] = []
        for event in events:
            self._buffer.append(event)
            if len(self._buffer) >= self.batch_size:
                batch = self._buffer[: self.batch_size]
                del self._buffer[: self.batch_size]
                snapshots.append(self._flush_records(batch))
        return snapshots

    def flush(self) -> int | None:
        """Flush all currently buffered events as a partition, returning snapshot_id."""
        if not self._buffer:
            return None
        batch = self._buffer
        self._buffer = []
        return self._flush_records(batch)

    def _flush_records(self, records: list[dict[str, Any]]) -> int:
        """Micro-cluster, write Snappy Parquet, and atomically register in catalog."""
        table = _records_to_sorted_table(records)
        out_path: Path | None = None

        with self.catalog.transaction():
            snapshot_id = self.catalog.create_snapshot(
                f"Micro-batch ingest ({len(records)} rows)"
            )
            out_path = self.storage_dir / f"partition_{snapshot_id}_{uuid.uuid4().hex}.parquet"
            try:
                metadata = write_sorted_partition(
                    table=table,
                    output_path=out_path,
                    snapshot_id=snapshot_id,
                    false_positive_rate=self.false_positive_rate,
                )
                self.catalog.register_partition(metadata)
            except BaseException:
                if out_path is not None and out_path.exists():
                    out_path.unlink(missing_ok=True)
                raise

        return snapshot_id
