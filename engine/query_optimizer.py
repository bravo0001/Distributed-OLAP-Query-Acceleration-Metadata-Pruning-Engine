"""Query optimizer with zone-map pruning, Bloom filter pruning, projection pushdown, and LRU cache."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from engine.bloom_filter import BloomFilter
from engine.catalog import MetadataCatalog

_SAMPLE_ROW_LIMIT = 100

_RANGE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("timestamp", "min_timestamp", "max_timestamp"),
    ("amount", "min_amount", "max_amount"),
    ("user_id", "min_user_id", "max_user_id"),
)

_BLOOM_SPECS: tuple[tuple[str, str], ...] = (
    ("region", "region_bloom"),
    ("status_code", "status_bloom"),
)


def _partition_file_size(partition: dict[str, Any]) -> int:
    """Return file_size_bytes from metadata or fallback to stat()."""
    size = partition.get("file_size_bytes")
    if size is not None:
        return int(size)
    path = Path(partition["file_path"])
    return int(path.stat().st_size) if path.exists() else 0


def _eliminated_by_zonemap(partition: dict[str, Any], filters: dict[str, Any]) -> bool:
    """Return True if partition min/max bounds cannot satisfy numeric range predicates."""
    for _, min_key, max_key in _RANGE_SPECS:
        f_min = filters.get(min_key)
        f_max = filters.get(max_key)
        p_min = partition.get(min_key)
        p_max = partition.get(max_key)
        if f_min is not None and f_max is not None and f_min > f_max:
            return True
        if f_min is not None and p_max is not None and p_max < f_min:
            return True
        if f_max is not None and p_min is not None and p_min > f_max:
            return True
    return False


def _eliminated_by_bloom(partition: dict[str, Any], filters: dict[str, Any]) -> bool:
    """Return True if any Bloom filter proves an equality predicate value is absent."""
    for col_name, bloom_key in _BLOOM_SPECS:
        target = filters.get(col_name)
        blob = partition.get(bloom_key)
        if target is None or blob is None:
            continue
        bf = BloomFilter.from_bytes(blob)
        if not bf.might_contain(target):
            return True
    return False


def _required_filter_columns(filters: dict[str, Any]) -> list[str]:
    """Identify columns referenced by active filters."""
    cols: list[str] = []
    for col_name, min_key, max_key in _RANGE_SPECS:
        if filters.get(min_key) is not None or filters.get(max_key) is not None:
            cols.append(col_name)
    for col_name, _ in _BLOOM_SPECS:
        if filters.get(col_name) is not None:
            cols.append(col_name)
    return cols


def _coerce_scalar_for_column(value: Any, arrow_type: pa.DataType) -> tuple[bool, Any]:
    """Coerce filter literal to match Arrow column type; returns (valid, coerced_value)."""
    if pa.types.is_integer(arrow_type):
        if isinstance(value, str):
            try:
                return True, int(value)
            except ValueError:
                return False, None
    elif pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        if not isinstance(value, str):
            return True, str(value)
    return True, value


def _apply_filters(table: pa.Table, filters: dict[str, Any]) -> pa.Table:
    """Apply exact row-level pyarrow.compute predicates to a partition table."""
    if table.num_rows == 0 or not filters:
        return table

    mask: pa.Array | None = None

    def _combine(condition: pa.Array) -> None:
        nonlocal mask
        mask = condition if mask is None else pc.and_kleene(mask, condition)

    for col_name, min_key, max_key in _RANGE_SPECS:
        f_min = filters.get(min_key)
        f_max = filters.get(max_key)
        if f_min is not None:
            _combine(pc.greater_equal(table[col_name], f_min))
        if f_max is not None:
            _combine(pc.less_equal(table[col_name], f_max))

    for col_name, _ in _BLOOM_SPECS:
        target = filters.get(col_name)
        if target is None:
            continue
        valid, coerced = _coerce_scalar_for_column(target, table[col_name].type)
        if not valid:
            return table.slice(0, 0)
        _combine(pc.equal(table[col_name], coerced))

    return table.filter(mask) if mask is not None else table


class QueryOptimizer:
    """Executes pruned, projection-pushed analytical queries with an Arrow LRU cache."""

    def __init__(self, catalog: MetadataCatalog, max_cache_entries: int = 32) -> None:
        if max_cache_entries < 0:
            raise ValueError(f"max_cache_entries must be non-negative, got {max_cache_entries}")
        self.catalog = catalog
        self.max_cache_entries = int(max_cache_entries)
        self._cache: OrderedDict[tuple[str, tuple[str, ...] | None], pa.Table] = OrderedDict()
        self._cache_lock = threading.RLock()

    def clear_cache(self) -> None:
        """Evict all cached Arrow tables."""
        with self._cache_lock:
            self._cache.clear()

    def explain_partition_decisions(
        self,
        filters: dict[str, Any] | None = None,
        snapshot_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return per-partition pruning decisions (SCANNED, PRUNED: ZONE-MAP, or PRUNED: BLOOM FILTER)."""
        active_filters = filters or {}
        resolved_snapshot_id = (
            snapshot_id if snapshot_id is not None else self.catalog.get_latest_snapshot_id()
        )
        partitions = self.catalog.get_active_partitions(snapshot_id=resolved_snapshot_id)
        decisions: list[dict[str, Any]] = []

        for idx, part in enumerate(partitions, start=1):
            if _eliminated_by_zonemap(part, active_filters):
                status = "PRUNED: ZONE-MAP"
            elif _eliminated_by_bloom(part, active_filters):
                status = "PRUNED: BLOOM FILTER"
            else:
                status = "SCANNED"

            decisions.append(
                {
                    "index": idx,
                    "label": f"P-{idx:02d}",
                    "file_name": Path(part["file_path"]).name,
                    "row_count": int(part.get("row_count") or 0),
                    "file_size_bytes": _partition_file_size(part),
                    "min_timestamp": part.get("min_timestamp"),
                    "max_timestamp": part.get("max_timestamp"),
                    "status": status,
                }
            )
        return decisions

    def _read_with_cache(
        self,
        partition: dict[str, Any],
        read_columns: list[str] | None,
        use_cache: bool,
    ) -> tuple[pa.Table, bool, int]:
        """Load a partition table via LRU cache or disk, returning (table, cache_hit, bytes_read)."""
        file_path = partition["file_path"]
        cols_key = tuple(read_columns) if read_columns is not None else None
        cache_key = (file_path, cols_key)

        if use_cache and self.max_cache_entries > 0:
            with self._cache_lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    self._cache.move_to_end(cache_key)
                    return cached, True, 0

        table = pq.read_table(file_path, columns=read_columns)
        bytes_read = _partition_file_size(partition)

        if use_cache and self.max_cache_entries > 0:
            with self._cache_lock:
                self._cache[cache_key] = table
                self._cache.move_to_end(cache_key)
                while len(self._cache) > self.max_cache_entries:
                    self._cache.popitem(last=False)

        return table, False, bytes_read

    def execute_query(
        self,
        filters: dict[str, Any] | None = None,
        columns: list[str] | None = None,
        snapshot_id: int | None = None,
        use_pruning: bool = True,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Execute an analytical query with optional metadata pruning and Arrow LRU caching."""
        start = time.perf_counter()
        active_filters = filters or {}
        resolved_snapshot_id = (
            snapshot_id if snapshot_id is not None else self.catalog.get_latest_snapshot_id()
        )
        active_partitions = self.catalog.get_active_partitions(snapshot_id=resolved_snapshot_id)
        total_partitions = len(active_partitions)
        total_bytes = sum(_partition_file_size(p) for p in active_partitions)

        requested_columns = list(columns) if columns is not None else None
        if requested_columns is not None:
            filter_cols = _required_filter_columns(active_filters)
            read_columns: list[str] | None = list(dict.fromkeys([*requested_columns, *filter_cols]))
        else:
            read_columns = None

        eliminated_by_zonemap = 0
        eliminated_by_bloom = 0

        if use_pruning:
            surviving_partitions: list[dict[str, Any]] = []
            for part in active_partitions:
                if _eliminated_by_zonemap(part, active_filters):
                    eliminated_by_zonemap += 1
                    continue
                if _eliminated_by_bloom(part, active_filters):
                    eliminated_by_bloom += 1
                    continue
                surviving_partitions.append(part)
        else:
            surviving_partitions = active_partitions

        cache_hits = 0
        disk_reads = 0
        bytes_read_from_disk = 0
        matching_rows_count = 0
        sample_records: list[dict[str, Any]] = []

        effective_use_cache = bool(use_pruning and use_cache)
        effective_read_columns = read_columns if use_pruning else None

        for part in surviving_partitions:
            table, hit, bytes_read = self._read_with_cache(
                partition=part,
                read_columns=effective_read_columns,
                use_cache=effective_use_cache,
            )
            if hit:
                cache_hits += 1
            else:
                disk_reads += 1
                bytes_read_from_disk += bytes_read

            filtered = _apply_filters(table, active_filters)
            if requested_columns is not None:
                filtered = filtered.select(requested_columns)

            matching_rows_count += int(filtered.num_rows)
            if filtered.num_rows > 0 and len(sample_records) < _SAMPLE_ROW_LIMIT:
                remaining = _SAMPLE_ROW_LIMIT - len(sample_records)
                sample_records.extend(filtered.slice(0, remaining).to_pylist())

        if total_bytes > 0:
            raw_reduction = (1.0 - (bytes_read_from_disk / total_bytes)) * 100.0
            io_reduction_pct = round(max(0.0, min(100.0, raw_reduction)), 2)
        else:
            io_reduction_pct = 0.0

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        return {
            "matching_rows_count": matching_rows_count,
            "records": sample_records,
            "explain_plan": {
                "mode": "pruned_scan" if use_pruning else "naive_full_scan",
                "snapshot_id": resolved_snapshot_id,
                "total_partitions": total_partitions,
                "eliminated_by_zonemap": eliminated_by_zonemap,
                "eliminated_by_bloom": eliminated_by_bloom,
                "partitions_scanned": len(surviving_partitions),
                "cache_hits": cache_hits,
                "disk_reads": disk_reads,
                "bytes_read_from_disk": bytes_read_from_disk,
                "io_reduction_pct": io_reduction_pct,
                "latency_ms": latency_ms,
            },
        }
