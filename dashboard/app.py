"""Streamlit Observability Console for the OLAP Metadata Pruning Engine."""

from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from engine.catalog import MetadataCatalog
from engine.compactor import CompactionWorker
from engine.ingestion import MicroBatchIngestor
from engine.query_optimizer import QueryOptimizer

DB_PATH = Path(os.environ.get("OLAP_CATALOG_DB", str(_PROJECT_ROOT / "storage" / "catalog.db")))
DATA_LAKE_DIR = Path(
    os.environ.get("OLAP_DATA_LAKE_DIR", str(_PROJECT_ROOT / "storage" / "data_lake"))
)
BATCH_SIZE = 50_000
BASE_TIMESTAMP = 1700000000

REGION_OPTIONS = ["ALL", "us-east-1", "eu-west-1", "ap-south-1", "ap-northeast-1"]
STATUS_OPTIONS = ["ALL", "200", "404", "500"]


@st.cache_resource
def get_engine_resources() -> tuple[MetadataCatalog, QueryOptimizer]:
    """Initialize shared MetadataCatalog and QueryOptimizer (persisting LRU cache across reruns)."""
    catalog = MetadataCatalog(db_path=DB_PATH)
    optimizer = QueryOptimizer(catalog=catalog, max_cache_entries=32)
    return catalog, optimizer


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.2f} KB"
    return f"{num_bytes:,} B"


def _build_batch_records(
    part_idx: int,
    num_partitions: int,
    rows_in_batch: int,
    mode: str,
    base_timestamp: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Generate one micro-batch of synthetic events for Clustered or Randomly Skewed mode."""
    target_partition = int(num_partitions * 0.75)
    ap_ne_partition = max(0, int(num_partitions * 0.25))
    nearby_partitions = {max(0, target_partition - 1), min(num_partitions - 1, target_partition + 1)}

    records: list[dict[str, Any]] = []
    window_start = base_timestamp + part_idx * 3600

    for i in range(rows_in_batch):
        if mode == "Clustered (Sorted)":
            ts = window_start + (i % 3599)
            if part_idx == target_partition:
                if i % 100 == 0:
                    region, status_code = "ap-south-1", 500
                elif i % 5 == 0:
                    region, status_code = "ap-south-1", 200 if i % 10 else 404
                else:
                    region = "us-east-1" if i % 2 == 0 else "eu-west-1"
                    status_code = 200 if i % 7 else 404
            elif part_idx in nearby_partitions:
                region = "ap-south-1" if i % 10 == 0 else ("us-east-1" if i % 2 == 0 else "eu-west-1")
                status_code = 200 if i % 6 else 404
            elif part_idx == ap_ne_partition:
                region = "ap-northeast-1" if i % 4 == 0 else "eu-west-1"
                status_code = 500 if i % 150 == 0 else 200
            else:
                region = "us-east-1" if i % 2 == 0 else "eu-west-1"
                status_code = 200 if i % 8 else 404
        else:
            # Randomly Skewed: 80% concentrated in us-east-1 / 200 across the full time span
            ts = base_timestamp + rng.randint(0, max(3599, num_partitions * 3600 - 1))
            if rng.random() < 0.80:
                region = "us-east-1"
                status_code = 200
            else:
                region = rng.choice(("eu-west-1", "ap-south-1", "ap-northeast-1"))
                status_code = rng.choice((200, 404, 500))

        records.append(
            {
                "timestamp": ts,
                "user_id": 1000 + ((part_idx * rows_in_batch + i) % 100_000),
                "region": region,
                "amount": round(10.0 + ((i * 7) % 500) + rng.random(), 2),
                "status_code": status_code,
            }
        )

    return records


def _ingest_dataset(
    catalog: MetadataCatalog,
    total_rows: int,
    distribution_mode: str,
) -> dict[str, Any]:
    """Ingest synthetic batches in 50k chunks with a live progress bar."""
    ingestor = MicroBatchIngestor(
        catalog=catalog,
        storage_dir=DATA_LAKE_DIR,
        batch_size=BATCH_SIZE,
    )
    rng = random.Random(int(time.time()))
    num_partitions = max(1, (total_rows + BATCH_SIZE - 1) // BATCH_SIZE)
    existing_snapshots = catalog.list_snapshots()
    offset_windows = len(existing_snapshots)
    effective_base_ts = BASE_TIMESTAMP + offset_windows * 3600

    progress_bar = st.sidebar.progress(0.0, text="Ingesting micro-batches...")
    start = time.perf_counter()
    partitions_created = 0

    for part_idx in range(num_partitions):
        remaining = total_rows - part_idx * BATCH_SIZE
        batch_rows = min(BATCH_SIZE, remaining)
        records = _build_batch_records(
            part_idx=part_idx,
            num_partitions=num_partitions,
            rows_in_batch=batch_rows,
            mode=distribution_mode,
            base_timestamp=effective_base_ts,
            rng=rng,
        )
        snaps = ingestor.ingest_batch(records)
        partitions_created += len(snaps)
        tail = ingestor.flush()
        if tail is not None:
            partitions_created += 1
        progress_bar.progress(
            (part_idx + 1) / num_partitions,
            text=f"Flushed partition {part_idx + 1}/{num_partitions} ({(part_idx + 1) * BATCH_SIZE if part_idx + 1 < num_partitions else total_rows:,} rows)",
        )

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    progress_bar.empty()
    return {
        "rows_ingested": total_rows,
        "partitions_created": partitions_created,
        "elapsed_ms": elapsed_ms,
        "mode": distribution_mode,
    }


def _render_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0B1120;
            color: #F1F5F9;
        }
        div[data-testid="stMetric"] {
            background-color: #111827;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 14px 18px;
        }
        div[data-testid="stExpander"] {
            background-color: #111827;
            border: 1px solid #1E293B;
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="OLAP Metadata Pruner — Observability Console",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _render_styles()

    catalog, optimizer = get_engine_resources()

    st.title("Distributed OLAP Metadata Pruning Engine")
    st.caption(
        "Capacitor-inspired columnar storage with Zone-Map min/max pruning, "
        "Bloom filters, projection pushdown, MVCC snapshots, and Arrow LRU caching."
    )

    # ------------------------------------------------------------------
    # Sidebar Controls
    # ------------------------------------------------------------------
    st.sidebar.header("Storage & Simulation Controls")

    st.sidebar.subheader("Dataset Ingestion Simulator")
    num_rows = st.sidebar.slider(
        "Rows to ingest",
        min_value=250_000,
        max_value=2_000_000,
        value=500_000,
        step=250_000,
    )
    distribution_mode = st.sidebar.radio(
        "Data distribution",
        options=["Clustered (Sorted)", "Randomly Skewed"],
        index=0,
    )
    if st.sidebar.button("Ingest Stream Batch", use_container_width=True, type="primary"):
        ingest_summary = _ingest_dataset(catalog, num_rows, distribution_mode)
        st.session_state["last_ingest"] = ingest_summary
        st.sidebar.success(
            f"Ingested {ingest_summary['rows_ingested']:,} rows into "
            f"{ingest_summary['partitions_created']} partitions in "
            f"{ingest_summary['elapsed_ms']:,.1f} ms."
        )

    st.sidebar.divider()
    st.sidebar.subheader("Storage Maintenance")
    if st.sidebar.button("Run Background Compaction", use_container_width=True):
        compactor = CompactionWorker(catalog=catalog, storage_dir=DATA_LAKE_DIR)
        compaction_summary = compactor.compact_small_partitions()
        st.session_state["last_compaction"] = compaction_summary
        if compaction_summary["status"] == "compacted":
            st.sidebar.success(
                f"Merged {compaction_summary['files_merged']} partitions "
                f"({compaction_summary['rows_compacted']:,} rows) -> "
                f"Snapshot #{compaction_summary['new_snapshot_id']}"
            )
        else:
            st.sidebar.info("Compaction skipped (fewer than 3 small partitions < 100k rows).")

    st.sidebar.divider()
    st.sidebar.subheader("Cache Control")
    if st.sidebar.button("Clear LRU Vector Cache", use_container_width=True):
        optimizer.clear_cache()
        st.sidebar.info("Cleared Arrow LRU vector cache (next query will read cold from disk).")
    st.sidebar.caption(
        f"LRU Cache Entries: `{len(optimizer._cache)} / {optimizer.max_cache_entries}`"
    )

    # ------------------------------------------------------------------
    # Catalog Overview & Snapshot Selector
    # ------------------------------------------------------------------
    snapshots = catalog.list_snapshots()
    snapshot_choices: list[int | None] = [None] + [int(s["snapshot_id"]) for s in snapshots]
    snapshot_labels: dict[int | None, str] = {None: "Latest Snapshot"}
    for snap in snapshots:
        sid = int(snap["snapshot_id"])
        snapshot_labels[sid] = f"Snapshot #{sid} — {snap['description']}"

    st.subheader("Query & Time-Travel Console")

    col_snap, col_region, col_status, col_amt = st.columns([2, 1, 1, 1])
    with col_snap:
        selected_snapshot = st.selectbox(
            "Snapshot ID (Time Travel)",
            options=snapshot_choices,
            format_func=lambda sid: snapshot_labels.get(sid, str(sid)),
        )
    with col_region:
        selected_region = st.selectbox("Region", options=REGION_OPTIONS, index=0)
    with col_status:
        selected_status = st.selectbox("Status Code", options=STATUS_OPTIONS, index=0)
    with col_amt:
        min_amount = st.number_input("Minimum Amount ($)", min_value=0.0, value=0.0, step=25.0)

    active_partitions = catalog.get_active_partitions(snapshot_id=selected_snapshot)
    if active_partitions:
        min_ts_bounds = [
            int(p["min_timestamp"]) for p in active_partitions if p.get("min_timestamp") is not None
        ]
        max_ts_bounds = [
            int(p["max_timestamp"]) for p in active_partitions if p.get("max_timestamp") is not None
        ]
        global_min_ts = min(min_ts_bounds) if min_ts_bounds else BASE_TIMESTAMP
        global_max_ts = max(max_ts_bounds) if max_ts_bounds else BASE_TIMESTAMP + 3600
        if global_max_ts <= global_min_ts:
            global_max_ts = global_min_ts + 1
    else:
        global_min_ts = BASE_TIMESTAMP
        global_max_ts = BASE_TIMESTAMP + 72000

    ts_range = st.slider(
        "Timestamp Window (UNIX Epoch)",
        min_value=global_min_ts,
        max_value=global_max_ts,
        value=(global_min_ts, global_max_ts),
        disabled=not bool(active_partitions),
    )

    total_rows_visible = sum(int(p.get("row_count") or 0) for p in active_partitions)
    total_size_visible = sum(int(p.get("file_size_bytes") or 0) for p in active_partitions)
    st.caption(
        f"Active Snapshot Partitions: **{len(active_partitions)}** | "
        f"Total Rows: **{total_rows_visible:,}** | "
        f"Total Parquet Footprint: **{_format_bytes(total_size_visible)}**"
    )

    execute_clicked = st.button(
        "Execute & Benchmark Query",
        type="primary",
        use_container_width=True,
        disabled=not bool(active_partitions),
    )

    if not active_partitions:
        st.warning(
            "No active partitions found in the catalog yet. "
            "Use **Ingest Stream Batch** in the sidebar to populate the data lake."
        )

    if execute_clicked and active_partitions:
        filters: dict[str, Any] = {
            "min_timestamp": int(ts_range[0]),
            "max_timestamp": int(ts_range[1]),
        }
        if selected_region != "ALL":
            filters["region"] = selected_region
        if selected_status != "ALL":
            filters["status_code"] = int(selected_status)
        if min_amount > 0.0:
            filters["min_amount"] = float(min_amount)

        naive_result = optimizer.execute_query(
            filters=filters,
            snapshot_id=selected_snapshot,
            use_pruning=False,
            use_cache=False,
        )
        pruned_result = optimizer.execute_query(
            filters=filters,
            snapshot_id=selected_snapshot,
            use_pruning=True,
            use_cache=True,
        )

        st.session_state["benchmark_result"] = {
            "filters": filters,
            "naive": naive_result,
            "pruned": pruned_result,
        }

    # ------------------------------------------------------------------
    # Visualizations & EXPLAIN ANALYZE Diagnostics
    # ------------------------------------------------------------------
    benchmark = st.session_state.get("benchmark_result")
    if benchmark:
        naive_plan = benchmark["naive"]["explain_plan"]
        pruned_plan = benchmark["pruned"]["explain_plan"]

        total_parts = max(1, int(pruned_plan["total_partitions"]))
        files_skipped_pct = (
            (total_parts - int(pruned_plan["partitions_scanned"])) / total_parts * 100.0
        )
        bytes_saved = max(
            0,
            int(naive_plan["bytes_read_from_disk"]) - int(pruned_plan["bytes_read_from_disk"]),
        )
        naive_lat = float(naive_plan["latency_ms"])
        pruned_lat = float(pruned_plan["latency_ms"])
        speedup_x = naive_lat / pruned_lat if pruned_lat > 0 else 0.0
        matching_rows = int(benchmark["pruned"]["matching_rows_count"])

        st.divider()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Files Skipped (%)", f"{files_skipped_pct:.1f}%")
        k2.metric(
            "Disk Bytes Saved",
            _format_bytes(bytes_saved),
            delta=f"{pruned_plan['io_reduction_pct']:.1f}% I/O reduction",
        )
        k3.metric("Latency Speedup (x)", f"{speedup_x:.2f}x")
        k4.metric(
            "Matching Rows",
            f"{matching_rows:,}",
            delta=(
                "100% Exact Parity"
                if matching_rows == benchmark["naive"]["matching_rows_count"]
                else "Mismatch"
            ),
        )

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown("#### Query Latency (ms)")
            lat_df = pd.DataFrame(
                {
                    "Scan Mode": ["Naive Full Scan", "Metadata Pruned Scan"],
                    "Latency (ms)": [naive_lat, pruned_lat],
                }
            )
            lat_chart = (
                alt.Chart(lat_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("Scan Mode:N", sort=None, title=""),
                    y=alt.Y("Latency (ms):Q", title="Latency (ms)"),
                    color=alt.Color(
                        "Scan Mode:N",
                        scale=alt.Scale(
                            domain=["Naive Full Scan", "Metadata Pruned Scan"],
                            range=["#F87171", "#38BDF8"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Scan Mode", "Latency (ms)"],
                )
                .properties(height=280)
            )
            st.altair_chart(lat_chart, use_container_width=True)

        with chart_col2:
            st.markdown("#### Bytes Read from Disk")
            io_df = pd.DataFrame(
                {
                    "Scan Mode": ["Naive Full Scan", "Metadata Pruned Scan"],
                    "Bytes Read": [
                        int(naive_plan["bytes_read_from_disk"]),
                        int(pruned_plan["bytes_read_from_disk"]),
                    ],
                }
            )
            io_chart = (
                alt.Chart(io_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("Scan Mode:N", sort=None, title=""),
                    y=alt.Y("Bytes Read:Q", title="Bytes Read from Disk"),
                    color=alt.Color(
                        "Scan Mode:N",
                        scale=alt.Scale(
                            domain=["Naive Full Scan", "Metadata Pruned Scan"],
                            range=["#FB923C", "#34D399"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Scan Mode", "Bytes Read"],
                )
                .properties(height=280)
            )
            st.altair_chart(io_chart, use_container_width=True)

        with st.expander("EXPLAIN ANALYZE Execution Plan", expanded=True):
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Metadata Pruned Scan Plan**")
                st.json(pruned_plan)
            with c_right:
                st.markdown("**Naive Full Scan Baseline Plan**")
                st.json(naive_plan)

            st.markdown("**Pruning & I/O Breakdown**")
            st.write(
                {
                    "total_partitions": pruned_plan["total_partitions"],
                    "eliminated_by_zonemap": pruned_plan["eliminated_by_zonemap"],
                    "eliminated_by_bloom": pruned_plan["eliminated_by_bloom"],
                    "partitions_scanned": pruned_plan["partitions_scanned"],
                    "lru_cache_hits": pruned_plan["cache_hits"],
                    "disk_syscalls_reads": pruned_plan["disk_reads"],
                }
            )

        if benchmark["pruned"]["records"]:
            with st.expander("Sample Matching Records (up to 100 rows)", expanded=False):
                st.dataframe(
                    pd.DataFrame(benchmark["pruned"]["records"]),
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
