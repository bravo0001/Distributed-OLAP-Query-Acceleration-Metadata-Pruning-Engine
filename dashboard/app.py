"""High-contrast systems telemetry console for the OLAP Metadata Pruning Engine."""

from __future__ import annotations

import html
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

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
MONO_FONT = "'JetBrains Mono', 'Fira Code', 'Consolas', monospace"

REGION_OPTIONS = ["ALL", "us-east-1", "eu-west-1", "ap-south-1", "ap-northeast-1"]
STATUS_OPTIONS = ["ALL", "200", "404", "500"]

_CONSOLE_CSS = """
<style>
  #MainMenu, footer, [data-testid="stDecoration"] {
    display: none !important;
  }
  header[data-testid="stHeader"] {
    background: transparent !important;
  }
  .stApp {
    background-color: #09090B;
    color: #FAFAFA;
  }
  section[data-testid="stSidebar"] {
    background-color: #09090B;
    border-right: 1px solid #27272A;
  }
  .st-key-execute_benchmark button {
    background-color: #FACC15 !important;
    color: #09090B !important;
    border: 1px solid #FACC15 !important;
    border-radius: 4px !important;
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
  }
  .st-key-execute_benchmark button:hover {
    background-color: #EAB308 !important;
    border-color: #EAB308 !important;
  }
  .st-key-execute_benchmark button:disabled {
    background-color: #27272A !important;
    border-color: #27272A !important;
    color: #71717A !important;
  }
  .st-key-ingest_batch button,
  .st-key-run_compaction button,
  .st-key-flush_lru_cache button {
    border-radius: 4px !important;
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    border: 1px solid #27272A !important;
    background-color: #111114 !important;
    color: #FAFAFA !important;
  }
  .st-key-ingest_batch button {
    border-color: #F97316 !important;
    color: #F97316 !important;
  }
  .st-key-ingest_batch button:hover {
    background-color: #F97316 !important;
    color: #09090B !important;
  }
  .st-key-run_compaction button:hover,
  .st-key-flush_lru_cache button:hover {
    border-color: #FACC15 !important;
    color: #FACC15 !important;
  }
  .tel-section-label {
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #A1A1AA;
    margin-bottom: 0.45rem;
  }
  .tel-header {
    background-color: #111114;
    border: 1px solid #27272A;
    border-radius: 4px;
    padding: 16px 20px;
    margin-bottom: 14px;
  }
  .tel-title {
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #FAFAFA;
    margin: 0 0 10px 0;
  }
  .tel-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .tel-pill {
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.06em;
    color: #A1A1AA;
    background-color: #09090B;
    border: 1px solid #27272A;
    border-radius: 4px;
    padding: 4px 10px;
  }
  .tel-pill strong {
    color: #FACC15;
    font-weight: 600;
  }
  .tel-sidebar-readout {
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 0.72rem;
    color: #A1A1AA;
    background-color: #111114;
    border: 1px solid #27272A;
    border-radius: 4px;
    padding: 8px 10px;
    margin-top: 6px;
    line-height: 1.45;
  }
  .tel-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 12px 0 16px 0;
  }
  @media (max-width: 960px) {
    .tel-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .tel-kpi-card {
    background-color: #111114;
    border: 1px solid #27272A;
    border-radius: 4px;
    padding: 14px 16px;
  }
  .tel-kpi-label {
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #A1A1AA;
    margin-bottom: 6px;
  }
  .tel-kpi-value {
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 1.65rem;
    font-weight: 700;
    line-height: 1.15;
    color: #FACC15;
    margin-bottom: 4px;
  }
  .tel-kpi-value.emerald { color: #10B981; }
  .tel-kpi-value.orange { color: #F97316; }
  .tel-kpi-value.white { color: #FAFAFA; }
  .tel-kpi-sub {
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 0.74rem;
    color: #A1A1AA;
  }
  .tel-panel {
    background-color: #111114;
    border: 1px solid #27272A;
    border-radius: 4px;
    padding: 16px 18px;
    margin-bottom: 14px;
  }
  .tel-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-bottom: 12px;
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.05em;
    color: #A1A1AA;
  }
  .tel-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .tel-swatch {
    width: 12px;
    height: 12px;
    border-radius: 2px;
    display: inline-block;
  }
  .tel-swatch.scanned { background-color: rgba(16, 185, 129, 0.22); border: 1px solid #10B981; }
  .tel-swatch.zonemap { background-color: #18181B; border: 1px solid #3F3F46; }
  .tel-swatch.bloom { background-color: rgba(245, 158, 11, 0.08); border: 1px solid #F59E0B; }
  .tel-matrix {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(108px, 1fr));
    gap: 8px;
  }
  .tel-block {
    border-radius: 4px;
    padding: 8px 10px;
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
  }
  .tel-block.scanned {
    background-color: rgba(16, 185, 129, 0.14);
    border: 1px solid #10B981;
  }
  .tel-block.zonemap {
    background-color: #18181B;
    border: 1px solid #3F3F46;
  }
  .tel-block.bloom {
    background-color: rgba(245, 158, 11, 0.07);
    border: 1px solid #F59E0B;
  }
  .tel-block-id {
    font-size: 0.80rem;
    font-weight: 700;
    color: #FAFAFA;
  }
  .tel-block-state {
    font-size: 0.65rem;
    letter-spacing: 0.06em;
    margin-top: 2px;
  }
  .tel-block.scanned .tel-block-state { color: #10B981; }
  .tel-block.zonemap .tel-block-state { color: #A1A1AA; }
  .tel-block.bloom .tel-block-state { color: #F59E0B; }
  .tel-block-meta {
    font-size: 0.64rem;
    color: #71717A;
    margin-top: 3px;
  }
  .tel-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 0.78rem;
    margin-bottom: 12px;
  }
  .tel-table th {
    text-align: left;
    font-size: 0.70rem;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #A1A1AA;
    border-bottom: 1px solid #27272A;
    padding: 8px 10px;
  }
  .tel-table td {
    border-bottom: 1px solid #1E1E22;
    padding: 8px 10px;
    color: #FAFAFA;
  }
  .tel-tree {
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 0.75rem;
    line-height: 1.55;
    color: #FAFAFA;
  }
  .tel-tree-node {
    border-left: 2px solid #27272A;
    padding: 6px 0 8px 12px;
    margin-left: 4px;
  }
  .tel-tree-node.active { border-left-color: #FACC15; }
  .tel-tree-node.filter { border-left-color: #F97316; }
  .tel-tree-node.io { border-left-color: #10B981; }
  .tel-tree-title {
    font-weight: 700;
    color: #FAFAFA;
    letter-spacing: 0.04em;
  }
  .tel-tree-detail {
    color: #A1A1AA;
    font-size: 0.72rem;
  }
</style>
"""


@st.cache_resource(on_release=lambda res: res[0].close())
def get_engine_resources() -> tuple[MetadataCatalog, QueryOptimizer]:
    """Initialize shared MetadataCatalog and QueryOptimizer (persisting LRU cache across reruns)."""
    catalog = MetadataCatalog(db_path=DB_PATH)
    optimizer = QueryOptimizer(catalog=catalog, max_cache_entries=32)
    return catalog, optimizer


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes:,} B"


def _build_batch_records(
    part_idx: int,
    num_partitions: int,
    rows_in_batch: int,
    mode: str,
    base_timestamp: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Generate one micro-batch of synthetic events for Clustered or Skewed mode."""
    target_partition = int(num_partitions * 0.75)
    ap_ne_partition = max(0, int(num_partitions * 0.25))
    nearby_partitions = {max(0, target_partition - 1), min(num_partitions - 1, target_partition + 1)}
    is_clustered = mode.startswith("Clustered")

    records: list[dict[str, Any]] = []
    window_start = base_timestamp + part_idx * 3600

    for i in range(rows_in_batch):
        if is_clustered:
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
    offset_windows = len(catalog.list_snapshots())
    effective_base_ts = BASE_TIMESTAMP + offset_windows * 3600

    progress_bar = st.sidebar.progress(0.0, text="INGESTING MICRO-BATCHES...")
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
        flushed_rows = min(total_rows, (part_idx + 1) * BATCH_SIZE)
        progress_bar.progress(
            (part_idx + 1) / num_partitions,
            text=f"FLUSHED {part_idx + 1}/{num_partitions} ({flushed_rows:,} ROWS)",
        )

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    progress_bar.empty()
    return {
        "rows_ingested": total_rows,
        "partitions_created": partitions_created,
        "elapsed_ms": elapsed_ms,
        "mode": distribution_mode,
    }


def _render_header_bar(active_count: int, total_rows: int, snapshot_label: str) -> None:
    st.html(
        f"""
        <div class="tel-header">
          <div class="tel-title">OLAP METADATA PRUNING ENGINE // OBSERVABILITY CONSOLE</div>
          <div class="tel-pills">
            <span class="tel-pill">STORAGE: <strong>APACHE PARQUET (SNAPPY)</strong></span>
            <span class="tel-pill">CATALOG: <strong>SQLITE WAL + MVCC</strong></span>
            <span class="tel-pill">VIEW: <strong>{html.escape(snapshot_label)}</strong></span>
            <span class="tel-pill">ACTIVE PARTITIONS: <strong>{active_count}</strong></span>
            <span class="tel-pill">TOTAL ROWS: <strong>{total_rows:,}</strong></span>
          </div>
        </div>
        """
    )


def _render_kpi_cards(
    naive_plan: dict[str, Any],
    pruned_plan: dict[str, Any],
    naive_rows: int,
    pruned_rows: int,
) -> None:
    total_parts = int(pruned_plan["total_partitions"])
    pruned_parts = int(pruned_plan["eliminated_by_zonemap"]) + int(pruned_plan["eliminated_by_bloom"])
    naive_bytes = int(naive_plan["bytes_read_from_disk"])
    pruned_bytes = int(pruned_plan["bytes_read_from_disk"])
    naive_lat = float(naive_plan["latency_ms"])
    pruned_lat = float(pruned_plan["latency_ms"])
    speedup = naive_lat / pruned_lat if pruned_lat > 0 else 0.0
    parity_label = "Zero False Negatives" if naive_rows == pruned_rows else "Parity Mismatch"

    st.html(
        f"""
        <div class="tel-kpi-grid">
          <div class="tel-kpi-card">
            <div class="tel-kpi-label">DISK I/O REDUCTION</div>
            <div class="tel-kpi-value">{float(pruned_plan['io_reduction_pct']):.1f}%</div>
            <div class="tel-kpi-sub">{_format_bytes(naive_bytes)} &rarr; {_format_bytes(pruned_bytes)}</div>
          </div>
          <div class="tel-kpi-card">
            <div class="tel-kpi-label">LATENCY SPEEDUP</div>
            <div class="tel-kpi-value orange">{speedup:.1f}x</div>
            <div class="tel-kpi-sub">{naive_lat:.2f} ms &rarr; {pruned_lat:.2f} ms</div>
          </div>
          <div class="tel-kpi-card">
            <div class="tel-kpi-label">PARTITIONS PRUNED</div>
            <div class="tel-kpi-value emerald">{pruned_parts} / {total_parts}</div>
            <div class="tel-kpi-sub">{pruned_plan['eliminated_by_zonemap']} Zone-Map | {pruned_plan['eliminated_by_bloom']} Bloom</div>
          </div>
          <div class="tel-kpi-card">
            <div class="tel-kpi-label">ROWS MATCHED</div>
            <div class="tel-kpi-value white">{pruned_rows:,}</div>
            <div class="tel-kpi-sub">{parity_label}</div>
          </div>
        </div>
        """
    )


def _render_partition_matrix(decisions: list[dict[str, Any]]) -> None:
    blocks_html: list[str] = []
    for item in decisions:
        status = item["status"]
        if status == "SCANNED":
            css_cls = "scanned"
            short_state = "SCANNED"
        elif status == "PRUNED: ZONE-MAP":
            css_cls = "zonemap"
            short_state = "PRUNED: ZONE-MAP"
        else:
            css_cls = "bloom"
            short_state = "PRUNED: BLOOM"

        tooltip = html.escape(
            f"{item['label']} | {item['file_name']} | "
            f"rows={item['row_count']:,} | size={_format_bytes(item['file_size_bytes'])} | "
            f"ts=[{item['min_timestamp']}..{item['max_timestamp']}] | {status}"
        )
        blocks_html.append(
            f'<div class="tel-block {css_cls}" title="{tooltip}">'
            f'<div class="tel-block-id">{html.escape(item["label"])}</div>'
            f'<div class="tel-block-state">{short_state}</div>'
            f'<div class="tel-block-meta">{item["row_count"]:,} rows</div>'
            f"</div>"
        )

    st.html(
        f"""
        <div class="tel-panel">
          <div class="tel-section-label">PARTITION PRUNING MATRIX // ACTIVE SNAPSHOT TOPOLOGY</div>
          <div class="tel-legend">
            <span class="tel-legend-item"><span class="tel-swatch scanned"></span>SCANNED (READ FROM DISK)</span>
            <span class="tel-legend-item"><span class="tel-swatch zonemap"></span>PRUNED: ZONE-MAP (MIN/MAX BOUNDS)</span>
            <span class="tel-legend-item"><span class="tel-swatch bloom"></span>PRUNED: BLOOM FILTER (PROBABILISTIC)</span>
          </div>
          <div class="tel-matrix">{"".join(blocks_html)}</div>
        </div>
        """
    )


def _render_comparison_panel(naive_plan: dict[str, Any], pruned_plan: dict[str, Any]) -> None:
    total_parts = max(1, int(pruned_plan["total_partitions"]))
    pruned_skip_pct = (
        (total_parts - int(pruned_plan["partitions_scanned"])) / total_parts * 100.0
    )
    st.html(
        f"""
        <div class="tel-panel">
          <div class="tel-section-label">SCAN BENCHMARK COMPARISON // NAIVE VS. METADATA PRUNED</div>
          <table class="tel-table">
            <thead>
              <tr>
                <th>Execution Mode</th>
                <th>Partitions Scanned</th>
                <th>Files Skipped</th>
                <th>Disk Bytes Read</th>
                <th>Latency (ms)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Naive Full Scan</td>
                <td>{naive_plan['partitions_scanned']} / {naive_plan['total_partitions']}</td>
                <td>0.0%</td>
                <td>{_format_bytes(int(naive_plan['bytes_read_from_disk']))}</td>
                <td>{float(naive_plan['latency_ms']):.2f} ms</td>
              </tr>
              <tr>
                <td style="color:#FACC15;font-weight:700;">Metadata Pruned Scan</td>
                <td style="color:#10B981;font-weight:700;">{pruned_plan['partitions_scanned']} / {pruned_plan['total_partitions']}</td>
                <td style="color:#FACC15;font-weight:700;">{pruned_skip_pct:.1f}%</td>
                <td style="color:#FACC15;font-weight:700;">{_format_bytes(int(pruned_plan['bytes_read_from_disk']))}</td>
                <td style="color:#FACC15;font-weight:700;">{float(pruned_plan['latency_ms']):.2f} ms</td>
              </tr>
            </tbody>
          </table>
        </div>
        """
    )

    lat_df = pd.DataFrame(
        {
            "Mode": ["Metadata Pruned", "Naive Full Scan"],
            "Latency (ms)": [float(pruned_plan["latency_ms"]), float(naive_plan["latency_ms"])],
        }
    )
    io_df = pd.DataFrame(
        {
            "Mode": ["Metadata Pruned", "Naive Full Scan"],
            "Disk Bytes": [
                int(pruned_plan["bytes_read_from_disk"]),
                int(naive_plan["bytes_read_from_disk"]),
            ],
        }
    )

    st.echarts_chart(
        {
            "backgroundColor": "#111114",
            "title": {
                "text": "QUERY LATENCY (MS)",
                "left": 10,
                "top": 8,
                "textStyle": {"color": "#A1A1AA", "fontSize": 11, "fontFamily": MONO_FONT},
            },
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 130, "right": 32, "top": 38, "bottom": 24},
            "dataset": {"source": lat_df},
            "xAxis": {
                "type": "value",
                "axisLabel": {"color": "#A1A1AA", "fontFamily": MONO_FONT, "fontSize": 10},
                "splitLine": {"lineStyle": {"color": "#27272A"}},
            },
            "yAxis": {
                "type": "category",
                "axisLabel": {"color": "#FAFAFA", "fontFamily": MONO_FONT, "fontSize": 11},
                "axisLine": {"lineStyle": {"color": "#27272A"}},
            },
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": "Latency (ms)", "y": "Mode"},
                    "barWidth": 18,
                    "colorBy": "data",
                    "itemStyle": {"borderRadius": 0},
                }
            ],
            "color": ["#FACC15", "#F97316"],
        },
        height=175,
        width="stretch",
        alt=(
            f"Horizontal bar chart comparing query latency: Metadata Pruned took "
            f"{float(pruned_plan['latency_ms']):.2f} ms versus Naive Full Scan at "
            f"{float(naive_plan['latency_ms']):.2f} ms."
        ),
    )

    st.echarts_chart(
        {
            "backgroundColor": "#111114",
            "title": {
                "text": "DISK BYTES READ",
                "left": 10,
                "top": 8,
                "textStyle": {"color": "#A1A1AA", "fontSize": 11, "fontFamily": MONO_FONT},
            },
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 130, "right": 32, "top": 38, "bottom": 24},
            "dataset": {"source": io_df},
            "xAxis": {
                "type": "value",
                "axisLabel": {"color": "#A1A1AA", "fontFamily": MONO_FONT, "fontSize": 10},
                "splitLine": {"lineStyle": {"color": "#27272A"}},
            },
            "yAxis": {
                "type": "category",
                "axisLabel": {"color": "#FAFAFA", "fontFamily": MONO_FONT, "fontSize": 11},
                "axisLine": {"lineStyle": {"color": "#27272A"}},
            },
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": "Disk Bytes", "y": "Mode"},
                    "barWidth": 18,
                    "colorBy": "data",
                    "itemStyle": {"borderRadius": 0},
                }
            ],
            "color": ["#10B981", "#3F3F46"],
        },
        height=175,
        width="stretch",
        alt=(
            f"Horizontal bar chart comparing disk bytes read: Metadata Pruned read "
            f"{_format_bytes(int(pruned_plan['bytes_read_from_disk']))} versus Naive Full Scan at "
            f"{_format_bytes(int(naive_plan['bytes_read_from_disk']))}."
        ),
    )


def _render_explain_tree(pruned_plan: dict[str, Any], filters: dict[str, Any]) -> None:
    total = int(pruned_plan["total_partitions"])
    zmap_elim = int(pruned_plan["eliminated_by_zonemap"])
    after_zmap = max(0, total - zmap_elim)
    bloom_elim = int(pruned_plan["eliminated_by_bloom"])
    scanned = int(pruned_plan["partitions_scanned"])
    filter_summary = ", ".join(f"{k}={v}" for k, v in filters.items()) or "NONE"

    st.html(
        f"""
        <div class="tel-panel">
          <div class="tel-section-label">EXPLAIN ANALYZE // EXECUTION PLAN TREE</div>
          <div class="tel-tree">
            <div class="tel-tree-node active">
              <div class="tel-tree-title">Stage 1: Catalog Lookup (SQLite WAL)</div>
              <div class="tel-tree-detail">
                snapshot_id={pruned_plan['snapshot_id']} &rarr; {total} active partitions
              </div>
              <div class="tel-tree-detail">
                predicates: [{html.escape(filter_summary)}]
              </div>
            </div>
            <div class="tel-tree-node filter">
              <div class="tel-tree-title">Stage 2: Zone-Map Min/Max Filter</div>
              <div class="tel-tree-detail">
                eliminated={zmap_elim} | survivors={after_zmap}
              </div>
            </div>
            <div class="tel-tree-node filter">
              <div class="tel-tree-title">Stage 3: Bloom Filter Probe (SHA-256 / MD5)</div>
              <div class="tel-tree-detail">
                eliminated={bloom_elim} | survivors={scanned}
              </div>
            </div>
            <div class="tel-tree-node io">
              <div class="tel-tree-title">Stage 4: Parquet Projection &amp; Arrow Filter</div>
              <div class="tel-tree-detail">
                cache_hits={pruned_plan['cache_hits']} | disk_syscalls={pruned_plan['disk_reads']}
              </div>
              <div class="tel-tree-detail">
                bytes_read={int(pruned_plan['bytes_read_from_disk']):,} B ({pruned_plan['io_reduction_pct']:.2f}% saved)
              </div>
              <div class="tel-tree-detail">
                total_latency={float(pruned_plan['latency_ms']):.3f} ms
              </div>
            </div>
          </div>
        </div>
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="OLAP Metadata Pruning Engine — Observability Console",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.html(_CONSOLE_CSS)

    catalog, optimizer = get_engine_resources()

    # ------------------------------------------------------------------
    # Left Control Rail
    # ------------------------------------------------------------------
    st.sidebar.html('<div class="tel-section-label">01 // STREAM INGESTION</div>')
    num_rows = st.sidebar.select_slider(
        "Row count",
        options=[250_000, 500_000, 1_000_000],
        value=500_000,
        format_func=lambda val: f"{val:,}",
        key="sim_row_count",
    )
    distribution_mode = st.sidebar.radio(
        "Distribution mode",
        options=["Clustered (Sorted)", "Skewed (Random)"],
        index=0,
        key="sim_distribution",
    )
    if st.sidebar.button("INGEST BATCH", key="ingest_batch", width="stretch"):
        ingest_summary = _ingest_dataset(catalog, int(num_rows), distribution_mode)
        st.session_state["last_ingest"] = ingest_summary
        st.session_state["ingest_readout"] = (
            f"STATUS: OK | +{ingest_summary['rows_ingested']:,} ROWS | "
            f"{ingest_summary['partitions_created']} FILES | {ingest_summary['elapsed_ms']:,.1f} MS"
        )
    if st.session_state.get("ingest_readout"):
        st.sidebar.html(
            f'<div class="tel-sidebar-readout">{html.escape(st.session_state["ingest_readout"])}</div>'
        )

    st.sidebar.divider()
    st.sidebar.html('<div class="tel-section-label">02 // STORAGE MAINTENANCE</div>')
    if st.sidebar.button("RUN COMPACTION", key="run_compaction", width="stretch"):
        compactor = CompactionWorker(catalog=catalog, storage_dir=DATA_LAKE_DIR)
        compaction_summary = compactor.compact_small_partitions()
        st.session_state["last_compaction"] = compaction_summary
        if compaction_summary["status"] == "compacted":
            st.session_state["compaction_readout"] = (
                f"COMPACTED: {compaction_summary['files_merged']} FILES | "
                f"{compaction_summary['rows_compacted']:,} ROWS | "
                f"SNAP #{compaction_summary['new_snapshot_id']}"
            )
        else:
            st.session_state["compaction_readout"] = (
                "SKIPPED: FEWER THAN 3 SMALL PARTITIONS (<100K ROWS)"
            )
    if st.session_state.get("compaction_readout"):
        st.sidebar.html(
            f'<div class="tel-sidebar-readout">{html.escape(st.session_state["compaction_readout"])}</div>'
        )

    st.sidebar.divider()
    st.sidebar.html('<div class="tel-section-label">03 // CACHE CONTROL</div>')
    if st.sidebar.button("FLUSH LRU CACHE", key="flush_lru_cache", width="stretch"):
        optimizer.clear_cache()
        st.session_state["cache_readout"] = "CACHE FLUSHED: COLD DISK READ ARMED"
    cache_status = st.session_state.get("cache_readout", "READY")
    st.sidebar.html(
        f'<div class="tel-sidebar-readout">'
        f"SLOTS: {len(optimizer._cache)} / {optimizer.max_cache_entries}<br/>"
        f"{html.escape(cache_status)}"
        f"</div>"
    )

    # ------------------------------------------------------------------
    # Top Telemetry Header & Snapshot State
    # ------------------------------------------------------------------
    snapshots = catalog.list_snapshots()
    snapshot_id_map: dict[str, int | None] = {"LATEST": None}
    for snap in snapshots:
        sid = int(snap["snapshot_id"])
        label = f"SNAP #{sid} // {snap['description']}"
        snapshot_id_map[label] = sid
    snapshot_choices = list(snapshot_id_map.keys())

    raw_preview_key = st.session_state.get("snapshot_selector", "LATEST")
    active_snapshot_preview = snapshot_id_map.get(raw_preview_key, None)
    active_partitions = catalog.get_active_partitions(snapshot_id=active_snapshot_preview)
    total_rows_visible = sum(int(p.get("row_count") or 0) for p in active_partitions)

    latest_header_label = (
        f"LATEST (SNAP #{snapshots[0]['snapshot_id']})" if snapshots else "LATEST (EMPTY)"
    )
    header_snapshot_label = (
        latest_header_label if active_snapshot_preview is None else str(raw_preview_key)
    )

    _render_header_bar(
        active_count=len(active_partitions),
        total_rows=total_rows_visible,
        snapshot_label=header_snapshot_label,
    )

    # ------------------------------------------------------------------
    # Interactive Query Predicate Bar
    # ------------------------------------------------------------------
    st.html('<div class="tel-section-label">QUERY PREDICATE BAR // ZONE-MAP &amp; BLOOM PUSH</div>')

    if active_partitions:
        min_bounds = [
            int(p["min_timestamp"]) for p in active_partitions if p.get("min_timestamp") is not None
        ]
        max_bounds = [
            int(p["max_timestamp"]) for p in active_partitions if p.get("max_timestamp") is not None
        ]
        global_min_ts = min(min_bounds) if min_bounds else BASE_TIMESTAMP
        global_max_ts = max(max_bounds) if max_bounds else BASE_TIMESTAMP + 3600
        if global_max_ts <= global_min_ts:
            global_max_ts = global_min_ts + 1
    else:
        global_min_ts = BASE_TIMESTAMP
        global_max_ts = BASE_TIMESTAMP + 72000

    f_col1, f_col2, f_col3, f_col4 = st.columns(4, gap="small")
    with f_col1:
        ts_pct = st.slider(
            "Timestamp Window %",
            min_value=0,
            max_value=100,
            value=(0, 100),
            disabled=not bool(active_partitions),
            key="ts_window_pct",
        )
    with f_col2:
        selected_region = st.selectbox(
            "Region",
            options=REGION_OPTIONS,
            index=0,
            key="region_selector",
        )
    with f_col3:
        selected_status = st.selectbox(
            "Status Code",
            options=STATUS_OPTIONS,
            index=0,
            key="status_selector",
        )
    with f_col4:
        min_amount = st.number_input(
            "Min Amount ($)",
            min_value=0.0,
            value=0.0,
            step=25.0,
            key="min_amount_input",
        )

    span = global_max_ts - global_min_ts
    resolved_min_ts = global_min_ts + (span * int(ts_pct[0])) // 100
    resolved_max_ts = global_min_ts + (span * int(ts_pct[1])) // 100

    c_snap, c_exec = st.columns([3, 1], vertical_alignment="bottom", gap="small")
    with c_snap:
        if st.session_state.get("snapshot_selector") not in snapshot_id_map:
            st.session_state["snapshot_selector"] = "LATEST"
        selected_snapshot_label = st.selectbox(
            "Snapshot ID (Time Travel)",
            options=snapshot_choices,
            key="snapshot_selector",
        )
        selected_snapshot = snapshot_id_map.get(selected_snapshot_label, None)
    with c_exec:
        execute_clicked = st.button(
            "EXECUTE & BENCHMARK",
            key="execute_benchmark",
            width="stretch",
            disabled=not bool(active_partitions),
        )

    if active_partitions:
        st.caption(
            f"Resolved epoch window: `{resolved_min_ts}` .. `{resolved_max_ts}` "
            f"({ts_pct[0]}%..{ts_pct[1]}% of active range)"
        )
    else:
        st.warning(
            "Catalog contains zero active partitions. Trigger INGEST BATCH in the left rail to populate Parquet partitions.",
        )

    if execute_clicked and active_partitions:
        filters: dict[str, Any] = {
            "min_timestamp": int(resolved_min_ts),
            "max_timestamp": int(resolved_max_ts),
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
        partition_decisions = optimizer.explain_partition_decisions(
            filters=filters,
            snapshot_id=selected_snapshot,
        )

        st.session_state["benchmark_result"] = {
            "filters": filters,
            "naive": naive_result,
            "pruned": pruned_result,
            "decisions": partition_decisions,
        }

    # ------------------------------------------------------------------
    # Telemetry Output: 4 KPI Cards, Partition Matrix, Split View
    # ------------------------------------------------------------------
    benchmark = st.session_state.get("benchmark_result")
    if benchmark:
        naive_plan = benchmark["naive"]["explain_plan"]
        pruned_plan = benchmark["pruned"]["explain_plan"]

        _render_kpi_cards(
            naive_plan=naive_plan,
            pruned_plan=pruned_plan,
            naive_rows=int(benchmark["naive"]["matching_rows_count"]),
            pruned_rows=int(benchmark["pruned"]["matching_rows_count"]),
        )

        _render_partition_matrix(benchmark["decisions"])

        col_left, col_right = st.columns([6, 4], gap="medium")
        with col_left:
            _render_comparison_panel(naive_plan=naive_plan, pruned_plan=pruned_plan)
        with col_right:
            _render_explain_tree(pruned_plan=pruned_plan, filters=benchmark["filters"])
            with st.expander("RAW EXPLAIN JSON & SAMPLE RECORDS", expanded=False):
                st.json(pruned_plan)
                if benchmark["pruned"]["records"]:
                    st.dataframe(
                        pd.DataFrame(benchmark["pruned"]["records"]),
                        width="stretch",
                        hide_index=True,
                        alt="Sample matching event rows returned by the pruned query execution",
                    )


if __name__ == "__main__":
    main()
