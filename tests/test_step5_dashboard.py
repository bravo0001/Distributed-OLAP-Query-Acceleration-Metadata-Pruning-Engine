"""Smoke and end-to-end tests for Step 5: Systems Telemetry Console."""

from __future__ import annotations

import random
import warnings
from pathlib import Path

from streamlit.testing.v1 import AppTest

import dashboard.app as app_module
from engine.catalog import MetadataCatalog
from engine.ingestion import MicroBatchIngestor
from engine.query_optimizer import QueryOptimizer


def test_catalog_list_snapshots_descending(tmp_path: Path) -> None:
    with MetadataCatalog(db_path=tmp_path / "catalog.db") as catalog:
        s1 = catalog.create_snapshot("First")
        s2 = catalog.create_snapshot("Second")
        snaps = catalog.list_snapshots()
        assert [s["snapshot_id"] for s in snaps] == [s2, s1]
        assert snaps[0]["description"] == "Second"


def test_dashboard_batch_builder_modes() -> None:
    rng = random.Random(7)
    clustered = app_module._build_batch_records(
        part_idx=15,
        num_partitions=20,
        rows_in_batch=200,
        mode="Clustered (Sorted)",
        base_timestamp=1700000000,
        rng=rng,
    )
    assert len(clustered) == 200
    assert any(r["region"] == "ap-south-1" and r["status_code"] == 500 for r in clustered)

    skewed = app_module._build_batch_records(
        part_idx=0,
        num_partitions=4,
        rows_in_batch=200,
        mode="Skewed (Random)",
        base_timestamp=1700000000,
        rng=rng,
    )
    assert len(skewed) == 200


def test_explain_partition_decisions(tmp_path: Path) -> None:
    with MetadataCatalog(db_path=tmp_path / "catalog.db") as catalog:
        ingestor = MicroBatchIngestor(catalog=catalog, storage_dir=tmp_path / "lake", batch_size=50)
        rng = random.Random(1)
        for p in range(4):
            batch = app_module._build_batch_records(
                part_idx=p,
                num_partitions=4,
                rows_in_batch=50,
                mode="Clustered (Sorted)",
                base_timestamp=1700000000,
                rng=rng,
            )
            ingestor.ingest_batch(batch)

        optimizer = QueryOptimizer(catalog=catalog)
        decisions = optimizer.explain_partition_decisions(
            filters={
                "min_timestamp": 1700000000 + 2 * 3600,
                "max_timestamp": 1700000000 + 4 * 3600,
                "region": "ap-south-1",
                "status_code": 500,
            }
        )
        assert len(decisions) == 4
        assert decisions[0]["status"] == "PRUNED: ZONE-MAP"
        assert decisions[1]["status"] == "PRUNED: ZONE-MAP"
        assert decisions[2]["status"] == "PRUNED: BLOOM FILTER"
        assert decisions[3]["status"] == "SCANNED"


def test_streamlit_app_end_to_end_no_deprecation_warnings(
    tmp_path: Path, monkeypatch: object
) -> None:
    import streamlit as st

    db_path = tmp_path / "catalog.db"
    lake_dir = tmp_path / "data_lake"
    monkeypatch.setenv("OLAP_CATALOG_DB", str(db_path))
    monkeypatch.setenv("OLAP_DATA_LAKE_DIR", str(lake_dir))
    st.cache_resource.clear()

    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)

            at = AppTest.from_file(str(app_path))
            at.run(timeout=20)
            assert not at.exception
            assert any(
                "OLAP METADATA PRUNING ENGINE // OBSERVABILITY CONSOLE" in el.value
                for el in at.html
            )

            # Simulate ingestion of 250,000 rows (5 partitions of 50k)
            at.sidebar.select_slider(key="sim_row_count").set_value(250_000)
            at.sidebar.button(key="ingest_batch").click().run(timeout=30)
            assert not at.exception
            assert at.selectbox(key="snapshot_selector").value == "LATEST"

            # Time-travel to Snapshot #1 and execute query
            snap1_option = next(
                opt for opt in at.selectbox(key="snapshot_selector").options if opt.startswith("SNAP #1 //")
            )
            at.selectbox(key="snapshot_selector").set_value(snap1_option).run(timeout=20)
            assert not at.exception
            at.button(key="execute_benchmark").click().run(timeout=20)
            assert not at.exception

            # Switch back to LATEST and run selective predicates
            at.selectbox(key="snapshot_selector").set_value("LATEST").run(timeout=20)
            assert not at.exception

            # Select selective predicates and run Execute & Benchmark
            at.slider(key="ts_window_pct").set_value((40, 100))
            at.selectbox(key="region_selector").set_value("ap-south-1")
            at.selectbox(key="status_selector").set_value("500")
            at.button(key="execute_benchmark").click().run(timeout=20)
            assert not at.exception

            rendered_html = "\n".join(el.value for el in at.html)
            assert "PARTITION PRUNING MATRIX" in rendered_html
            assert "EXPLAIN ANALYZE // EXECUTION PLAN TREE" in rendered_html
            assert "SCANNED" in rendered_html

            # Flush LRU Cache and re-run query
            at.sidebar.button(key="flush_lru_cache").click().run(timeout=20)
            assert not at.exception
            at.button(key="execute_benchmark").click().run(timeout=20)
            assert not at.exception

            # Trigger Background Compaction (merges the 5 50k partitions < 100k into 1)
            at.sidebar.button(key="run_compaction").click().run(timeout=20)
            assert not at.exception
            sidebar_html = "\n".join(el.value for el in at.sidebar.html)
            assert "COMPACTED: 5 FILES" in sidebar_html

            streamlit_deprecations = [
                str(w.message)
                for w in caught
                if issubclass(w.category, DeprecationWarning)
                and "use_container_width" in str(w.message)
            ]
            assert streamlit_deprecations == []
    finally:
        st.cache_resource.clear()
