"""Smoke and end-to-end tests for Step 5: Dashboard helpers and Streamlit UI."""

from __future__ import annotations

import random
import warnings
from pathlib import Path

from streamlit.testing.v1 import AppTest

import dashboard.app as app_module
from engine.catalog import MetadataCatalog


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
        mode="Randomly Skewed",
        base_timestamp=1700000000,
        rng=rng,
    )
    assert len(skewed) == 200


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
            assert len(at.title) == 1
            assert "Distributed OLAP Metadata Pruning Engine" in at.title[0].value

            # Simulate ingestion of 250,000 rows (5 partitions of 50k)
            at.sidebar.slider[0].set_value(250_000)
            at.sidebar.button[0].click().run(timeout=30)
            assert not at.exception
            assert any("Ingested 250,000 rows" in msg.value for msg in at.sidebar.success)

            # Execute Naive vs Pruned benchmark query
            at.button[0].click().run(timeout=20)
            assert not at.exception
            assert len(at.metric) == 4
            assert at.metric[3].value == "250,000"

            # Clear LRU Vector Cache and re-run query (cold read)
            at.sidebar.button[2].click().run(timeout=20)
            assert not at.exception
            at.button[0].click().run(timeout=20)
            assert not at.exception

            # Trigger Background Compaction (merges the 5 50k partitions < 100k into 1)
            at.sidebar.button[1].click().run(timeout=20)
            assert not at.exception
            assert any("Merged 5 partitions" in msg.value for msg in at.sidebar.success)

            streamlit_deprecations = [
                str(w.message)
                for w in caught
                if issubclass(w.category, DeprecationWarning)
                and "use_container_width" in str(w.message)
            ]
            assert streamlit_deprecations == []
    finally:
        st.cache_resource.clear()
