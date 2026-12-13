"""Smoke and unit tests for Step 5: Dashboard helpers and catalog snapshot listing."""

from __future__ import annotations

import random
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


def test_streamlit_app_renders_cleanly(tmp_path: Path, monkeypatch: object) -> None:
    import streamlit as st

    db_path = tmp_path / "catalog.db"
    lake_dir = tmp_path / "data_lake"
    monkeypatch.setenv("OLAP_CATALOG_DB", str(db_path))
    monkeypatch.setenv("OLAP_DATA_LAKE_DIR", str(lake_dir))
    st.cache_resource.clear()

    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    try:
        at = AppTest.from_file(str(app_path))
        at.run(timeout=15)
        assert not at.exception
        assert len(at.title) == 1
        assert "Distributed OLAP Metadata Pruning Engine" in at.title[0].value
    finally:
        st.cache_resource.clear()
