"""Real assertions over the M1 ingress layer."""
from __future__ import annotations

from pathlib import Path

import pytest
from core.pipeline_packet import SourceType
from m1_data_acquisition.modes import create_from_source, import_dataset


@pytest.mark.m1
def test_create_simulated_delegates_to_m2_and_stamps_provenance(tmp_path: Path):
    run_id, folder, packets = create_from_source.run(
        source="simulated",
        annotated=True,
        n_users=2,
        duration_s=60,
        seed=42,
        output_dir=tmp_path,
    )
    assert len(packets) == 2
    assert folder == tmp_path / run_id
    for packet in packets:
        assert packet.source_type is SourceType.SIMULATED
        assert packet.metadata["run_id"] == run_id
        assert packet.metadata["acquisition_source"] == "simulated"
        assert "acquired_at" in packet.metadata


@pytest.mark.m1
def test_import_run_round_trips_packets_from_disk(tmp_path: Path):
    run_id, _, created = create_from_source.run(
        source="simulated",
        annotated=True,
        n_users=2,
        duration_s=60,
        seed=42,
        output_dir=tmp_path,
    )

    imported = import_dataset.from_run(run_id, root=tmp_path)

    assert [p.user_id for p in imported] == [p.user_id for p in created]
    for packet in imported:
        assert packet.source_type is SourceType.IMPORT
        assert packet.is_annotated is True
        assert "target_label" in packet.combined.columns
        assert set(packet.signals).issuperset({"EDA", "BVP", "IBI", "ST", "ACC"})


@pytest.mark.m1
def test_list_runs_returns_only_run_prefixed_folders(tmp_path: Path):
    (tmp_path / "not-a-run").mkdir()
    run_id, _, _ = create_from_source.run(
        source="simulated",
        annotated=False,
        n_users=1,
        duration_s=30,
        seed=1,
        output_dir=tmp_path,
    )
    runs = import_dataset.list_runs(root=tmp_path)
    assert runs == [run_id]


@pytest.mark.m1
def test_health_endpoint_returns_ok():
    from api.app import create_app
    from fastapi.testclient import TestClient

    client = TestClient(create_app())
    response = client.get("/api/v1/m1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "module": "m1"}
