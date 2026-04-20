"""Real assertions over the M2 signal generation pipeline."""
from __future__ import annotations

import numpy as np
import pytest
from core.pipeline_packet import SourceType
from m2_signal_generation.config import SimulationConfig
from m2_signal_generation.simulator import SignalSimulator


def _small_config(**overrides) -> SimulationConfig:
    defaults = dict(n_users=2, duration_s=60, seed=42, annotated=True, events_per_user=2)
    defaults.update(overrides)
    return SimulationConfig(**defaults)


@pytest.mark.m2
def test_simulator_returns_packets_with_simulated_source_type():
    packets = SignalSimulator(_small_config()).run()
    assert len(packets) == 2
    for packet in packets:
        assert packet.source_type is SourceType.SIMULATED
        assert packet.is_annotated is True
        assert set(packet.signals).issuperset({"EDA", "BVP", "IBI", "ST", "ACC"})
        assert "target_label" in packet.combined.columns
        assert (packet.combined["target_label"].value_counts() > 0).all()


@pytest.mark.m2
def test_unannotated_packets_have_no_target_label_column():
    packets = SignalSimulator(_small_config(annotated=False)).run()
    for packet in packets:
        assert packet.is_annotated is False
        assert "target_label" not in packet.combined.columns


@pytest.mark.m2
def test_same_seed_produces_identical_combined_frames():
    a = SignalSimulator(_small_config()).run()
    b = SignalSimulator(_small_config()).run()
    assert len(a) == len(b)
    for pa, pb in zip(a, b, strict=True):
        np.testing.assert_array_equal(pa.combined.to_numpy(), pb.combined.to_numpy())


@pytest.mark.m2
def test_demographics_mix_assigns_exact_category_counts():
    from core.demographics import DemographicsConfig

    cfg = _small_config(
        n_users=10,
        duration_s=30,
        events_per_user=1,
        demographics=DemographicsConfig(
            autism_severity={"Severe": 2, "Medium": 2, "Low": 6},
        ),
    )
    packets = SignalSimulator(cfg).run()
    severities = [p.metadata["demographics"]["autism_severity"] for p in packets]
    assert severities.count("Severe") == 2
    assert severities.count("Medium") == 2
    assert severities.count("Low") == 6
