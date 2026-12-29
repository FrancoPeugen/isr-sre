"""
Smoke tests for ISR-SRE CircuitBreaker.

Run with:
    pytest tests/ -v

All tests are self-contained (no SMD data needed). They validate the
public API contract and edge cases.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

# Add repo root to sys.path so `from isr_sre import ...` works
sys.path.insert(0, str(Path(__file__).parent.parent))

from isr_sre import CircuitBreaker


# ============================================================================
# Fixtures
# ============================================================================
@pytest.fixture
def calibrated_cb():
    """CircuitBreaker calibrated on 200 clean synthetic ticks."""
    cb = CircuitBreaker(
        sensor_names=["cpu", "mem", "latency_p99", "error_rate"],
        sensor_modes=["symmetric", "symmetric", "latency", "error_rate"],
        calibration_ticks=200,
        consensus=2,
    )
    for _ in range(200):
        cb.ingest([0.5, 0.5, 100.0, 5.0])
    return cb


# ============================================================================
# Tests
# ============================================================================
def test_calibration_lifecycle():
    """CircuitBreaker starts uncalibrated and calibrates after N ticks."""
    cb = CircuitBreaker(
        sensor_names=["cpu", "mem"],
        sensor_modes=["symmetric", "symmetric"],
        calibration_ticks=100,
    )
    assert cb.is_calibrated() is False

    for _ in range(100):
        cb.ingest([0.5, 0.5])

    assert cb.is_calibrated() is True


def test_normal_tick_no_alarm(calibrated_cb):
    """A normal tick after calibration produces no alarm."""
    r = calibrated_cb.ingest([0.5, 0.5, 100.0, 5.0])
    assert r["phase"] == "MONITORING"
    assert r["any_open"] is False
    assert r["n_open"] == 0


def test_attack_triggers_circuit_open(calibrated_cb):
    """Sustained attack on 2 sensors (meets consensus=2) opens circuit."""
    # Feed 30 ticks of attack — enough for spike_ticks=4 hysteresis
    for _ in range(30):
        r = calibrated_cb.ingest([10.0, 10.0, 100.0, 5.0])

    assert r["any_open"] is True
    assert r["n_open"] >= 2
    assert "cpu" in r["open_sensors"]
    assert "mem" in r["open_sensors"]


def test_single_sensor_does_not_trigger_consensus(calibrated_cb):
    """1 sensor open < consensus=2 → any_open is False."""
    # Attack only cpu (1 sensor)
    for _ in range(30):
        r = calibrated_cb.ingest([10.0, 0.5, 100.0, 5.0])

    assert r["n_open"] >= 1
    assert r["any_open"] is False  # needs 2+ for consensus
    assert "cpu" in r["open_sensors"]


def test_nan_handling(calibrated_cb):
    """NaN/None values do not break the detector."""
    r = calibrated_cb.ingest([None, 0.5, np.nan, 5.0])
    assert r["phase"] == "MONITORING"


def test_status_without_ingest(calibrated_cb):
    """status() returns the last result without consuming a new tick."""
    s = calibrated_cb.status()
    assert s["tick"] >= 0
    assert s["phase"] == "MONITORING"


def test_state_name_lookup(calibrated_cb):
    """state_name maps codes 0-3 to human-readable names."""
    assert calibrated_cb.state_name(0) == "NOMINAL"
    assert calibrated_cb.state_name(1) == "DEGRADATION_WARNING"
    assert calibrated_cb.state_name(2) == "CIRCUIT_OPEN"
    assert calibrated_cb.state_name(3) == "PERMANENT_TRIP"
    assert calibrated_cb.state_name(99) == "UNKNOWN"


def test_length_mismatch_raises(calibrated_cb):
    """Wrong-length input raises ValueError with a clear message."""
    with pytest.raises(ValueError) as exc_info:
        calibrated_cb.ingest([0.5, 0.5])  # only 2 values, needs 4
    assert "Expected 4 values" in str(exc_info.value)


def test_auto_recovery_after_attack(calibrated_cb):
    """Circuit closes after recovery_ticks=20 consecutive clean ticks."""
    # Trigger attack
    for _ in range(30):
        calibrated_cb.ingest([10.0, 10.0, 100.0, 5.0])
    assert calibrated_cb.status()["any_open"] is True

    # Feed 30 clean ticks (> recovery_ticks=20)
    for _ in range(30):
        r = calibrated_cb.ingest([0.5, 0.5, 100.0, 5.0])

    assert r["n_open"] == 0
    assert r["any_open"] is False
