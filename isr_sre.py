"""
isr_sre.py — SRE wrapper for ISR v4.6.

Deterministic circuit breaker for microservices.
Wraps ISRGraphGuard with SRE-friendly vocabulary and SMD-tuned defaults.
"""
import numpy as np
from scipy.sparse import csr_matrix

from isr_microservice import ISRGraphGuard


class CircuitBreaker:
    """Deterministic circuit breaker for SRE telemetry."""

    NOMINAL = 0
    DEGRADATION_WARNING = 1
    CIRCUIT_OPEN = 2
    PERMANENT_TRIP = 3

    STATE_NAMES = {
        0: "NOMINAL",
        1: "DEGRADATION_WARNING",
        2: "CIRCUIT_OPEN",
        3: "PERMANENT_TRIP",
    }

    MODE_SYMMETRIC = "entropia"
    MODE_ERROR_RATE = "disipativo"
    MODE_LATENCY = "desviacion"

    def __init__(
        self,
        sensor_names,
        sensor_modes=None,
        topology=None,
        calibration_ticks=10000,
        window_size=15,
        hysteresis_ticks=10,
        spike_ticks=4,
        recovery_ticks=20,
        drift_alpha=0.005,
        min_scale=0.025,
        consensus=3,
    ):
        self.sensor_names = list(sensor_names)
        self.n_sensors = len(self.sensor_names)
        self.sensor_index = {name: i for i, name in enumerate(self.sensor_names)}

        if sensor_modes is None:
            sensor_modes = [self.MODE_SYMMETRIC] * self.n_sensors
        mode_map = {
            "symmetric": "entropia",
            "error_rate": "disipativo",
            "latency": "desviacion",
        }
        internal_modes = [mode_map.get(m, m) for m in sensor_modes]

        if topology is None:
            topology = csr_matrix((self.n_sensors, self.n_sensors), dtype=np.int32)

        self.consensus = consensus
        self._guard = ISRGraphGuard(
            modos_nodos=internal_modes,
            adj_matrix=topology,
            t_ancla=calibration_ticks,
            W_L=window_size,
            q_L=0.995,
            q_R=0.995,
            margen_L=1.35,
            margen_R_base=1.60,
            racha_histeresis=hysteresis_ticks,
            racha_choque=spike_ticks,
            K_sanacion=recovery_ticks,
            max_reincidencias=999,
            alpha_deriva=drift_alpha,
            eps_piso=min_scale,
        )
        self._last_result = {
            "tick": -1,
            "phase": "CALIBRATING",
            "states": np.zeros(self.n_sensors, dtype=np.int8),
            "codes": np.zeros(self.n_sensors, dtype=np.int8),
        }

    def ingest(self, values):
        vec = np.array(
            [np.nan if v is None else float(v) for v in values],
            dtype=np.float64
        )
        if vec.shape[0] != self.n_sensors:
            raise ValueError(f"Expected {self.n_sensors} values, got {vec.shape[0]}")

        res = self._guard.step(vec)
        states = res["estados"]
        codes = res["codigos"]

        n_open = int(np.sum(states == self.CIRCUIT_OPEN))
        n_warning = int(np.sum(states == self.DEGRADATION_WARNING))
        n_trip = int(np.sum(states == self.PERMANENT_TRIP))

        open_idx = np.where(states == self.CIRCUIT_OPEN)[0]
        warn_idx = np.where(states == self.DEGRADATION_WARNING)[0]

        self._last_result = {
            "tick": self._guard.tick - 1,
            "phase": "MONITORING" if self._guard.calibrado else "CALIBRATING",
            "any_open": n_open >= self.consensus,
            "n_open": n_open,
            "n_warning": n_warning,
            "n_trip": n_trip,
            "open_sensors": [self.sensor_names[i] for i in open_idx],
            "warning_sensors": [self.sensor_names[i] for i in warn_idx],
            "states": states,
        }
        return self._last_result

    def status(self):
        return self._last_result

    def is_calibrated(self):
        return self._guard.calibrado

    def state_name(self, state_id):
        return self.STATE_NAMES.get(int(state_id), "UNKNOWN")
