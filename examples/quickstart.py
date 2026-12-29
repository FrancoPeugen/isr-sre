#!/usr/bin/env python3
"""
Quickstart: ISR-SRE in 20 lines.

Feed telemetry, get anomaly alerts. No ML, no GPU, no training pipeline.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from isr_sre import CircuitBreaker


def main():
    # 1. Define your sensors
    sensors = ["cpu_pct", "mem_pct", "latency_p99", "error_rate"]
    modes = ["symmetric", "symmetric", "latency", "error_rate"]

    # 2. Create the circuit breaker (defaults are SMD-tuned)
    cb = CircuitBreaker(sensor_names=sensors, sensor_modes=modes, consensus=2)

    # 3. Calibrate on 10,000 clean ticks (one-time, ~1s)
    print("Calibrating on 10,000 synthetic clean ticks...")
    rng = np.random.default_rng(42)
    for _ in range(10000):
        cb.ingest([
            rng.normal(50, 5),    # cpu:    ~50%
            rng.normal(60, 5),    # mem:    ~60%
            rng.normal(100, 10),  # latency p99: ~100ms
            rng.normal(5, 0.5),   # error rate:  ~5/s
        ])
    print(f"  calibrated: {cb.is_calibrated()}\n")

    # 4. Stream telemetry (normal ticks, then a 2-sensor attack)
    print("Streaming ticks (10 normal, then 2-sensor attack on cpu+mem):")
    for t in range(40):
        if t < 10:
            tick = [rng.normal(50, 5), rng.normal(60, 5),
                    rng.normal(100, 10), rng.normal(5, 0.5)]
            label = "normal"
        else:
            tick = [500.0, 500.0, 100.0, 5.0]  # cpu+mem 10x
            label = "attack"
        r = cb.ingest(tick)
        flag = "! OPEN" if r["any_open"] else "ok"
        print(f"  tick={t:3d}  {label:6s}  "
              f"n_open={r['n_open']}  n_warn={r['n_warning']}  {flag}")

    # 5. Take action
    final = cb.status()
    if final["any_open"]:
        print(f"\n  -> page on-call: open sensors = {final['open_sensors']}")
    else:
        print(f"\n  -> no action needed")


if __name__ == "__main__":
    main()
