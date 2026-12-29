# ISR-SRE

**Deterministic circuit breaker for microservices.** No ML, no GPU, no training pipeline.

One `CircuitBreaker` class that calibrates on your telemetry and detects
sustained anomalies in sub-millisecond time.

## Results on SMD (Server Machine Dataset)

28,479 ticks × 38 sensors, 9.46% anomaly rate. Both methods use the same
10,000-tick calibration window and the same consensus rule (3+ sensors).

| Metric   | ISR-SRE   | Z-Score  |
|----------|-----------|----------|
| Raw F1   | **0.602** | 0.557    |
| Event-F1 | **0.612** | 0.295    |
| PA-F1    | **0.737** | 0.671    |
| FPR      | **7.44%** | 10.23%   |

**+107% Event-F1** (fewer alarms, more relevant) and **−27% FPR** (less on-call
fatigue) vs a properly-tuned Z-Score baseline.

*Reproduce: `python benchmarks/smd.py --data-dir /path/to/ServerMachineDataset`*

## Where this does NOT compete

ISR-SRE is a deterministic, no-training alternative for environments where:

- ML pipelines are unavailable or undesired
- Explainability per sensor is required
- Latency budget is sub-millisecond

**It is NOT state-of-the-art on SMD.** Published deep-learning methods on
the same benchmark report substantially higher F1:

| Method       | F1 (reported) | Requires training |
|--------------|---------------|-------------------|
| OmniAnomaly  | ~0.88         | yes (offline)     |
| USAD         | ~0.87         | yes (offline)     |
| MAD-GAN      | ~0.85         | yes (offline)     |
| **ISR-SRE**  | **0.602**     | no (online calib) |
| Z-Score      | 0.557         | no (stats only)   |

If you have labeled anomalies and can train a model, use those methods.
ISR-SRE's contribution is engineering: reproducible benchmark, 9 tests,
5-layer explainable architecture, sub-ms latency, ~15 KB memory. The
algorithm combines well-known techniques (EWMA, MAD, hysteresis,
consensus) in a specific order. It is not novel research.

## What about v5.4?

ISR v5.4 exists internally and was designed for extreme Byzantine
scenarios (45% malicious sensors, 30% packet loss, 25% drift). It
scored 0% false positives on a synthetic stress test but was worse
than v4.6 on SMD (F1 ~0.53 vs 0.602). v5.4 is NOT included in this
release. v4.6 was chosen for stability and SMD performance.

If you need Byzantine resistance, v5.4's approach is documented
separately but not yet released.

## Single-machine benchmark

The SMD results above are on `machine-1-1` only (38 sensors, 28,479
ticks). SMD has 28 machines total. We have not yet evaluated across
all 28. Results may vary by machine. Issues/PRs welcome for
multi-machine results.

## Quick start

~~~python
from isr_sre import CircuitBreaker

cb = CircuitBreaker(
    sensor_names=["cpu", "mem", "latency_p99", "error_rate"],
    sensor_modes=["symmetric", "symmetric", "latency", "error_rate"],
)

# Calibrate on 10,000 clean ticks (one-time)
for tick in clean_telemetry:
    cb.ingest(tick)

# Stream telemetry
for tick in telemetry:
    result = cb.ingest(tick)
    if result["any_open"]:
        page_on_call(result["open_sensors"])
~~~

See `examples/quickstart.py` for a runnable 40-tick demo.

## How it works (5 layers, 5 minutes to understand)

1. **Dual threshold** — `U_L` (sustained drift) + `U_R` (spike). Two failure
   modes, two thresholds. Drift catches memory leaks and slow degradation;
   spikes catch GC pauses and transient network blips.

2. **Hysteresis** — 10 consecutive ticks for drift, 4 for spikes. Filters
   glitches and transient noise. A 3-tick CPU spike does not open the circuit.

3. **Auto-recovery** — 20 clean ticks closes the circuit. No manual
   intervention needed. Recovery is gated on lower thresholds (0.85 · U_L) to
   avoid flapping.

4. **Winsorizing** — extreme outliers are capped at 2.2 · U_L before updating
   the rolling average. One cosmic-ray tick cannot corrupt the moving window.

5. **Dual estimator** — median+MAD for symmetric signals (CPU%, mem%),
   quantile-0.98 for heavy-tail signals (latency, error rate). Handles
   heterogeneous sensor distributions without per-sensor tuning.

## API Reference

### CircuitBreaker constructor

| Param | Default | Description |
|-------|---------|-------------|
| sensor_names | required | list[str] — sensor identifiers |
| sensor_modes | all symmetric | symmetric / error_rate / latency |
| topology | empty graph | scipy.sparse.csr_matrix (N, N) — optional |
| calibration_ticks | 10000 | ticks needed to calibrate |
| window_size | 15 | moving average window for L_t |
| hysteresis_ticks | 10 | consecutive drift ticks to open circuit |
| spike_ticks | 4 | consecutive spike ticks to open circuit |
| recovery_ticks | 20 | consecutive clean ticks to close circuit |
| drift_alpha | 0.005 | baseline adaptation rate (0 = no adaptation) |
| min_scale | 0.025 | floor for sensor scale (division safety) |
| consensus | 3 | sensors needed for any_open=True |

### cb.ingest(values) -> dict

Feed one tick of telemetry. Returns:

| Key | Type | Description |
|-----|------|-------------|
| tick | int | current tick index |
| phase | str | CALIBRATING or MONITORING |
| any_open | bool | n_open >= consensus — global incident flag |
| n_open | int | sensors in CIRCUIT_OPEN state |
| n_warning | int | sensors in DEGRADATION_WARNING state |
| n_trip | int | sensors in PERMANENT_TRIP state |
| open_sensors | list[str] | names of CIRCUIT_OPEN sensors |
| warning_sensors | list[str] | names of DEGRADATION_WARNING sensors |
| states | ndarray | raw state codes 0..3 |

### cb.status() -> dict

Returns the last result without ingesting a new tick.

### cb.is_calibrated() -> bool

True after calibration_ticks calls to ingest.

### cb.state_name(state_id) -> str

Maps state codes: 0 -> NOMINAL, 1 -> DEGRADATION_WARNING,
2 -> CIRCUIT_OPEN, 3 -> PERMANENT_TRIP, anything else -> UNKNOWN.

## Limitations (be honest)

- **Requires clean calibration.** 10,000 ticks of baseline. If the calibration
  window contains anomalies, ref_base absorbs them and the detector goes
  blind. Mitigation: restart the process when you suspect baseline corruption,
  or recalibrate by creating a new CircuitBreaker instance.

- **Not a replacement for metrics dashboards.** ISR-SRE flags statistical
  anomalies. It won't detect business-logic bugs (e.g. "orders should be
  >100/min") or threshold violations you already know about.

- **Consensus parameter requires tuning.** Default consensus=3 assumes
  3+ sensors monitor the same service. With fewer sensors, set consensus=1.
  With highly correlated sensors (single host with 15 CPU metrics), consider
  consensus=5 or group by logical service first.

- **No permanent trip by default.** max_reincidencias=999 means PERMANENT_TRIP
  is effectively disabled. Long-running systems that want to permanently
  blacklist flapping sensors should set max_reincidencias to 3-5 in
  ISRGraphGuard directly (not exposed on CircuitBreaker).

- **Topology is optional but underexplored.** With a topology matrix, sensors
  with 2+ quarantined neighbors enter DEGRADATION_WARNING (blast radius
  quarantine). In SMD the topology is empty (SMD does not expose sensor
  adjacency) so this feature is not exercised in the benchmark.

## Comparison with alternatives

| Aspect | ISR-SRE | Isolation Forest | Z-Score |
|--------|---------|------------------|---------|
| Training required | 10k tick calibration | offline fit | 10k tick stats |
| Model size | ~15 KB RAM | ~500 KB+ | ~1 KB |
| Deterministic | yes | no (random init) | yes |
| Explainable | yes (state + reason) | no | yes |
| Handles drift | yes (0.005 alpha) | no | no |
| Handles NaN | yes (neutral fill) | no | needs imputation |

**Pick ISR-SRE if**: you want explainable per-sensor states, no ML training
pipeline, sub-ms latency, and your metrics have heterogeneous distributions.

**Pick Isolation Forest if**: you have labeled anomalies to train on and can
afford the training pipeline.

**Pick Z-Score if**: your signals are stationary, Gaussian, and you want the
simplest possible thing.

## Reproduce the benchmark

~~~bash
mkdir -p data/train data/test data/test_label
BASE=https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4/ServerMachineDataset
curl -sL -o data/train/machine-1-1.txt      "$BASE/train/machine-1-1.txt"
curl -sL -o data/test/machine-1-1.txt       "$BASE/test/machine-1-1.txt"
curl -sL -o data/test_label/machine-1-1.txt "$BASE/test_label/machine-1-1.txt"
pip install -r requirements.txt
python benchmarks/smd.py --data-dir data --machine machine-1-1
~~~

Expected output:

~~~text
   Method  Raw F1  Raw Prec  Raw Rec  PA-F1  Event-F1  FPR %
  ISR-SRE   0.602     0.509    0.737  0.737     0.612   7.44%
  Z-Score   0.557     0.438    0.765  0.671     0.295  10.23%
~~~

## Run the tests

~~~bash
pytest tests/ -v
~~~

9 tests, ~0.4s. Covers calibration lifecycle, attack detection, consensus
semantics, NaN handling, auto-recovery, and API contract.

## License

MIT — see LICENSE.
