#!/usr/bin/env python3
"""
Reproducible SMD benchmark for ISR-SRE.

Usage:
    python benchmarks/smd.py --data-dir /path/to/ServerMachineDataset
    python benchmarks/smd.py --data-dir . --machine machine-1-1

Expected: ISR-SRE Raw F1 = 0.602, Event-F1 = 0.612, FPR = 7.44%
          Z-Score Raw F1 = 0.557, Event-F1 = 0.295, FPR = 10.23%
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score, precision_score, recall_score, average_precision_score,
)

# Add repo root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))
from isr_sre import CircuitBreaker


def load_smd(data_dir, machine="machine-1-1"):
    X_train = np.loadtxt(f"{data_dir}/train/{machine}.txt", delimiter=",")
    X_test  = np.loadtxt(f"{data_dir}/test/{machine}.txt", delimiter=",")
    y       = np.loadtxt(f"{data_dir}/test_label/{machine}.txt", delimiter=",")
    return X_train, X_test, (y > 0).astype(bool)


def point_adjust(y_true, y_pred):
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool).copy()
    if not y_true.any() or not y_pred.any():
        return y_pred
    diff = np.diff(np.concatenate(([0], y_true.astype(int), [0])))
    starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
    for s, e in zip(starts, ends):
        if y_pred[s:e].any():
            y_pred[s:e] = True
    return y_pred


def event_f1(y_true, y_pred, gap=5):
    def events(mask):
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return []
        evs, start, prev = [], idx[0], idx[0]
        for i in idx[1:]:
            if i - prev > gap:
                evs.append((int(start), int(prev)))
                start = i
            prev = i
        evs.append((int(start), int(prev)))
        return evs
    te, pe = events(y_true), events(y_pred)
    if not te or not pe:
        return 0.0
    tp, matched = 0, set()
    for ps, pe_ in pe:
        for ti, (ts, te_) in enumerate(te):
            if ps <= te_ and pe_ >= ts:
                tp += 1
                matched.add(ti)
                break
    p = tp / len(pe)
    r = len(matched) / len(te)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True,
                    help="Path to ServerMachineDataset directory")
    ap.add_argument("--machine", default="machine-1-1",
                    help="Machine ID (default: machine-1-1)")
    args = ap.parse_args()

    X_train, X_test, y_true = load_smd(args.data_dir, args.machine)
    N = X_train.shape[1]
    print(f"[DATA] X_train={X_train.shape}, X_test={X_test.shape}, N={N}")
    print(f"[DATA] y_true positive rate: {y_true.mean() * 100:.2f}%\n")

    # --- ISR-SRE
    print("[RUN] ISR-SRE (CircuitBreaker)...")
    cb = CircuitBreaker(
        sensor_names=[f"sensor_{i}" for i in range(N)],
        sensor_modes=["symmetric"] * N,
        calibration_ticks=10000,
        consensus=3,
    )
    for t in range(len(X_train) - 10000, len(X_train)):
        cb.ingest(X_train[t])

    y_pred = np.array([cb.ingest(X_test[t])["any_open"]
                       for t in range(len(X_test))])

    # --- Z-Score baseline (same percentile, same consensus)
    print("[RUN] Z-Score robust (p99.5, K=3)...")
    med = np.median(X_train[-10000:], axis=0)
    mad = np.maximum(1.4826 * np.median(np.abs(X_train[-10000:] - med),
                                         axis=0), 1e-6)
    z_thr = np.quantile(np.abs(X_train[-10000:] - med) / mad, 0.995, axis=0)
    z_flags = (np.abs(X_test - med) / mad) > z_thr[None, :]
    y_pred_z = (z_flags.sum(axis=1) >= 3)

    # --- Report
    rows = []
    for name, pred in [("ISR-SRE", y_pred), ("Z-Score", y_pred_z)]:
        neg = int((~y_true).sum())
        fp = int((pred & ~y_true).sum())
        rows.append({
            "Method": name,
            "Raw F1": round(f1_score(y_true, pred, zero_division=0), 3),
            "Raw Prec": round(precision_score(y_true, pred, zero_division=0), 3),
            "Raw Rec": round(recall_score(y_true, pred, zero_division=0), 3),
            "PA-F1": round(f1_score(y_true, point_adjust(y_true, pred),
                                     zero_division=0), 3),
            "Event-F1": round(event_f1(y_true, pred), 3),
            "FPR %": f"{(fp / max(neg, 1)) * 100:.2f}%",
        })

    print("\n" + "=" * 78)
    print("SMD BENCHMARK — ISR-SRE vs Z-Score baseline")
    print("=" * 78 + "\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print()


if __name__ == "__main__":
    main()
