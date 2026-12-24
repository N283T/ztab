#!/usr/bin/env python3
"""Speed benchmark: ztab (Metal FP32/BF16/Q8 & CPU AMX) across all 6 tabular foundation models."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

ZTAB_BIN = Path.home() / "ghq/github.com/N283T/ztab/zig-out/bin/ztab"


def bench_ztab(model: str, device: str, prec_flag: str | None, xb: Path, yb: Path, outb: Path, n_tr: int, n_te: int, n_f: int) -> tuple[float, float]:
    cmd = [
        str(ZTAB_BIN),
        "--model", model,
        "--task", "classification",
        "--device", device,
        "--raw-x", str(xb),
        "--raw-y", str(yb),
        "--n-train", str(n_tr),
        "--n-test", str(n_te),
        "--n-features", str(n_f),
        "--raw-out", str(outb),
    ]
    if prec_flag:
        cmd.append(prec_flag)
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    load_ms, fwd_ms = 0.0, 0.0
    for tok in res.stderr.split():
        if tok.startswith("load=") and tok.endswith("ms"):
            load_ms = float(tok[5:-2])
        elif tok.startswith("forward=") and tok.endswith("ms"):
            fwd_ms = float(tok[8:-2])
    return load_ms, fwd_ms


def main() -> None:
    rng = np.random.default_rng(42)
    n_tr, n_te, n_f = 512, 128, 20
    X = rng.normal(size=(n_tr + n_te, n_f)).astype(np.float32)
    y = rng.integers(0, 4, size=(n_tr,)).astype(np.float32)

    print(f"=== Foundation Model Throughput Benchmark (train={n_tr}, test={n_te}, features={n_f}, 4 classes, Apple M5 Ultra) ===")
    models = [
        ("tabicl", "TabICL v2 (105 MB)"),
        ("tabpfn-v2.6", "TabPFN v2.6 (41 MB)"),
        ("tabpfn", "TabPFN v3.5 (835 MB)"),
        ("kumo-small", "Kumo-Small (105 MB)"),
        ("kumo-large", "Kumo-Large (815 MB)"),
        ("causilo", "Causilo 1.5 (1.0 GB)"),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        xb, yb, ob = tp / "x.bin", tp / "y.bin", tp / "out.bin"
        X.tofile(xb)
        y.tofile(yb)

        for model, title in models:
            print(f"\n--- {title} ---")
            for dev, pf, lbl in [
                ("metal", None, "Metal FP32"),
                ("metal", "--f16", "Metal FP16"),
                ("metal", "--bf16", "Metal BF16"),
                ("metal", "--q8", "Metal Q8"),
                ("cpu", None, "CPU FP32"),
            ]:
                lm, fm = bench_ztab(model, dev, pf, xb, yb, ob, n_tr, n_te, n_f)
                print(f"  {lbl:12s}  load={lm:5.0f} ms  forward={fm:7.1f} ms")


if __name__ == "__main__":
    main()
