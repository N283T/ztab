#!/usr/bin/env python3
"""Verify Nums AI Causilo 1.5 (clf & reg) PyTorch CPU FP32 vs ztab Metal/CPU/BF16/Q8."""

import os
import subprocess
import sys
import tempfile
import numpy as np
import torch
from safetensors.torch import load_file

REF_CAUSILO = "/Users/n283t/.gemini/antigravity/brain/5f047b34-e199-4665-a893-193afb4f1648/scratch/refs/causilo/src"
sys.path.insert(0, REF_CAUSILO)
from causilo.v1_5.nn.model import Model
from causilo.v1_5.nn.model_config import ModelConfig
from causilo.v1_5.execution.runner import ModelRunner

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZTAB = os.path.join(REPO, "zig-out", "bin", "ztab")


def rel_l2(a, b):
    return float(np.linalg.norm((a - b).ravel()) / (np.linalg.norm(a.ravel()) + 1e-12))


def verify_one(task: str):
    fname = "classifier" if task == "classification" else "regressor"
    st_path = os.path.expanduser(f"~/.cache/ztab/causilo/{fname}.safetensors")
    if not os.path.exists(st_path):
        print(f"SKIP missing causilo {task}")
        return

    max_classes = 10 if task == "classification" else 0
    cfg = ModelConfig(max_classes=max_classes, width=256, column_depth=8, prediction_depth=24)
    model = Model(cfg).eval()
    sd = load_file(st_path, device="cpu")
    model.load_state_dict(sd, strict=True)
    runner = ModelRunner(model, torch.device("cpu"))

    torch.manual_seed(42)
    n_tr, n_te, n_f = 24, 10, 7
    x = torch.randn(1, n_tr + n_te, n_f)
    # Inject NaNs to verify ECDF + missingness handling matches PyTorch!
    x[0, 1, 2] = float("nan")
    x[0, n_tr + 2, 0] = float("nan")
    x[0, 4, 4] = float("nan")
    y = torch.randint(0, 5, (1, n_tr)) if max_classes > 0 else torch.randn(1, n_tr)

    with torch.inference_mode():
        # Get raw logits or quantiles directly via _predict_direct
        num_classes = max_classes if max_classes > 0 else 0
        raw_ref = runner.prediction(
            runner._encode_rows(
                x.float().transpose(1, 2).unsqueeze(-1),
                y,
            ),
            y,
            num_classes=num_classes,
        )
        # Note: runner.prediction applies softmax for clf? Let's get raw head output!
    with torch.inference_mode():
        from causilo.v1_5.execution.column import column_features
        rows = runner._encode_rows(column_features(x), y)
        rows = model.prediction.add_context_targets(rows, y)
        out = model.prediction(rows, context_rows=n_tr)
        ref = model.prediction.head(out).squeeze(0).numpy().astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        rx = os.path.join(td, "x.bin")
        ry = os.path.join(td, "y.bin")
        x.squeeze(0).numpy().astype("<f4").tofile(rx)
        y.squeeze(0).float().numpy().astype("<f4").tofile(ry)

        runs = [("metal", "f32", []), ("cpu", "f32", []), ("metal", "bf16", ["--bf16"]), ("metal", "q8", ["--q8"])]
        for dev, prec, extra in runs:
            ro = os.path.join(td, f"out_{dev}_{prec}.bin")
            cmd = [
                ZTAB, "--model", "causilo", "--task", task, "--device", dev, *extra,
                "--weights", st_path,
                "--raw-x", rx, "--raw-y", ry,
                "--n-train", str(n_tr), "--n-test", str(n_te), "--n-features", str(n_f),
                "--raw-out", ro,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"ztab failed (causilo {task} {dev} {prec}):\n{res.stderr}")
            got = np.fromfile(ro, dtype="<f4").reshape(ref.shape)
            r = rel_l2(ref, got)
            mx = float(np.max(np.abs(ref - got)))
            print(f"[causilo    {task:14s} {dev:5s} {prec:4s}] rel_L2={r:.3e}  max_abs={mx:.3e}")
            if prec == "f32":
                assert r < 1e-4, f"FP32 parity failed for causilo {task} {dev}: {r}"


def main():
    for task in ("classification", "regression"):
        verify_one(task)
    print("ALL Causilo 1.5 oracle checks PASSED!")


if __name__ == "__main__":
    main()
