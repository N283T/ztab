#!/usr/bin/env python3
"""Verify NVIDIA Kumo-Tabular (small & large, clf & reg) PyTorch FP32 vs ztab Metal/CPU/BF16/Q8."""

import os
import subprocess
import sys
import tempfile
import numpy as np
import torch

REF_SDM = "/Users/n283t/.gemini/antigravity/brain/5f047b34-e199-4665-a893-193afb4f1648/scratch/refs/sdm"
sys.path.insert(0, REF_SDM)
from sdm.models.kumo.tabular.model import _KumoTabular, MODEL_KWARGS

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZTAB = os.path.join(REPO, "zig-out", "bin", "ztab")


def rel_l2(a, b):
    return float(np.linalg.norm((a - b).ravel()) / (np.linalg.norm(a.ravel()) + 1e-12))


def verify_one(size: str, task: str):
    fname = "classifier" if task == "classification" else "regressor"
    pt_path = os.path.expanduser(f"~/.cache/ztab/kumo/{size}_{fname}.pt")
    st_path = os.path.expanduser(f"~/.cache/ztab/kumo/{size}_{fname}.safetensors")
    if not os.path.exists(pt_path) or not os.path.exists(st_path):
        print(f"SKIP missing {size} {task}")
        return

    model = _KumoTabular(
        num_classes=10 if task == "classification" else 0,
        num_quantiles=999 if task == "regression" else 0,
        **MODEL_KWARGS[size],
    ).eval()
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    ckpt = {k.replace(".sdpa.query_scaling.", ".query_scaling."): v for k, v in ckpt.items()}
    for k in [k for k in ckpt if k.endswith(".0.inv_freq")]:
        prefix = k.split("row_blocks.")[0]
        ckpt[f"{prefix}rope.inv_freq"] = ckpt.pop(k)
    model.load_state_dict(ckpt, assign=True)

    torch.manual_seed(42)
    n_tr, n_te, n_f = 24, 10, 7
    x = torch.randn(n_tr + n_te, n_f)
    # Inject NaNs to verify missingness handling matches PyTorch!
    x[2, 1] = float("nan")
    x[n_tr + 1, 3] = float("nan")
    x[5, 5] = float("nan")
    y = torch.randint(0, 5, (n_tr,)) if task == "classification" else torch.randn(n_tr)
    cat_mask = torch.zeros(n_f, dtype=torch.bool)

    with torch.no_grad():
        ref = model(x, y, cat_mask).numpy().astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        rx = os.path.join(td, "x.bin")
        ry = os.path.join(td, "y.bin")
        x.numpy().astype("<f4").tofile(rx)
        y.float().numpy().astype("<f4").tofile(ry)

        model_flag = f"kumo-{size}"
        runs = [("metal", "f32", []), ("cpu", "f32", []), ("metal", "bf16", ["--bf16"]), ("metal", "q8", ["--q8"])]
        for dev, prec, extra in runs:
            ro = os.path.join(td, f"out_{dev}_{prec}.bin")
            cmd = [
                ZTAB, "--model", model_flag, "--task", task, "--device", dev, *extra,
                "--weights", st_path,
                "--raw-x", rx, "--raw-y", ry,
                "--n-train", str(n_tr), "--n-test", str(n_te), "--n-features", str(n_f),
                "--raw-out", ro,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"ztab failed ({model_flag} {task} {dev} {prec}):\n{res.stderr}")
            got = np.fromfile(ro, dtype="<f4").reshape(ref.shape)
            r = rel_l2(ref, got)
            mx = float(np.max(np.abs(ref - got)))
            print(f"[{model_flag:10s} {task:14s} {dev:5s} {prec:4s}] rel_L2={r:.3e}  max_abs={mx:.3e}")
            if prec == "f32":
                assert r < 1e-4, f"FP32 parity failed for {model_flag} {task} {dev}: {r}"


def main():
    for size in ("small", "large"):
        for task in ("classification", "regression"):
            verify_one(size, task)
    print("ALL Kumo-Tabular oracle checks PASSED!")


if __name__ == "__main__":
    main()
