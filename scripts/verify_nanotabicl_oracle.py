#!/usr/bin/env python3
"""Verify NanoTabICLv2 PyTorch CPU FP32 vs ztab Metal & CPU FP32 parity."""

import json
import os
import subprocess
import sys
import tempfile
import numpy as np
import torch
from safetensors.torch import save_file

REF = "/Users/n283t/.gemini/antigravity/brain/5f047b34-e199-4665-a893-193afb4f1648/scratch/refs/nanotabicl"
sys.path.insert(0, REF)
from model import NanoTabICLv2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZTAB = os.path.join(REPO, "zig-out", "bin", "ztab")


def rel_l2(a, b):
    num = np.linalg.norm((a - b).ravel())
    den = np.linalg.norm(a.ravel()) + 1e-12
    return float(num / den)


def check(task: str, max_classes: int, out_dim: int):
    torch.manual_seed(123)
    np.random.seed(123)
    model = NanoTabICLv2(
        max_classes=max_classes, out_dim=out_dim,
        embed_dim=64, col_num_blocks=2, row_num_blocks=2, icl_num_blocks=3,
        col_nhead=4, row_nhead=4, icl_nhead=4,
        feature_group_size=3, n_cls_cols=4, n_cls_rows=16,
    ).eval()

    n_tr, n_te, n_f = 24, 10, 6
    x = torch.randn(1, n_tr + n_te, n_f)
    y = torch.randint(0, max_classes, (1, n_tr)) if max_classes > 0 else torch.randn(1, n_tr)
    with torch.no_grad():
        ref = model(x, y).squeeze(0).numpy().astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        st_path = os.path.join(td, f"nano_{task}.safetensors")
        sd = {k: v.detach().contiguous().float().clone() for k, v in model.state_dict().items()}
        meta = {"config": json.dumps({"col_nhead": 4, "row_nhead": 4, "icl_nhead": 4})}
        save_file(sd, st_path, metadata=meta)

        rx = os.path.join(td, "x.bin")
        ry = os.path.join(td, "y.bin")
        x.squeeze(0).numpy().astype("<f4").tofile(rx)
        y.squeeze(0).float().numpy().astype("<f4").tofile(ry)

        for dev in ("metal", "cpu"):
            ro = os.path.join(td, f"out_{dev}.bin")
            cmd = [
                ZTAB, "--model", "nanotabicl", "--task", task, "--device", dev,
                "--weights", st_path,
                "--raw-x", rx, "--raw-y", ry,
                "--n-train", str(n_tr), "--n-test", str(n_te), "--n-features", str(n_f),
                "--raw-out", ro,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"ztab failed ({dev}):\n{res.stderr}")
            got = np.fromfile(ro, dtype="<f4").reshape(ref.shape)
            r = rel_l2(ref, got)
            mx = float(np.max(np.abs(ref - got)))
            print(f"[nanotabicl {task:14s} {dev:5s}] rel_L2={r:.3e}  max_abs={mx:.3e}")
            assert r < 1e-5, f"Parity failed: {r}"


def main():
    check("classification", max_classes=10, out_dim=10)
    check("regression", max_classes=0, out_dim=32)
    print("ALL NanoTabICLv2 oracle checks PASSED!")


if __name__ == "__main__":
    main()
