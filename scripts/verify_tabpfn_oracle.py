#!/usr/bin/env python3
"""Verify FP32 numerical parity of ztab TabPFN v3.5 against official PyTorch TabPFNV3p5 (classification & regression)."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

# Add copied tabpfn package parent to sys.path if tabpfn isn't installed
SCRATCH_PKG_PARENT = Path("/Users/n283t/.gemini/antigravity/brain/5f047b34-e199-4665-a893-193afb4f1648/scratch")
if (SCRATCH_PKG_PARENT / "tabpfn_pkg").exists():
    # Create a tiny symlink/alias or load via importlib if needed
    pass

ZTAB_BIN = Path.home() / "ghq/github.com/N283T/ztab/zig-out/bin/ztab"
WEIGHTS_PATH = Path.home() / ".cache/ztab/tabpfn/tabpfn-v3.5-20260909.safetensors"


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def load_pytorch_tabpfn_v35():
    import types

    pkg_dir = SCRATCH_PKG_PARENT / "tabpfn_pkg"
    # Register namespace stubs for tabpfn & tabpfn.architectures to avoid importing sklearn-heavy __init__.py
    for mod_name, subdir in [
        ("tabpfn", pkg_dir),
        ("tabpfn.architectures", pkg_dir / "architectures"),
        ("tabpfn.architectures.shared", pkg_dir / "architectures/shared"),
        ("tabpfn.preprocessing", pkg_dir / "preprocessing"),
        ("tabpfn.preprocessing.torch", pkg_dir / "preprocessing/torch"),
    ]:
        m = types.ModuleType(mod_name)
        m.__path__ = [str(subdir)]
        sys.modules[mod_name] = m

    from tabpfn.architectures.tabpfn_v3_5 import TabPFNV3p5, parse_config

    with open(WEIGHTS_PATH, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    cfg_dict = json.loads(hdr["__metadata__"]["config"])
    cfg, _ = parse_config(cfg_dict)
    model = TabPFNV3p5(config=cfg)
    sd = load_file(str(WEIGHTS_PATH), device="cpu")
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def verify_tabpfn() -> None:
    print("=== Verifying TabPFN v3.5 FP32 numerical parity (Metal & CPU vs PyTorch CPU) ===")
    model = load_pytorch_tabpfn_v35()

    rng = np.random.default_rng(123)
    n_train, n_test, n_feat = 48, 16, 6
    X_all = rng.normal(loc=2.0, scale=3.5, size=(n_train + n_test, n_feat)).astype(np.float32)
    # Inject a few NaNs to verify NaN indicator + imputation + ECDF tie handling!
    X_all[3, 1] = np.nan
    X_all[n_train + 2, 1] = np.nan
    X_all[10, 4] = np.nan

    cases = [
        ("classification", "multiclass", rng.integers(0, 4, size=(n_train,)).astype(np.float32)),
        ("regression", "regression", rng.normal(size=(n_train,)).astype(np.float32)),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        x_bin = tmp_p / "x.bin"
        X_all.tofile(x_bin)

        for task_cli, task_pt, y_tr in cases:
            with torch.no_grad():
                x_t = torch.from_numpy(X_all).unsqueeze(1)  # (R, B=1, C)
                y_t = torch.from_numpy(y_tr).unsqueeze(1)   # (N, B=1)
                ref_t = model(x_t, y_t, task_type=task_pt)  # (M, B=1, out_dim)
                ref = ref_t.squeeze(1).numpy().astype(np.float32)

            y_bin = tmp_p / f"y_{task_cli}.bin"
            y_tr.tofile(y_bin)

            for device in ["metal", "cpu"]:
                out_bin = tmp_p / f"out_{task_cli}_{device}.bin"
                subprocess.run(
                    [
                        str(ZTAB_BIN),
                        "--model",
                        "tabpfn",
                        "--task",
                        task_cli,
                        "--device",
                        device,
                        "--weights",
                        str(WEIGHTS_PATH),
                        "--raw-x",
                        str(x_bin),
                        "--raw-y",
                        str(y_bin),
                        "--n-train",
                        str(n_train),
                        "--n-test",
                        str(n_test),
                        "--n-features",
                        str(n_feat),
                        "--raw-out",
                        str(out_bin),
                    ],
                    check=True,
                )
                got = np.fromfile(out_bin, dtype=np.float32).reshape(ref.shape)
                max_abs = float(np.max(np.abs(got - ref)))
                rl2 = rel_l2(got, ref)
                print(f"  [TabPFN v3.5 {task_cli:14s} | {device:5s}] max_abs={max_abs:.2e}  rel_L2={rl2:.2e}")
                assert rl2 < 1e-4, f"TabPFN v3.5 {task_cli} {device} mismatch: rel_L2={rl2}"

    print("\nALL TABPFN v3.5 ORACLES PASSED!")


if __name__ == "__main__":
    verify_tabpfn()
