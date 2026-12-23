#!/usr/bin/env python3
"""Verify FP32 numerical parity of ztab TabPFN v2.6 against official PyTorch TabPFNV2p6 (classification & regression)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

SCRATCH_PKG_PARENT = Path("/Users/n283t/.gemini/antigravity/brain/5f047b34-e199-4665-a893-193afb4f1648/scratch")
ZTAB_BIN = Path.home() / "ghq/github.com/N283T/ztab/zig-out/bin/ztab"


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def setup_tabpfn_imports():
    pkg_dir = SCRATCH_PKG_PARENT / "tabpfn_pkg"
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


def verify_v26() -> None:
    setup_tabpfn_imports()
    from tabpfn.architectures.tabpfn_v2_6 import get_architecture, parse_config

    print("=== Verifying TabPFN v2.6 FP32 numerical parity (Metal & CPU vs PyTorch CPU) ===")
    rng = np.random.default_rng(77)
    n_train, n_test, n_feat = 48, 16, 7
    X_all = rng.normal(loc=1.5, scale=2.5, size=(n_train + n_test, n_feat)).astype(np.float32)
    X_all[4, 2] = np.nan
    X_all[n_train + 3, 2] = np.nan

    cases = [
        (
            "classification",
            Path.home() / ".cache/ztab/tabpfn/006-tabpfn-v2.6-classifier-v2.6_default.ckpt",
            Path.home() / ".cache/ztab/tabpfn/tabpfn-v2.6-classifier.safetensors",
            rng.integers(0, 4, size=(n_train,)).astype(np.float32),
        ),
        (
            "regression",
            Path.home() / ".cache/ztab/tabpfn/005-tabpfn-v2.6-regressor-v2.6_default.ckpt",
            Path.home() / ".cache/ztab/tabpfn/tabpfn-v2.6-regressor.safetensors",
            rng.normal(size=(n_train,)).astype(np.float32),
        ),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        x_bin = tmp_p / "x.bin"
        X_all.tofile(x_bin)

        for task_cli, ckpt_path, st_path, y_tr in cases:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg, _ = parse_config(ckpt["config"])
            model = get_architecture(cfg)
            sd = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("criterion.")}
            model.load_state_dict(sd, strict=True)
            model.eval()

            with torch.no_grad():
                x_t = torch.from_numpy(X_all).unsqueeze(1)  # (R, B=1, C)
                y_t = torch.from_numpy(y_tr).unsqueeze(1)   # (N, B=1)
                ref_t = model(x_t, y_t)  # (M, B=1, out_dim)
                ref = ref_t.squeeze(1).numpy().astype(np.float32)

            y_bin = tmp_p / f"y_{task_cli}.bin"
            y_tr.tofile(y_bin)

            for device in ["metal", "cpu"]:
                out_bin = tmp_p / f"out_{task_cli}_{device}.bin"
                subprocess.run(
                    [
                        str(ZTAB_BIN),
                        "--model",
                        "tabpfn-v2.6",
                        "--task",
                        task_cli,
                        "--device",
                        device,
                        "--weights",
                        str(st_path),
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
                print(f"  [TabPFN v2.6 {task_cli:14s} | {device:5s}] max_abs={max_abs:.2e}  rel_L2={rl2:.2e}")
                assert rl2 < 1e-4, f"TabPFN v2.6 {task_cli} {device} mismatch: rel_L2={rl2}"

    print("\nALL TABPFN v2.6 ORACLES PASSED!")


if __name__ == "__main__":
    verify_v26()
