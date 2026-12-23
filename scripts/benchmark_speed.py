#!/usr/bin/env python3
"""Speed benchmark: ztab (Metal FP32/BF16/Q8 & CPU AMX) vs PyTorch (CPU & MPS) on TabICL v2 & TabPFN v3.5."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ZTAB_BIN = Path.home() / "ghq/github.com/N283T/ztab/zig-out/bin/ztab"
SCRATCH_PKG_PARENT = Path("/Users/n283t/.gemini/antigravity/brain/5f047b34-e199-4665-a893-193afb4f1648/scratch")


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
    # Parse load=Xms forward=Yms from stderr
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

    print(f"=== Throughput Benchmark (train={n_tr}, test={n_te}, features={n_f}, 4 classes, Apple M5 Ultra) ===")

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        xb, yb, ob = tp / "x.bin", tp / "y.bin", tp / "out.bin"
        X.tofile(xb)
        y.tofile(yb)

        # 1. TabICL v2
        from tabicl._model.inference_config import InferenceConfig
        from tabicl._model.tabicl import TabICL

        print("\n--- TabICL v2 (Classifier) ---")
        ckpt = torch.load(Path.home() / ".cache/ztab/tabicl/tabicl-classifier-v2-20260212.ckpt", map_location="cpu", weights_only=False)
        for pt_dev in ["cpu", "mps"]:
            m = TabICL(**ckpt["config"]).to(pt_dev)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            ic = InferenceConfig()
            for sub in (ic.COL_CONFIG, ic.ROW_CONFIG, ic.ICL_CONFIG):
                sub.device = pt_dev
                sub.use_amp = (pt_dev == "mps")
            xt = torch.from_numpy(X).unsqueeze(0).to(pt_dev)
            yt = torch.from_numpy(y).unsqueeze(0).to(pt_dev)
            with torch.no_grad():
                _ = m(xt, yt, return_logits=True, inference_config=ic)
                if pt_dev == "mps":
                    torch.mps.synchronize()
                t0 = time.perf_counter()
                _ = m(xt, yt, return_logits=True, inference_config=ic)
                if pt_dev == "mps":
                    torch.mps.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
            print(f"  PyTorch TabICL ({pt_dev:3s})     forward={dt:7.1f} ms")

        for dev, pf, lbl in [
            ("metal", None, "ztab Metal FP32"),
            ("metal", "--bf16", "ztab Metal BF16"),
            ("metal", "--q8", "ztab Metal Q8  "),
            ("cpu", None, "ztab CPU FP32  "),
        ]:
            lm, fm = bench_ztab("tabicl", dev, pf, xb, yb, ob, n_tr, n_te, n_f)
            print(f"  {lbl:24s}  load={lm:5.0f} ms  forward={fm:7.1f} ms")

        # 2. TabPFN v3.5
        print("\n--- TabPFN v3.5 (Unified 835 MB) ---")
        setup_tabpfn_imports()
        from tabpfn.architectures.tabpfn_v3_5 import TabPFNV3p5, parse_config

        wpath = Path.home() / ".cache/ztab/tabpfn/tabpfn-v3.5-20260909.safetensors"
        with open(wpath, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        cfg, _ = parse_config(json.loads(hdr["__metadata__"]["config"]))
        sd = load_file(str(wpath), device="cpu")
        for pt_dev in ["cpu", "mps"]:
            m = TabPFNV3p5(config=cfg)
            m.load_state_dict(sd, strict=True)
            m = m.to(pt_dev).eval()
            xt = torch.from_numpy(X).unsqueeze(1).to(pt_dev)
            yt = torch.from_numpy(y).unsqueeze(1).to(pt_dev)
            with torch.no_grad():
                _ = m(xt, yt, task_type="multiclass")
                if pt_dev == "mps":
                    torch.mps.synchronize()
                t0 = time.perf_counter()
                _ = m(xt, yt, task_type="multiclass")
                if pt_dev == "mps":
                    torch.mps.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
            print(f"  PyTorch TabPFN v3.5 ({pt_dev:3s}) forward={dt:7.1f} ms")

        for dev, pf, lbl in [
            ("metal", None, "ztab Metal FP32"),
            ("metal", "--bf16", "ztab Metal BF16"),
            ("metal", "--q8", "ztab Metal Q8  "),
            ("cpu", None, "ztab CPU FP32  "),
        ]:
            lm, fm = bench_ztab("tabpfn", dev, pf, xb, yb, ob, n_tr, n_te, n_f)
            print(f"  {lbl:24s}  load={lm:5.0f} ms  forward={fm:7.1f} ms")


if __name__ == "__main__":
    main()
