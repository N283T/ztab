#!/usr/bin/env python3
"""Verify stage-by-stage FP32 numerical parity of ztab LightGBM & TabICL v2 against official Python libraries."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

ZTAB_BIN = Path.home() / "ghq/github.com/N283T/ztab/zig-out/bin/ztab"


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def verify_lgbm() -> None:
    import lightgbm as lgb

    print("=== 1. Verifying LightGBM .txt compatibility & pure-Zig inference parity ===")
    rng = np.random.default_rng(42)
    n_train, n_test, n_feat = 300, 100, 8
    X_tr = rng.normal(size=(n_train, n_feat)).astype(np.float32)
    X_te = rng.normal(size=(n_test, n_feat)).astype(np.float32)
    # Inject NaNs
    X_tr[rng.random(X_tr.shape) < 0.08] = np.nan
    X_te[rng.random(X_te.shape) < 0.08] = np.nan

    cases = [
        ("regression", 1, np.nan_to_num(2.0 * X_tr[:, 0] - 1.5 * X_tr[:, 1] + X_tr[:, 2] ** 2, nan=0.3)),
        ("binary", 1, (np.nan_to_num(X_tr[:, 0] + X_tr[:, 1] - 0.5 * X_tr[:, 2], nan=0.0) > 0).astype(np.float32)),
        ("multiclass", 3, np.digitize(np.nan_to_num(X_tr[:, 0] - X_tr[:, 1], nan=0.0), [-0.5, 0.5]).astype(np.float32)),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for obj, n_cls, y_tr in cases:
            params = {
                "objective": obj,
                "learning_rate": 0.1,
                "num_leaves": 15,
                "min_data_in_leaf": 10,
                "verbose": -1,
                "seed": 42,
            }
            if obj == "multiclass":
                params["num_class"] = n_cls
            dtrain = lgb.Dataset(X_tr, label=y_tr)
            bst = lgb.train(params, dtrain, num_boost_round=25)
            model_txt = tmp_p / f"lgb_{obj}.txt"
            bst.save_model(str(model_txt))

            ref = bst.predict(X_te).astype(np.float32).reshape(n_test, -1)
            x_bin = tmp_p / f"x_{obj}.bin"
            out_bin = tmp_p / f"out_{obj}.bin"
            X_te.tofile(x_bin)

            subprocess.run(
                [
                    str(ZTAB_BIN),
                    "--model",
                    "lgbm",
                    "--lgbm-load",
                    str(model_txt),
                    "--raw-x",
                    str(x_bin),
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
            print(f"  [LGBM {obj:10s}] max_abs={max_abs:.2e}  rel_L2={rl2:.2e}")
            assert max_abs < 1e-5, f"LGBM {obj} mismatch: {max_abs}"


def verify_tabicl() -> None:
    import torch
    from tabicl._model.inference_config import InferenceConfig
    from tabicl._model.tabicl import TabICL

    print("\n=== 2. Verifying TabICL v2 FP32 numerical parity (Metal & CPU vs PyTorch CPU) ===")
    rng = np.random.default_rng(7)
    n_train, n_test, n_feat = 48, 16, 6
    X_all = rng.normal(size=(n_train + n_test, n_feat)).astype(np.float32)

    configs = [
        (
            "classification",
            Path.home() / ".cache/ztab/tabicl/tabicl-classifier-v2-20260212.ckpt",
            Path.home() / ".cache/ztab/tabicl/tabicl-classifier-v2.safetensors",
            rng.integers(0, 3, size=(n_train,)).astype(np.float32),
            3,
        ),
        (
            "regression",
            Path.home() / ".cache/ztab/tabicl/tabicl-regressor-v2-20260212.ckpt",
            Path.home() / ".cache/ztab/tabicl/tabicl-regressor-v2.safetensors",
            rng.normal(size=(n_train,)).astype(np.float32),
            0,
        ),
    ]

    inf_cfg = InferenceConfig()
    for sub in (inf_cfg.COL_CONFIG, inf_cfg.ROW_CONFIG, inf_cfg.ICL_CONFIG):
        sub.device = "cpu"
        sub.use_amp = False

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        x_bin = tmp_p / "x.bin"
        X_all.tofile(x_bin)

        for task, ckpt_path, st_path, y_tr, n_cls in configs:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = TabICL(**ckpt["config"])
            model.load_state_dict(ckpt["state_dict"])
            model.eval()

            with torch.no_grad():
                X_t = torch.from_numpy(X_all).unsqueeze(0)
                y_t = torch.from_numpy(y_tr).unsqueeze(0)
                ref_t = model(X_t, y_t, return_logits=True, inference_config=inf_cfg)
                ref = ref_t.squeeze(0).numpy().astype(np.float32)

            y_bin = tmp_p / f"y_{task}.bin"
            y_tr.tofile(y_bin)

            for device in ["metal", "cpu"]:
                out_bin = tmp_p / f"out_{task}_{device}.bin"
                subprocess.run(
                    [
                        str(ZTAB_BIN),
                        "--model",
                        "tabicl",
                        "--task",
                        task,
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
                got_full = np.fromfile(out_bin, dtype=np.float32).reshape(n_test, -1)
                got = got_full[:, : ref.shape[1]]
                max_abs = float(np.max(np.abs(got - ref)))
                rl2 = rel_l2(got, ref)
                print(f"  [TabICL v2 {task:14s} | {device:5s}] max_abs={max_abs:.2e}  rel_L2={rl2:.2e}")
                assert rl2 < 1e-4, f"TabICL {task} {device} mismatch: rel_L2={rl2}"


if __name__ == "__main__":
    verify_lgbm()
    verify_tabicl()
    print("\nALL LGBM + TABICL V2 ORACLES PASSED!")
