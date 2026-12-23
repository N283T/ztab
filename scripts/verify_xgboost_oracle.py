#!/usr/bin/env python3
"""Verify bidirectional official XGBoost 3.x JSON parity between Python xgboost and ztab."""

import os
import subprocess
import tempfile
import numpy as np
import xgboost as xgb

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZTAB = os.path.join(REPO, "zig-out", "bin", "ztab")


def run(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stderr.strip()


def write_csv(path, X, y):
    cols = [f"f{i}" for i in range(X.shape[1])] + ["target"]
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in range(X.shape[0]):
            vals = ["" if np.isnan(v) else f"{v:.7g}" for v in X[r]]
            vals.append(f"{y[r]:.7g}" if np.issubdtype(y.dtype, np.floating) else str(int(y[r])))
            f.write(",".join(vals) + "\n")


def main():
    rng = np.random.default_rng(7)
    n_tr, n_te, n_f = 160, 60, 6
    X = rng.normal(size=(n_tr + n_te, n_f)).astype(np.float32)
    # Inject NaNs
    nan_mask = rng.random(X.shape) < 0.08
    X[nan_mask] = np.nan
    X_clean = np.nan_to_num(X, nan=0.0)
    X_tr, X_te = X[:n_tr], X[n_tr:]

    cases = [
        ("regression", "reg:squarederror", (2.0 * X_clean[:, 0] - 1.5 * X_clean[:, 1] + 0.5 * X_clean[:, 2] ** 2).astype(np.float32), {}),
        ("binary", "binary:logistic", ((X_clean[:, 0] + 0.8 * X_clean[:, 1] - 0.3 * X_clean[:, 2]) > 0).astype(np.int32), {}),
        ("multiclass", "multi:softprob", np.where(X_clean[:, 0] < -0.5, 0, np.where(X_clean[:, 0] > 0.5, 2, 1)).astype(np.int32), {"num_class": 3}),
    ]

    with tempfile.TemporaryDirectory() as td:
        rx = os.path.join(td, "x_te.bin")
        X_te.astype("<f4").tofile(rx)

        for task, obj, y_all, extra in cases:
            y_tr, y_te = y_all[:n_tr], y_all[n_tr:]

            # --- Direction 1: Python XGBoost -> JSON -> ztab ---
            dtr = xgb.DMatrix(X_tr, label=y_tr.astype(np.float32))
            dte = xgb.DMatrix(X_te)
            bst = xgb.train({"objective": obj, "max_depth": 4, "eta": 0.15, "lambda": 1.0, "seed": 42, **extra}, dtr, num_boost_round=15)
            py_model = os.path.join(td, f"py_{task}.json")
            bst.save_model(py_model)
            py_pred = bst.predict(dte).astype(np.float32).reshape(n_te, -1)

            z_out = os.path.join(td, f"z_out_{task}.bin")
            z_task = "regression" if task == "regression" else "classification"
            run([
                ZTAB, "--model", "xgb", "--task", z_task,
                "--xgb-load", py_model,
                "--raw-x", rx, "--n-test", str(n_te), "--n-features", str(n_f), "--raw-out", z_out,
            ])
            z_pred = np.fromfile(z_out, dtype="<f4").reshape(n_te, -1)
            max_abs = float(np.max(np.abs(py_pred - z_pred)))
            print(f"[Py->Zig] xgb {task:10s}: max_abs={max_abs:.3e}  shape={z_pred.shape}")
            assert max_abs < 1e-5, f"Py->Zig mismatch for {task}: {max_abs}"

            # --- Direction 2: ztab train -> JSON -> Python XGBoost ---
            tr_csv = os.path.join(td, f"tr_{task}.csv")
            te_csv = os.path.join(td, f"te_{task}.csv")
            write_csv(tr_csv, X_tr, y_tr)
            write_csv(te_csv, X_te, y_te)
            zig_model = os.path.join(td, f"zig_{task}.json")
            z_preds_csv = os.path.join(td, f"z_preds_{task}.csv")
            run([
                ZTAB, "--model", "xgb", "--task", z_task,
                "--train", tr_csv, "--test", te_csv, "--target", "target",
                "--n-estimators", "15", "--max-depth", "4", "--lr", "0.15", "--lambda-l2", "1.0",
                "--xgb-save", zig_model, "--out", z_preds_csv,
            ])
            # Parse ztab predictions
            with open(z_preds_csv) as f:
                lines = [ln.strip() for ln in f if ln.strip()][1:]
            if task == "multiclass":
                z_p2 = np.array([[float(v) for v in ln.split(",")[:-1]] for ln in lines], dtype=np.float32)
            else:
                z_p2 = np.array([[float(ln.split(",")[0])] for ln in lines], dtype=np.float32)

            bst2 = xgb.Booster()
            bst2.load_model(zig_model)
            py_p2 = bst2.predict(dte).astype(np.float32).reshape(n_te, -1)
            max_abs2 = float(np.max(np.abs(py_p2 - z_p2)))
            print(f"[Zig->Py] xgb {task:10s}: max_abs={max_abs2:.3e}  shape={py_p2.shape}")
            assert max_abs2 < 1e-5, f"Zig->Py mismatch for {task}: {max_abs2}"

    print("ALL XGBoost bidirectional JSON oracle checks PASSED!")


if __name__ == "__main__":
    main()
