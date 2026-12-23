#!/usr/bin/env python3
"""End-to-end real tabular ML benchmark & bidirectional LightGBM verification for ztab."""
from __future__ import annotations

import csv
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine
from sklearn.metrics import accuracy_score, log_loss, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

ZTAB_BIN = Path.home() / "ghq/github.com/N283T/ztab/zig-out/bin/ztab"


def write_csv(path: Path, X: np.ndarray, y: np.ndarray) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"f{i}" for i in range(X.shape[1])] + ["target"])
        for row, yi in zip(X, y):
            vals = ["" if np.isnan(v) else f"{float(v):.6g}" for v in row]
            w.writerow(vals + [f"{int(yi)}" if y.dtype.kind in "iu" else f"{float(yi):.6g}"])


def read_preds(path: Path, is_clf: bool) -> tuple[np.ndarray, np.ndarray | None]:
    with open(path) as f:
        rows = list(csv.reader(f))
    header = rows[0]
    data = np.array([[float(x) for x in r] for r in rows[1:]], dtype=np.float64)
    if not is_clf:
        return data[:, 0], None
    if len(header) == 2 and header[0] == "prob_1":
        p1 = data[:, 0]
        probs = np.stack([1.0 - p1, p1], axis=1)
        return data[:, 1].astype(int), probs
    return data[:, -1].astype(int), data[:, :-1]


def run_ztab(model: str, task: str, tr_csv: Path, te_csv: Path, out_csv: Path, extra: list[str]) -> float:
    cmd = [
        str(ZTAB_BIN),
        "--model", model,
        "--task", task,
        "--train", str(tr_csv),
        "--test", str(te_csv),
        "--target", "target",
        "--out", str(out_csv),
        *extra,
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    for line in res.stderr.splitlines():
        if line.startswith("ztab "):
            pass
    return dt_ms


def verify_lgbm_zig_to_python(tmp: Path) -> None:
    import lightgbm as lgb

    print("=== Bidirectional LightGBM .txt test: ztab pure-Zig train -> Python lightgbm load ===")
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(250, 6)).astype(np.float32)
    X_te = rng.normal(size=(80, 6)).astype(np.float32)
    X_tr[rng.random(X_tr.shape) < 0.05] = np.nan
    X_te[rng.random(X_te.shape) < 0.05] = np.nan
    y_tr = np.nan_to_num(3.0 * X_tr[:, 0] - 2.0 * X_tr[:, 1] + X_tr[:, 2] * X_tr[:, 3], nan=0.0).astype(np.float32)
    y_te = np.nan_to_num(3.0 * X_te[:, 0] - 2.0 * X_te[:, 1] + X_te[:, 2] * X_te[:, 3], nan=0.0).astype(np.float32)

    tr_csv, te_csv = tmp / "rt_tr.csv", tmp / "rt_te.csv"
    out_csv, model_txt = tmp / "rt_out.csv", tmp / "ztab_trained.txt"
    write_csv(tr_csv, X_tr, y_tr)
    write_csv(te_csv, X_te, y_te)

    run_ztab("lgbm", "regression", tr_csv, te_csv, out_csv, ["--n-estimators", "50", "--num-leaves", "15", "--min-data-in-leaf", "8", "--lgbm-save", str(model_txt)])
    z_preds, _ = read_preds(out_csv, False)

    bst = lgb.Booster(model_file=str(model_txt))
    py_preds = bst.predict(X_te)
    max_diff = float(np.max(np.abs(z_preds - py_preds)))
    rmse_z = root_mean_squared_error(y_te, z_preds)
    print(f"  [Zig->Python LightGBM] max_diff={max_diff:.2e}  test_RMSE={rmse_z:.4f}")
    assert max_diff < 1e-4, f"Zig->Python LGBM mismatch: {max_diff}"


def main() -> None:
    import lightgbm as lgb

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        verify_lgbm_zig_to_python(tmp)

        datasets = [
            ("BreastCancer (569x30, 2-cls)", "classification", *load_breast_cancer(return_X_y=True)),
            ("Wine (178x13, 3-cls)", "classification", *load_wine(return_X_y=True)),
            ("Digits (1797x64, 10-cls)", "classification", *load_digits(return_X_y=True)),
            ("Diabetes (442x10, reg)", "regression", *load_diabetes(return_X_y=True)),
        ]

        # Add a synthetic nonlinear 1000x20 dataset with 10% missing NaNs
        rng = np.random.default_rng(42)
        Xs = rng.normal(size=(1000, 20)).astype(np.float32)
        ys = (2.5 * np.sin(Xs[:, 0]) + 1.8 * Xs[:, 1] * Xs[:, 2] - 1.2 * Xs[:, 3] ** 2 + 0.3 * rng.normal(size=1000)).astype(np.float32)
        Xs[rng.random(Xs.shape) < 0.10] = np.nan
        datasets.append(("Synth-NaN10% (1000x20, reg)", "regression", Xs, ys))

        print("\n=== Real Tabular ML Benchmark (Apple M5 Ultra) ===")
        for name, task, X, y in datasets:
            is_clf = task == "classification"
            strat = y if is_clf else None
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=strat)
            tr_csv, te_csv = tmp / "tr.csv", tmp / "te.csv"
            write_csv(tr_csv, X_tr, y_tr)
            write_csv(te_csv, X_te, y_te)

            print(f"\n--- {name} (train={len(X_tr)}, test={len(X_te)}, feat={X.shape[1]}) ---")

            # Python LightGBM baseline
            t0 = time.perf_counter()
            if is_clf:
                n_cls = int(np.max(y)) + 1
                clf = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=31, min_child_samples=10, verbose=-1, random_state=42)
                clf.fit(X_tr, y_tr)
                py_probs = clf.predict_proba(X_te)
                py_pred = np.argmax(py_probs, axis=1)
                py_ms = (time.perf_counter() - t0) * 1000.0
                print(f"  {'Python lightgbm':26s}  Acc={accuracy_score(y_te, py_pred):.4f}  LogLoss={log_loss(y_te, py_probs, labels=list(range(n_cls))):.4f}  wall={py_ms:6.0f}ms")
            else:
                reg = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, num_leaves=31, min_child_samples=10, verbose=-1, random_state=42)
                reg.fit(X_tr, y_tr)
                py_pred = reg.predict(X_te)
                py_ms = (time.perf_counter() - t0) * 1000.0
                print(f"  {'Python lightgbm':26s}  RMSE={root_mean_squared_error(y_te, py_pred):8.4f}  R2={r2_score(y_te, py_pred):7.4f}  wall={py_ms:6.0f}ms")

            runs = [
                ("ztab lgbm (pure-Zig)", "lgbm", ["--n-estimators", "100", "--min-data-in-leaf", "10"]),
                ("ztab tabicl (Metal BF16)", "tabicl", ["--device", "metal", "--bf16", "--ensemble", "4"]),
                ("ztab tabpfn-v2.6 (M BF16)", "tabpfn-v2.6", ["--device", "metal", "--bf16", "--ensemble", "4"]),
                ("ztab tabpfn-v3.5 (M BF16)", "tabpfn", ["--device", "metal", "--bf16", "--ensemble", "4"]),
                ("ztab tabpfn-v3.5 (M Q8)", "tabpfn", ["--device", "metal", "--q8", "--ensemble", "4"]),
            ]

            for label, model, extra in runs:
                out_csv = tmp / "out.csv"
                wall_ms = run_ztab(model, task, tr_csv, te_csv, out_csv, extra)
                preds, probs = read_preds(out_csv, is_clf)
                if is_clf:
                    n_cls = int(np.max(y)) + 1
                    print(f"  {label:26s}  Acc={accuracy_score(y_te, preds):.4f}  LogLoss={log_loss(y_te, probs, labels=list(range(n_cls))):.4f}  wall={wall_ms:6.0f}ms")
                else:
                    print(f"  {label:26s}  RMSE={root_mean_squared_error(y_te, preds):8.4f}  R2={r2_score(y_te, preds):7.4f}  wall={wall_ms:6.0f}ms")


if __name__ == "__main__":
    main()
