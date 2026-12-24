"""Parity and warm Metal GPU tests for the ztab Python package."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.parquet as pq
import pytest
from sklearn import datasets, metrics as sk_metrics
from sklearn.decomposition import PCA as SkPCA
from sklearn.linear_model import Lasso as SkLasso, LogisticRegression as SkLogReg, Ridge as SkRidge
from sklearn.naive_bayes import GaussianNB as SkGNB
from sklearn.neighbors import KNeighborsClassifier as SkKNN
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler as SkMinMax,
    RobustScaler as SkRobust,
    StandardScaler as SkStandard,
)
from sklearn.svm import SVC as SkSVC

import ztab


def test_version_and_device():
    assert ztab.ABI_VERSION == 1
    assert isinstance(ztab.__version__, str) and len(ztab.__version__) > 0
    dev = ztab.engine_device_name("auto", "f16")
    print(f"\n[ztab] version={ztab.__version__} device={dev}")
    assert len(dev) > 0


def test_dataframe_io_and_ops(tmp_path: Path):
    pdf = pd.DataFrame({
        "group": ["a", "b", "a", "b", "a", "c"],
        "x": [1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
        "y": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })
    csv_path = tmp_path / "data.csv"
    pq_path = tmp_path / "data.parquet"
    pq_out = tmp_path / "out.parquet"
    arrow_path = tmp_path / "data.feather"
    npy_path = tmp_path / "arr.npy"

    pdf.to_csv(csv_path, index=False)
    pq.write_table(pa.Table.from_pandas(pdf), pq_path)
    feather.write_feather(pdf, arrow_path, compression="uncompressed")
    arr = np.arange(12, dtype=np.float32).reshape(4, 3)
    np.save(npy_path, arr)

    df_csv = ztab.read_csv(csv_path)
    df_pq = ztab.read_parquet(pq_path)
    df_ar = ztab.read_arrow(arrow_path)
    df_np = ztab.read_npy(npy_path)

    assert df_csv.shape == (6, 3)
    assert df_pq.shape == (6, 3)
    assert df_ar.shape == (6, 3)
    assert df_np.shape == (4, 3)
    np.testing.assert_allclose(df_pq["x"], pdf["x"].to_numpy())
    np.testing.assert_allclose(df_ar["y"], pdf["y"].to_numpy())
    np.testing.assert_allclose(df_np.to_numpy(), arr)

    # Filter, sort, groupby, parquet round-trip
    f = df_csv.filter("x", ">=", 3.0)
    assert f.shape == (4, 3)
    s = f.sort("x", descending=True)
    np.testing.assert_allclose(s["x"], [6.0, 5.0, 4.0, 3.0])

    g = df_csv.groupby("group", "x", agg="mean").sort("group", descending=False)
    assert g.shape[0] == 3
    np.testing.assert_allclose(sorted(g.column_numpy(1)), [2.0, 4.5, 6.0])

    df_csv.to_parquet(pq_out)
    df_rt = ztab.read_parquet(pq_out)
    assert df_rt.shape == (6, 3)
    np.testing.assert_allclose(df_rt["y"], pdf["y"].to_numpy())

    # Join
    right_pdf = pd.DataFrame({"group": ["a", "b"], "weight": [100.0, 200.0]})
    right_path = tmp_path / "right.csv"
    right_pdf.to_csv(right_path, index=False)
    j = df_csv.join(ztab.read_csv(right_path), left_on="group", how="inner")
    assert j.shape == (5, 4)

    # Describe (1 row per numeric column x 10 stat columns)
    desc = df_csv.describe()
    assert desc.shape == (2, 10)


def test_metrics_parity_sklearn():
    rng = np.random.default_rng(42)
    y_bin = rng.integers(0, 2, size=300)
    scores = np.clip(y_bin * 0.6 + rng.uniform(0, 0.7, size=300), 1e-4, 1 - 1e-4)
    preds = (scores >= 0.5).astype(int)

    np.testing.assert_allclose(
        ztab.metrics.roc_auc_score(y_bin, scores),
        sk_metrics.roc_auc_score(y_bin, scores),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        ztab.metrics.average_precision_score(y_bin, scores),
        sk_metrics.average_precision_score(y_bin, scores),
        atol=2e-3,
    )
    np.testing.assert_allclose(
        ztab.metrics.f1_score(y_bin, preds, n_classes=2),
        sk_metrics.f1_score(y_bin, preds, average="binary"),
        atol=1e-5,
    )
    y_mc = rng.integers(0, 3, size=300)
    p_mc = rng.integers(0, 3, size=300)
    np.testing.assert_allclose(
        ztab.metrics.f1_score(y_mc, p_mc, n_classes=3),
        sk_metrics.f1_score(y_mc, p_mc, average="macro"),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        ztab.metrics.log_loss(y_bin, scores, n_classes=2),
        sk_metrics.log_loss(y_bin, scores),
        atol=1e-4,
    )

    yt = rng.normal(size=200)
    yp = yt + rng.normal(scale=0.3, size=200)
    np.testing.assert_allclose(ztab.metrics.r2_score(yt, yp), sk_metrics.r2_score(yt, yp), atol=1e-5)


def test_scalers_parity_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(loc=5.0, scale=2.5, size=(120, 6)).astype(np.float32)

    for ZCls, SkCls in [
        (ztab.StandardScaler, SkStandard),
        (ztab.MinMaxScaler, SkMinMax),
        (ztab.RobustScaler, SkRobust),
    ]:
        z_out = ZCls().fit_transform(X)
        s_out = SkCls().fit_transform(X)
        np.testing.assert_allclose(z_out, s_out, atol=1e-4, rtol=1e-4)

    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    imp = ztab.SimpleImputer(strategy="mean").fit_transform(X_nan)
    assert np.isfinite(imp).all()
    q = ztab.QuantileTransformer(n_quantiles=50, output_distribution="normal").fit_transform(X)
    assert q.shape == X.shape and np.isfinite(q).all()


def test_classic_ml_and_unsupervised():
    X, y = datasets.make_classification(n_samples=260, n_features=8, n_informative=6, random_state=42)
    X_tr, X_te = X[:200].astype(np.float32), X[200:].astype(np.float32)
    y_tr, y_te = y[:200], y[200:]

    Xr, yr = datasets.make_regression(n_samples=260, n_features=8, n_informative=6, noise=5.0, random_state=42)
    Xr_tr, Xr_te = Xr[:200].astype(np.float32), Xr[200:].astype(np.float32)
    yr_tr, yr_te = yr[:200], yr[200:]

    # Ridge (ztab standardizes features internally; compare on unit-variance inputs for exact parity)
    sc = SkStandard()
    Xr_tr_s = sc.fit_transform(Xr_tr).astype(np.float32)
    Xr_te_s = sc.transform(Xr_te).astype(np.float32)
    zr = ztab.Ridge(alpha=1.0).fit(Xr_tr_s, yr_tr).predict(Xr_te_s)
    sr = SkRidge(alpha=1.0).fit(Xr_tr_s, yr_tr).predict(Xr_te_s)
    np.testing.assert_allclose(zr, sr, rtol=1e-4, atol=1e-3)

    zl = ztab.Lasso(alpha=0.5).fit(Xr_tr, yr_tr).predict(Xr_te)
    sl = SkLasso(alpha=0.5).fit(Xr_tr, yr_tr).predict(Xr_te)
    assert ztab.metrics.r2_score(yr_te, zl) > 0.9
    np.testing.assert_allclose(zl, sl, rtol=2e-2, atol=1.0)

    assert ztab.metrics.r2_score(yr_te, ztab.ElasticNet(alpha=0.5, l1_ratio=0.5).fit(Xr_tr, yr_tr).predict(Xr_te)) > 0.9

    # GaussianNB & KNN parity
    np.testing.assert_allclose(
        ztab.GaussianNB().fit(X_tr, y_tr).predict_proba(X_te),
        SkGNB().fit(X_tr, y_tr).predict_proba(X_te),
        atol=1e-4,
    )
    np.testing.assert_allclose(
        ztab.KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr).predict_proba(X_te),
        SkKNN(n_neighbors=5).fit(X_tr, y_tr).predict_proba(X_te),
        atol=1e-5,
    )

    # SVC, LogReg, GBDTs, Forest, MLP
    for clf in [
        ztab.LogisticRegression(alpha=1.0),
        ztab.SVC(C=1.0, kernel="rbf"),
        ztab.LGBMClassifier(n_estimators=30),
        ztab.XGBClassifier(n_estimators=30, max_depth=4),
        ztab.CatBoostClassifier(n_estimators=30, max_depth=4),
        ztab.RandomForestClassifier(n_estimators=30),
        ztab.ExtraTreesClassifier(n_estimators=30),
        ztab.MLPClassifier(hidden_dim=32, epochs=50),
    ]:
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)
        preds = clf.predict(X_te)
        assert probs.shape == (len(X_te), 2)
        assert (preds == y_te).mean() >= 0.70

    # Pipeline compatibility
    pipe = Pipeline([("scaler", ztab.StandardScaler()), ("svc", ztab.SVC(C=1.0))])
    pipe.fit(X_tr, y_tr)
    assert (pipe.predict(X_te) == y_te).mean() >= 0.75

    # Compare SVC decision agreement with sklearn
    sk_acc = (SkSVC(C=1.0, kernel="rbf").fit(X_tr, y_tr).predict(X_te) == y_te).mean()
    assert sk_acc >= 0.75

    # PCA parity (up to column sign)
    zp = ztab.PCA(n_components=3).fit_transform(X_tr)
    sp = SkPCA(n_components=3).fit_transform(X_tr)
    for c in range(3):
        dot = np.dot(zp[:, c], sp[:, c]) / (np.linalg.norm(zp[:, c]) * np.linalg.norm(sp[:, c]) + 1e-12)
        assert abs(dot) > 0.999

    # KMeans & DBSCAN
    Xb, yb = datasets.make_blobs(n_samples=150, centers=3, cluster_std=0.6, random_state=42)
    km = ztab.KMeans(n_clusters=3, n_init=5, random_state=42)
    lbl = km.fit_predict(Xb.astype(np.float32))
    assert sk_metrics.adjusted_rand_score(yb, lbl) > 0.95
    db = ztab.DBSCAN(eps=1.5, min_samples=5)
    dlbl = db.fit_predict(Xb.astype(np.float32))
    assert len(set(dlbl) - {-1}) == 3


def test_foundation_models_warm_metal():
    cache = Path.home() / ".cache" / "ztab"
    models = [
        ("tabicl", ztab.TabICLClassifier, cache / "tabicl/tabicl-classifier-v2.safetensors"),
        ("tabpfn-v2.6", ztab.TabPFNV26Classifier, cache / "tabpfn/tabpfn-v2.6-classifier.safetensors"),
        ("tabpfn", ztab.TabPFNClassifier, cache / "tabpfn/tabpfn-v3.5-20260909.safetensors"),
        ("kumo-small", ztab.KumoClassifier, cache / "kumo/small_classifier.safetensors"),
        ("causilo", ztab.CausiloClassifier, cache / "causilo/classifier.safetensors"),
    ]
    X, y = datasets.make_classification(n_samples=640, n_features=20, n_informative=12, random_state=42)
    X_tr, X_te = X[:512].astype(np.float32), X[512:].astype(np.float32)
    y_tr, y_te = y[:512], y[512:]

    for name, Cls, wpath in models:
        if not wpath.exists():
            pytest.skip(f"Missing weights for {name}: {wpath}")
        clf = Cls(precision="f16")
        clf.fit(X_tr, y_tr)
        # Warm-up call
        _ = clf.predict_proba(X_te)
        # Timed steady-state warm Metal calls (resident GPU weights)
        t0 = time.perf_counter()
        n_rep = 3
        for _ in range(n_rep):
            probs = clf.predict_proba(X_te)
        warm_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
        auc = ztab.metrics.roc_auc_score(y_te, probs[:, 1])
        print(f"[warm Metal f16] {name:12s}  512+128x20  wall={warm_ms:6.2f} ms  AUC={auc:.4f}")
        assert probs.shape == (128, 2)
        assert np.isfinite(probs).all()
        assert auc > 0.80
