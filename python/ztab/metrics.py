"""Evaluation metrics backed by pure-Zig libztab."""

from __future__ import annotations

import numpy as np

from ._ffi import _as_f32, _lib, _ptr_f32


def roc_auc_score(y_true, y_score) -> float:
    yt = _as_f32(np.asarray(y_true).ravel())
    ys = _as_f32(np.asarray(y_score).ravel())
    if yt.shape[0] != ys.shape[0]:
        raise ValueError("y_true and y_score must have the same length")
    return float(_lib.ztab_metric_roc_auc(_ptr_f32(yt), _ptr_f32(ys), yt.shape[0]))


def average_precision_score(y_true, y_score) -> float:
    yt = _as_f32(np.asarray(y_true).ravel())
    ys = _as_f32(np.asarray(y_score).ravel())
    if yt.shape[0] != ys.shape[0]:
        raise ValueError("y_true and y_score must have the same length")
    return float(_lib.ztab_metric_pr_auc(_ptr_f32(yt), _ptr_f32(ys), yt.shape[0]))


def f1_score(y_true, y_pred, n_classes: int | None = None) -> float:
    yt = _as_f32(np.asarray(y_true).ravel())
    yp = _as_f32(np.asarray(y_pred).ravel())
    if yt.shape[0] != yp.shape[0]:
        raise ValueError("y_true and y_pred must have the same length")
    if n_classes is None:
        mx = int(max(float(yt.max()), float(yp.max()))) if yt.size > 0 else 1
        n_classes = max(2, mx + 1)
    return float(_lib.ztab_metric_f1(_ptr_f32(yt), _ptr_f32(yp), yt.shape[0], int(n_classes)))


def r2_score(y_true, y_pred) -> float:
    yt = _as_f32(np.asarray(y_true).ravel())
    yp = _as_f32(np.asarray(y_pred).ravel())
    if yt.shape[0] != yp.shape[0]:
        raise ValueError("y_true and y_pred must have the same length")
    return float(_lib.ztab_metric_r2(_ptr_f32(yt), _ptr_f32(yp), yt.shape[0]))


def log_loss(y_true, y_prob, n_classes: int | None = None) -> float:
    yt = _as_f32(np.asarray(y_true).ravel())
    yp_arr = np.asarray(y_prob)
    if n_classes is None:
        if yp_arr.ndim == 2 and yp_arr.shape[1] > 1:
            n_classes = yp_arr.shape[1]
        else:
            mx = int(float(yt.max())) if yt.size > 0 else 1
            n_classes = max(2, mx + 1)
    if (yp_arr.ndim == 1 or (yp_arr.ndim == 2 and yp_arr.shape[1] == 1)) and n_classes == 2:
        p = np.clip(yp_arr.ravel(), 0.0, 1.0)
        yp_arr = np.stack([1.0 - p, p], axis=1)
    elif yp_arr.ndim == 2 and yp_arr.shape[1] == 1:
        yp_arr = yp_arr.ravel()
    yp = _as_f32(yp_arr.ravel())
    return float(_lib.ztab_metric_log_loss(_ptr_f32(yt), _ptr_f32(yp), yt.shape[0], int(n_classes)))
