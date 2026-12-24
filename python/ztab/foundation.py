"""Persistent Metal-GPU tabular foundation models (scikit-learn compatible)."""

from __future__ import annotations

import numpy as np

from ._ffi import _as_f32, _as_f32_2d, _check_rc, _ffi, _lib, _ptr_f32, _ptr_f32_mut, get_fm_handle

try:
    from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
except ImportError:  # pragma: no cover - optional sklearn dependency
    class BaseEstimator:
        def get_params(self, deep: bool = True):
            return {k: v for k, v in self.__dict__.items() if not k.endswith("_") and not k.startswith("_")}

        def set_params(self, **params):
            for k, v in params.items():
                setattr(self, k, v)
            return self

    class ClassifierMixin:
        pass

    class RegressorMixin:
        pass


_FM_TABICL = 0
_FM_TABPFN = 1
_FM_TABPFN_V26 = 2
_FM_KUMO_SMALL = 3
_FM_KUMO_LARGE = 4
_FM_CAUSILO = 5
_FM_NANOTABICL = 6


class _BaseFoundationModel(BaseEstimator):
    _model_kind: int = -1
    _is_clf: bool = True

    def __init__(
        self,
        device: str = "auto",
        precision: str = "f16",
        threads: int = 0,
        ensemble: int = 1,
        temperature: float = 0.9,
        seed: int = 42,
        weights_path: str | None = None,
    ) -> None:
        self.device = device
        self.precision = precision
        self.threads = threads
        self.ensemble = ensemble
        self.temperature = temperature
        self.seed = seed
        self.weights_path = weights_path

    def _ensure_loaded(self):
        return get_fm_handle(
            self._model_kind,
            0 if self._is_clf else 1,
            device=self.device,
            precision=self.precision,
            threads=self.threads,
            weights_path=self.weights_path,
        )

    def _run_predict(self, X) -> tuple[np.ndarray, int]:
        x_te = _as_f32_2d(X)
        n_te, n_feat = x_te.shape
        if n_feat != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {n_feat}")
        fm = self._ensure_loaded()
        n_tr = self._x_tr.shape[0]
        max_out = max(len(self.classes_) if self._is_clf else 1, 16)
        out_buf = np.empty(n_te * max_out, dtype=np.float32)
        out_dim_ptr = _ffi.new("size_t*")
        rc = _lib.ztab_fm_predict(
            fm,
            _ptr_f32(self._x_tr),
            _ptr_f32(self._y_tr),
            _ptr_f32(x_te),
            n_tr,
            n_te,
            n_feat,
            int(self.ensemble),
            int(self.seed),
            float(self.temperature),
            _ptr_f32_mut(out_buf),
            out_buf.size,
            out_dim_ptr,
        )
        _check_rc(rc, "ztab_fm_predict")
        od = int(out_dim_ptr[0])
        return out_buf[: n_te * od].reshape(n_te, od).copy(), od


class _FoundationClassifier(_BaseFoundationModel, ClassifierMixin):
    _is_clf = True

    def fit(self, X, y):
        x_tr = _as_f32_2d(X)
        y_arr = np.asarray(y).ravel()
        classes, inv = np.unique(y_arr, return_inverse=True)
        self.classes_ = classes
        self.n_features_in_ = x_tr.shape[1]
        self._x_tr = x_tr
        self._y_tr = _as_f32(inv)
        # Warm-load weights once into resident Metal GPU handle
        self._ensure_loaded()
        return self

    def predict_proba(self, X) -> np.ndarray:
        raw, od = self._run_predict(X)
        if od == 1:
            p1 = np.clip(raw[:, 0], 0.0, 1.0)
            return np.stack([1.0 - p1, p1], axis=1)
        return raw[:, : len(self.classes_)]

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]


class _FoundationRegressor(_BaseFoundationModel, RegressorMixin):
    _is_clf = False

    def fit(self, X, y):
        x_tr = _as_f32_2d(X)
        self.n_features_in_ = x_tr.shape[1]
        self._x_tr = x_tr
        self._y_tr = _as_f32(np.asarray(y).ravel())
        self._ensure_loaded()
        return self

    def predict(self, X) -> np.ndarray:
        raw, _ = self._run_predict(X)
        return raw[:, 0]


class TabICLClassifier(_FoundationClassifier):
    _model_kind = _FM_TABICL


class TabICLRegressor(_FoundationRegressor):
    _model_kind = _FM_TABICL


class NanoTabICLClassifier(_FoundationClassifier):
    _model_kind = _FM_NANOTABICL


class NanoTabICLRegressor(_FoundationRegressor):
    _model_kind = _FM_NANOTABICL


class TabPFNClassifier(_FoundationClassifier):
    """TabPFN v3.5 classifier (resident on Metal GPU)."""
    _model_kind = _FM_TABPFN


class TabPFNRegressor(_FoundationRegressor):
    """TabPFN v3.5 regressor (resident on Metal GPU)."""
    _model_kind = _FM_TABPFN


class TabPFNV26Classifier(_FoundationClassifier):
    """TabPFN v2.6 classifier (resident on Metal GPU)."""
    _model_kind = _FM_TABPFN_V26


class TabPFNV26Regressor(_FoundationRegressor):
    """TabPFN v2.6 regressor (resident on Metal GPU)."""
    _model_kind = _FM_TABPFN_V26


class KumoClassifier(_FoundationClassifier):
    _model_kind = _FM_KUMO_SMALL

    def __init__(
        self,
        variant: str = "small",
        device: str = "auto",
        precision: str = "f16",
        threads: int = 0,
        ensemble: int = 1,
        temperature: float = 0.9,
        seed: int = 42,
        weights_path: str | None = None,
    ) -> None:
        self.variant = variant
        super().__init__(
            device=device,
            precision=precision,
            threads=threads,
            ensemble=ensemble,
            temperature=temperature,
            seed=seed,
            weights_path=weights_path,
        )

    def _ensure_loaded(self):
        kind = _FM_KUMO_LARGE if self.variant == "large" else _FM_KUMO_SMALL
        return get_fm_handle(
            kind,
            0,
            device=self.device,
            precision=self.precision,
            threads=self.threads,
            weights_path=self.weights_path,
        )


class KumoRegressor(_FoundationRegressor):
    _model_kind = _FM_KUMO_SMALL

    def __init__(
        self,
        variant: str = "small",
        device: str = "auto",
        precision: str = "f16",
        threads: int = 0,
        ensemble: int = 1,
        temperature: float = 0.9,
        seed: int = 42,
        weights_path: str | None = None,
    ) -> None:
        self.variant = variant
        super().__init__(
            device=device,
            precision=precision,
            threads=threads,
            ensemble=ensemble,
            temperature=temperature,
            seed=seed,
            weights_path=weights_path,
        )

    def _ensure_loaded(self):
        kind = _FM_KUMO_LARGE if self.variant == "large" else _FM_KUMO_SMALL
        return get_fm_handle(
            kind,
            1,
            device=self.device,
            precision=self.precision,
            threads=self.threads,
            weights_path=self.weights_path,
        )


class CausiloClassifier(_FoundationClassifier):
    _model_kind = _FM_CAUSILO


class CausiloRegressor(_FoundationRegressor):
    _model_kind = _FM_CAUSILO
