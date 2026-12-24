"""Pure-Zig classic ML, unsupervised learning, and preprocessing (scikit-learn compatible)."""

from __future__ import annotations

import numpy as np

from ._ffi import _as_f32, _as_f32_2d, _check_rc, _ffi, _last_error, _lib, _ptr_f32, _ptr_f32_mut

try:
    from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
except ImportError:  # pragma: no cover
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

    class TransformerMixin:
        def fit_transform(self, X, y=None, **fit_params):
            return self.fit(X, y, **fit_params).transform(X)


_CLASSIC_LGBM = 0
_CLASSIC_XGB = 1
_CLASSIC_CATBOOST = 2
_CLASSIC_RF = 3
_CLASSIC_ET = 4
_CLASSIC_RIDGE = 5
_CLASSIC_LOGREG = 6
_CLASSIC_MLP = 7
_CLASSIC_LASSO = 8
_CLASSIC_ELASTICNET = 9
_CLASSIC_NB = 10
_CLASSIC_KNN = 11
_CLASSIC_SVC = 12
_CLASSIC_SVR = 13


def _make_cfg(**kwargs):
    cfg = _ffi.new("ClassicConfig*")
    cfg.n_estimators = int(kwargs.get("n_estimators", 100))
    cfg.max_depth = int(kwargs.get("max_depth", 6))
    cfg.num_leaves = int(kwargs.get("num_leaves", 31))
    cfg.min_data_in_leaf = int(kwargs.get("min_data_in_leaf", 20))
    cfg.learning_rate = float(kwargs.get("learning_rate", 0.1))
    cfg.lambda_l2 = float(kwargs.get("lambda_l2", 1.0))
    cfg.alpha = float(kwargs.get("alpha", 1.0))
    cfg.l1_ratio = float(kwargs.get("l1_ratio", 0.5))
    cfg.gamma = float(kwargs.get("gamma", 0.0))
    cfg.epsilon = float(kwargs.get("epsilon", 0.1))
    cfg.k = int(kwargs.get("k", 5))
    cfg.epochs = int(kwargs.get("epochs", 100))
    cfg.hidden_dim = int(kwargs.get("hidden_dim", 128))
    cfg.seed = int(kwargs.get("seed", 42))
    cfg.threads = int(kwargs.get("threads", 0))
    metric = kwargs.get("metric", "euclidean")
    cfg.metric_kind = 1 if metric == "manhattan" else 0
    kernel = kwargs.get("kernel", "rbf")
    cfg.kernel_kind = 0 if kernel == "linear" else 1
    weights = kwargs.get("weights", "uniform")
    cfg.weights_kind = 1 if weights == "distance" else 0
    return cfg


class _ClassicBase(BaseEstimator):
    _kind: int = -1
    _is_clf: bool = False

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h is not None and h != _ffi.NULL:
            try:
                _lib.ztab_classic_destroy(h)
            except Exception:
                pass
            self._handle = _ffi.NULL

    def _cfg(self):
        return _make_cfg(**self.get_params())

    def _fit_handle(self, X, y, n_classes: int):
        old = getattr(self, "_handle", None)
        if old is not None and old != _ffi.NULL:
            _lib.ztab_classic_destroy(old)
            self._handle = _ffi.NULL
        x_tr = _as_f32_2d(X)
        y_tr = _as_f32(y)
        self.n_features_in_ = x_tr.shape[1]
        h = _lib.ztab_classic_fit(
            self._kind,
            0 if self._is_clf else 1,
            _ptr_f32(x_tr),
            _ptr_f32(y_tr),
            x_tr.shape[0],
            x_tr.shape[1],
            int(n_classes),
            self._cfg(),
        )
        if h == _ffi.NULL:
            raise RuntimeError(f"ztab_classic_fit failed: {_last_error()}")
        self._handle = h


class _ClassicClassifier(_ClassicBase, ClassifierMixin):
    _is_clf = True

    def fit(self, X, y):
        y_arr = np.asarray(y).ravel()
        classes, inv = np.unique(y_arr, return_inverse=True)
        self.classes_ = classes
        self._fit_handle(X, inv, len(classes))
        return self

    def predict_proba(self, X) -> np.ndarray:
        x_te = _as_f32_2d(X)
        n_te, nf = x_te.shape
        nc = len(self.classes_)
        out = np.empty(n_te * max(nc, 2), dtype=np.float32)
        od_ptr = _ffi.new("size_t*")
        rc = _lib.ztab_classic_predict_proba(self._handle, _ptr_f32(x_te), n_te, nf, _ptr_f32_mut(out), od_ptr)
        _check_rc(rc, "ztab_classic_predict_proba")
        od = int(od_ptr[0])
        mat = out[: n_te * od].reshape(n_te, od)
        if od == 1:
            p1 = np.clip(mat[:, 0], 0.0, 1.0)
            return np.stack([1.0 - p1, p1], axis=1)
        return mat[:, :nc].copy()

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class _ClassicRegressor(_ClassicBase, RegressorMixin):
    _is_clf = False

    def fit(self, X, y):
        self._fit_handle(X, np.asarray(y).ravel(), 1)
        return self

    def predict(self, X) -> np.ndarray:
        x_te = _as_f32_2d(X)
        n_te, nf = x_te.shape
        out = np.empty(n_te, dtype=np.float32)
        rc = _lib.ztab_classic_predict(self._handle, _ptr_f32(x_te), n_te, nf, _ptr_f32_mut(out))
        _check_rc(rc, "ztab_classic_predict")
        return out


class _GBDTBase:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=6, num_leaves=31, min_data_in_leaf=20, lambda_l2=1.0, seed=42, threads=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.min_data_in_leaf = min_data_in_leaf
        self.lambda_l2 = lambda_l2
        self.seed = seed
        self.threads = threads


class LGBMClassifier(_GBDTBase, _ClassicClassifier):
    _kind = _CLASSIC_LGBM


class LGBMRegressor(_GBDTBase, _ClassicRegressor):
    _kind = _CLASSIC_LGBM


class XGBClassifier(_GBDTBase, _ClassicClassifier):
    _kind = _CLASSIC_XGB


class XGBRegressor(_GBDTBase, _ClassicRegressor):
    _kind = _CLASSIC_XGB


class CatBoostClassifier(_GBDTBase, _ClassicClassifier):
    _kind = _CLASSIC_CATBOOST


class CatBoostRegressor(_GBDTBase, _ClassicRegressor):
    _kind = _CLASSIC_CATBOOST


class _ForestBase:
    def __init__(self, n_estimators=100, max_depth=16, seed=42, threads=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.seed = seed
        self.threads = threads


class RandomForestClassifier(_ForestBase, _ClassicClassifier):
    _kind = _CLASSIC_RF


class RandomForestRegressor(_ForestBase, _ClassicRegressor):
    _kind = _CLASSIC_RF


class ExtraTreesClassifier(_ForestBase, _ClassicClassifier):
    _kind = _CLASSIC_ET


class ExtraTreesRegressor(_ForestBase, _ClassicRegressor):
    _kind = _CLASSIC_ET


class Ridge(_ClassicRegressor):
    _kind = _CLASSIC_RIDGE

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha


class LogisticRegression(_ClassicClassifier):
    _kind = _CLASSIC_LOGREG

    def __init__(self, alpha: float = 1.0, max_iter: int = 500):
        self.alpha = alpha
        self.max_iter = max_iter


class Lasso(_ClassicRegressor):
    _kind = _CLASSIC_LASSO

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.l1_ratio = 1.0


class ElasticNet(_ClassicRegressor):
    _kind = _CLASSIC_ELASTICNET

    def __init__(self, alpha: float = 1.0, l1_ratio: float = 0.5):
        self.alpha = alpha
        self.l1_ratio = l1_ratio


class GaussianNB(_ClassicClassifier):
    _kind = _CLASSIC_NB


class _KnnBase:
    def __init__(self, n_neighbors: int = 5, metric: str = "euclidean", weights: str = "uniform", threads: int = 0):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.threads = threads

    def _cfg(self):
        p = self.get_params()
        p["k"] = self.n_neighbors
        return _make_cfg(**p)


class KNeighborsClassifier(_KnnBase, _ClassicClassifier):
    _kind = _CLASSIC_KNN


class KNeighborsRegressor(_KnnBase, _ClassicRegressor):
    _kind = _CLASSIC_KNN


class _SvmBase:
    def __init__(self, C: float = 1.0, kernel: str = "rbf", gamma: float = 0.0, epsilon: float = 0.1, seed: int = 42):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.epsilon = epsilon
        self.seed = seed

    def _cfg(self):
        p = self.get_params()
        p["alpha"] = self.C
        return _make_cfg(**p)


class SVC(_SvmBase, _ClassicClassifier):
    _kind = _CLASSIC_SVC


class SVR(_SvmBase, _ClassicRegressor):
    _kind = _CLASSIC_SVR


class _MlpBase:
    def __init__(self, hidden_dim: int = 128, epochs: int = 100, learning_rate: float = 3e-3, seed: int = 42, threads: int = 0):
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.seed = seed
        self.threads = threads


class MLPClassifier(_MlpBase, _ClassicClassifier):
    _kind = _CLASSIC_MLP


class MLPRegressor(_MlpBase, _ClassicRegressor):
    _kind = _CLASSIC_MLP


# ============================================================================
# Unsupervised Models
# ============================================================================

class PCA(BaseEstimator, TransformerMixin):
    def __init__(self, n_components: int = 2):
        self.n_components = n_components

    def fit_transform(self, X, y=None) -> np.ndarray:
        x_in = _as_f32_2d(X)
        n_rows, n_cols = x_in.shape
        k = min(int(self.n_components), n_rows, n_cols)
        proj = np.empty((n_rows, k), dtype=np.float64)
        comps = np.empty((k, n_cols), dtype=np.float64)
        evr = np.empty(k, dtype=np.float64)
        rc = _lib.ztab_pca_fit_transform(
            _ptr_f32(x_in),
            n_rows,
            n_cols,
            k,
            _ffi.cast("double*", proj.ctypes.data),
            _ffi.cast("double*", comps.ctypes.data),
            _ffi.cast("double*", evr.ctypes.data),
        )
        _check_rc(rc, "ztab_pca_fit_transform")
        self.components_ = comps
        self.explained_variance_ratio_ = evr
        self.mean_ = x_in.astype(np.float64).mean(axis=0)
        return proj

    def fit(self, X, y=None):
        self.fit_transform(X)
        return self

    def transform(self, X) -> np.ndarray:
        x_in = np.asarray(X, dtype=np.float64)
        return (x_in - self.mean_) @ self.components_.T


class KMeans(BaseEstimator):
    def __init__(self, n_clusters: int = 8, n_init: int = 10, max_iter: int = 300, random_state: int = 42, threads: int = 0):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.threads = threads

    def fit_predict(self, X, y=None) -> np.ndarray:
        x_in = _as_f32_2d(X)
        n_rows, n_cols = x_in.shape
        k = min(int(self.n_clusters), n_rows)
        labels = np.empty(n_rows, dtype=np.int32)
        centers = np.empty((k, n_cols), dtype=np.float32)
        inertia = _ffi.new("double*")
        rc = _lib.ztab_kmeans_fit_predict(
            _ptr_f32(x_in),
            n_rows,
            n_cols,
            k,
            int(self.n_init),
            int(self.max_iter),
            int(self.random_state),
            int(self.threads),
            _ffi.cast("int32_t*", labels.ctypes.data),
            _ptr_f32_mut(centers),
            inertia,
        )
        _check_rc(rc, "ztab_kmeans_fit_predict")
        self.labels_ = labels
        self.cluster_centers_ = centers
        self.inertia_ = float(inertia[0])
        return labels

    def fit(self, X, y=None):
        self.fit_predict(X)
        return self

    def predict(self, X) -> np.ndarray:
        x_in = _as_f32_2d(X)
        dists = ((x_in[:, None, :] - self.cluster_centers_[None, :, :]) ** 2).sum(axis=2)
        return np.argmin(dists, axis=1).astype(np.int32)


class DBSCAN(BaseEstimator):
    def __init__(self, eps: float = 0.5, min_samples: int = 5, threads: int = 0):
        self.eps = eps
        self.min_samples = min_samples
        self.threads = threads

    def fit_predict(self, X, y=None) -> np.ndarray:
        x_in = _as_f32_2d(X)
        n_rows, n_cols = x_in.shape
        labels = np.empty(n_rows, dtype=np.int32)
        rc = _lib.ztab_dbscan_fit_predict(
            _ptr_f32(x_in),
            n_rows,
            n_cols,
            float(self.eps),
            int(self.min_samples),
            int(self.threads),
            _ffi.cast("int32_t*", labels.ctypes.data),
        )
        _check_rc(rc, "ztab_dbscan_fit_predict")
        self.labels_ = labels
        return labels

    def fit(self, X, y=None):
        self.fit_predict(X)
        return self


# ============================================================================
# Preprocessing / Scalers
# ============================================================================

class _ScalerBase(BaseEstimator, TransformerMixin):
    _kind: int = -1
    _param_i: int = 0
    _param_f: float = 0.0

    def fit(self, X, y=None):
        self._x_fit = _as_f32_2d(X)
        return self

    def _run(self, x_tr: np.ndarray, x_te: np.ndarray | None):
        out_tr = np.empty_like(x_tr)
        out_te = np.empty_like(x_te) if x_te is not None else None
        rc = _lib.ztab_scaler_fit_transform(
            self._kind,
            _ptr_f32(x_tr),
            x_tr.shape[0],
            _ptr_f32(x_te) if x_te is not None else _ffi.NULL,
            x_te.shape[0] if x_te is not None else 0,
            x_tr.shape[1],
            int(self._param_i),
            float(self._param_f),
            _ptr_f32_mut(out_tr),
            _ptr_f32_mut(out_te) if out_te is not None else _ffi.NULL,
        )
        _check_rc(rc, "ztab_scaler_fit_transform")
        return out_tr, out_te

    def fit_transform(self, X, y=None) -> np.ndarray:
        self._x_fit = _as_f32_2d(X)
        out_tr, _ = self._run(self._x_fit, None)
        return out_tr

    def transform(self, X) -> np.ndarray:
        x_te = _as_f32_2d(X)
        _, out_te = self._run(self._x_fit, x_te)
        return out_te


class StandardScaler(_ScalerBase):
    _kind = 0


class MinMaxScaler(_ScalerBase):
    _kind = 1


class RobustScaler(_ScalerBase):
    _kind = 2


class SimpleImputer(_ScalerBase):
    def __init__(self, strategy: str = "mean", fill_value: float = 0.0):
        self.strategy = strategy
        self.fill_value = fill_value

    def fit(self, X, y=None):
        self._kind = 4 if self.strategy == "median" else 3
        self._param_f = float(self.fill_value)
        return super().fit(X, y)

    def fit_transform(self, X, y=None) -> np.ndarray:
        self._kind = 4 if self.strategy == "median" else 3
        self._param_f = float(self.fill_value)
        return super().fit_transform(X, y)


class QuantileTransformer(_ScalerBase):
    def __init__(self, n_quantiles: int = 1000, output_distribution: str = "uniform"):
        self.n_quantiles = n_quantiles
        self.output_distribution = output_distribution

    def fit(self, X, y=None):
        self._kind = 6 if self.output_distribution == "normal" else 5
        self._param_i = int(self.n_quantiles)
        return super().fit(X, y)

    def fit_transform(self, X, y=None) -> np.ndarray:
        self._kind = 6 if self.output_distribution == "normal" else 5
        self._param_i = int(self.n_quantiles)
        return super().fit_transform(X, y)
