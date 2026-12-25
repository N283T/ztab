"""Low-level CFFI bindings to libztab (pure-Zig ABI v1)."""

from __future__ import annotations

import atexit
import os
import sys
from pathlib import Path

import cffi
import numpy as np

ABI_VERSION = 1

_CDEF = """
const char* ztab_version(void);
int ztab_abi_version(void);
const char* ztab_last_error(void);

typedef struct EngineHandle EngineHandle;
typedef struct FmHandle FmHandle;
typedef struct ClassicHandle ClassicHandle;
typedef struct DfHandle DfHandle;

typedef struct {
    size_t n_estimators;
    size_t max_depth;
    size_t num_leaves;
    size_t min_data_in_leaf;
    double learning_rate;
    double lambda_l2;
    double alpha;
    double l1_ratio;
    double gamma;
    double epsilon;
    size_t k;
    size_t epochs;
    size_t hidden_dim;
    uint64_t seed;
    size_t threads;
    int metric_kind;
    int kernel_kind;
    int weights_kind;
} ClassicConfig;

EngineHandle* ztab_engine_create(int device_mode, size_t threads, int precision);
void ztab_engine_destroy(EngineHandle* handle);
const char* ztab_engine_device_name(EngineHandle* handle);

FmHandle* ztab_fm_load(EngineHandle* eng, int model_kind, int task_kind, const char* weights_path);
void ztab_fm_destroy(FmHandle* handle);
int ztab_fm_predict(
    FmHandle* handle,
    const float* x_train,
    const float* y_train,
    const float* x_test,
    size_t n_train,
    size_t n_test,
    size_t n_features,
    size_t ensemble,
    uint64_t seed,
    float temperature,
    float* out_preds,
    size_t out_cap,
    size_t* out_dim
);

ClassicHandle* ztab_classic_fit(
    int model_kind,
    int task_kind,
    const float* x,
    const float* y,
    size_t n_train,
    size_t n_features,
    size_t n_classes,
    const ClassicConfig* cfg
);
void ztab_classic_destroy(ClassicHandle* handle);
int ztab_classic_predict_proba(
    ClassicHandle* handle,
    const float* x,
    size_t n_test,
    size_t n_features,
    float* out,
    size_t* out_dim
);
int ztab_classic_predict(
    ClassicHandle* handle,
    const float* x,
    size_t n_test,
    size_t n_features,
    float* out_preds
);

int ztab_pca_fit_transform(
    const float* x,
    size_t n_rows,
    size_t n_cols,
    size_t n_comp,
    double* out_proj,
    double* out_components,
    double* out_evr
);
int ztab_kmeans_fit_predict(
    const float* x,
    size_t n_rows,
    size_t n_cols,
    size_t k,
    size_t n_init,
    size_t max_iter,
    uint64_t seed,
    size_t threads,
    int32_t* out_labels,
    float* out_centers,
    double* out_inertia
);
int ztab_dbscan_fit_predict(
    const float* x,
    size_t n_rows,
    size_t n_cols,
    double eps,
    size_t min_samples,
    size_t threads,
    int32_t* out_labels
);
int ztab_scaler_fit_transform(
    int kind,
    const float* x_tr,
    size_t n_train,
    const float* x_te,
    size_t n_test,
    size_t n_cols,
    size_t param_i,
    float param_f,
    float* out_tr,
    float* out_te
);

double ztab_metric_roc_auc(const float* y_true, const float* scores, size_t n);
double ztab_metric_pr_auc(const float* y_true, const float* scores, size_t n);
double ztab_metric_r2(const float* y_true, const float* y_pred, size_t n);
double ztab_metric_f1(const float* y_true, const float* y_pred, size_t n, size_t n_classes);
double ztab_metric_log_loss(const float* y_true, const float* probs, size_t n, size_t n_classes);

DfHandle* ztab_df_read(const char* path);
void ztab_df_destroy(DfHandle* handle);
int ztab_df_write_csv(DfHandle* handle, const char* path);
int ztab_df_write_parquet(DfHandle* handle, const char* path);
void ztab_df_shape(DfHandle* handle, size_t* out_rows, size_t* out_cols);
const char* ztab_df_col_name(DfHandle* handle, size_t col_idx);
int ztab_df_col_dtype(DfHandle* handle, size_t col_idx);
int ztab_df_col_f64(DfHandle* handle, size_t col_idx, double* out_vals, uint8_t* out_nulls);
DfHandle* ztab_df_filter_f64(DfHandle* handle, const char* col_name, int op, double val);
DfHandle* ztab_df_sort(DfHandle* handle, const char* col_name, int descending);
DfHandle* ztab_df_groupby(DfHandle* handle, const char* key_col, const char* val_col, int agg_op);
DfHandle* ztab_df_join(DfHandle* left, DfHandle* right, const char* lkey, const char* rkey, int how);
DfHandle* ztab_df_describe(DfHandle* handle);
int ztab_df_to_dense_f32(
    DfHandle* handle,
    const char* target_col,
    int is_cls,
    float* out_x,
    float* out_y,
    size_t* out_n_feat
);
size_t ztab_df_format(DfHandle* handle, size_t max_rows, char* buf, size_t cap);
"""


def _find_library() -> Path:
    env = os.environ.get("ZTAB_LIB_PATH")
    if env:
        p = Path(env)
        if p.exists():
            return p
        raise FileNotFoundError(f"ZTAB_LIB_PATH does not exist: {p}")

    lib_name = "libztab.dylib" if sys.platform == "darwin" else "libztab.so"
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / lib_name,
        pkg_dir.parent.parent / "zig-out" / "lib" / lib_name,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not find {lib_name} in {[str(c) for c in candidates]}. "
        "Run `zig build -Doptimize=ReleaseFast` or set ZTAB_LIB_PATH."
    )


_ffi = cffi.FFI()
_ffi.cdef(_CDEF)
_lib_path = _find_library()
_lib = _ffi.dlopen(str(_lib_path))

_got_abi = int(_lib.ztab_abi_version())
if _got_abi != ABI_VERSION:
    raise RuntimeError(f"ztab ABI mismatch: expected {ABI_VERSION}, got {_got_abi} from {_lib_path}")

_ENGINE_CACHE: dict[tuple[int, int, int], object] = {}
_FM_CACHE: dict[tuple[int, int, int, int, int, str | None], object] = {}

_DEVICE_MAP = {"auto": 0, "metal": 1, "cpu": 2, "cuda": 3}
_PRECISION_MAP = {"f32": 0, "fp32": 0, "f16": 1, "fp16": 1, "bf16": 2, "q8": 3}


def _last_error() -> str:
    s = _lib.ztab_last_error()
    return _ffi.string(s).decode("utf-8", errors="replace") if s != _ffi.NULL else ""


def _check_rc(rc: int, ctx: str = "ztab call") -> None:
    if rc != 0:
        raise RuntimeError(f"{ctx} failed (rc={rc}): {_last_error()}")


def _as_f32(arr) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float32)


def _as_f32_2d(arr) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {a.shape}")
    return a


def _ptr_f32(arr: np.ndarray):
    return _ffi.cast("const float*", arr.ctypes.data)


def _ptr_f32_mut(arr: np.ndarray):
    return _ffi.cast("float*", arr.ctypes.data)


def get_version() -> str:
    return _ffi.string(_lib.ztab_version()).decode("utf-8")


def get_engine(device: str = "auto", precision: str = "f16", threads: int = 0):
    dm = _DEVICE_MAP[device.lower()]
    pm = _PRECISION_MAP[precision.lower()]
    key = (dm, pm, int(threads))
    eng = _ENGINE_CACHE.get(key)
    if eng is None:
        eng = _lib.ztab_engine_create(dm, int(threads), pm)
        if eng == _ffi.NULL:
            raise RuntimeError(f"ztab_engine_create failed: {_last_error()}")
        _ENGINE_CACHE[key] = eng
    return eng


def engine_device_name(device: str = "auto", precision: str = "f16", threads: int = 0) -> str:
    eng = get_engine(device, precision, threads)
    s = _lib.ztab_engine_device_name(eng)
    return _ffi.string(s).decode("utf-8") if s != _ffi.NULL else "unknown"


def get_fm_handle(
    model_kind: int,
    task_kind: int,
    device: str = "auto",
    precision: str = "f16",
    threads: int = 0,
    weights_path: str | None = None,
):
    dm = _DEVICE_MAP[device.lower()]
    pm = _PRECISION_MAP[precision.lower()]
    key = (model_kind, task_kind, dm, pm, int(threads), weights_path)
    fm = _FM_CACHE.get(key)
    if fm is None:
        eng = get_engine(device, precision, threads)
        wp = weights_path.encode("utf-8") if weights_path is not None else _ffi.NULL
        fm = _lib.ztab_fm_load(eng, model_kind, task_kind, wp)
        if fm == _ffi.NULL:
            raise RuntimeError(f"ztab_fm_load failed: {_last_error()}")
        _FM_CACHE[key] = fm
    return fm


def _cleanup_caches() -> None:
    for fm in list(_FM_CACHE.values()):
        try:
            _lib.ztab_fm_destroy(fm)
        except Exception:
            pass
    _FM_CACHE.clear()
    for eng in list(_ENGINE_CACHE.values()):
        try:
            _lib.ztab_engine_destroy(eng)
        except Exception:
            pass
    _ENGINE_CACHE.clear()


atexit.register(_cleanup_caches)
