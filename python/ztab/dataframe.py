"""Pure-Zig columnar DataFrame wrapper (CSV, Parquet, Arrow IPC/Feather, NPY/NPZ)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ._ffi import _check_rc, _ffi, _last_error, _lib

_DTYPE_NAMES = {0: "f64", 1: "i64", 2: "bool", 3: "str"}
_FILTER_OPS = {"==": 0, "eq": 0, "!=": 1, "ne": 1, "<": 2, "lt": 2, "<=": 3, "le": 3, ">": 4, "gt": 4, ">=": 5, "ge": 5, "is_null": 6, "not_null": 7}
_AGG_OPS = {"count": 0, "sum": 1, "mean": 2, "min": 3, "max": 4, "std": 5}


class DataFrame:
    def __init__(self, handle) -> None:
        if handle == _ffi.NULL:
            raise RuntimeError(f"Null DataFrame handle: {_last_error()}")
        self._handle = handle

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h is not None and h != _ffi.NULL:
            try:
                _lib.ztab_df_destroy(h)
            except Exception:
                pass
            self._handle = _ffi.NULL

    @classmethod
    def read(cls, path: str | os.PathLike[str]) -> DataFrame:
        p = os.fspath(path).encode("utf-8")
        h = _lib.ztab_df_read(p)
        if h == _ffi.NULL:
            raise RuntimeError(f"Failed to read {path}: {_last_error()}")
        return cls(h)

    @classmethod
    def read_csv(cls, path: str | os.PathLike[str]) -> DataFrame:
        return cls.read(path)

    @classmethod
    def read_parquet(cls, path: str | os.PathLike[str]) -> DataFrame:
        return cls.read(path)

    @classmethod
    def read_arrow(cls, path: str | os.PathLike[str]) -> DataFrame:
        return cls.read(path)

    @classmethod
    def read_npy(cls, path: str | os.PathLike[str]) -> DataFrame:
        return cls.read(path)

    def to_csv(self, path: str | os.PathLike[str]) -> None:
        rc = _lib.ztab_df_write_csv(self._handle, os.fspath(path).encode("utf-8"))
        _check_rc(rc, f"write_csv({path})")

    def to_parquet(self, path: str | os.PathLike[str]) -> None:
        rc = _lib.ztab_df_write_parquet(self._handle, os.fspath(path).encode("utf-8"))
        _check_rc(rc, f"write_parquet({path})")

    @property
    def shape(self) -> tuple[int, int]:
        r = _ffi.new("size_t*")
        c = _ffi.new("size_t*")
        _lib.ztab_df_shape(self._handle, r, c)
        return (int(r[0]), int(c[0]))

    @property
    def columns(self) -> list[str]:
        _, ncols = self.shape
        out = []
        for i in range(ncols):
            s = _lib.ztab_df_col_name(self._handle, i)
            out.append(_ffi.string(s).decode("utf-8") if s != _ffi.NULL else f"col_{i}")
        return out

    @property
    def dtypes(self) -> dict[str, str]:
        cols = self.columns
        return {name: _DTYPE_NAMES.get(int(_lib.ztab_df_col_dtype(self._handle, i)), "unknown") for i, name in enumerate(cols)}

    def column_numpy(self, col: str | int) -> np.ndarray:
        cols = self.columns
        idx = col if isinstance(col, int) else cols.index(col)
        nrows, _ = self.shape
        vals = np.empty(nrows, dtype=np.float64)
        nulls = np.empty(nrows, dtype=np.uint8)
        rc = _lib.ztab_df_col_f64(
            self._handle,
            idx,
            _ffi.cast("double*", vals.ctypes.data),
            _ffi.cast("uint8_t*", nulls.ctypes.data),
        )
        _check_rc(rc, "ztab_df_col_f64")
        if nulls.any():
            vals = vals.copy()
            vals[nulls != 0] = np.nan
        return vals

    def __getitem__(self, col: str) -> np.ndarray:
        return self.column_numpy(col)

    def to_numpy(self, target: str | None = None, is_classification: bool = False):
        nrows, ncols = self.shape
        n_feat = ncols - 1 if (target is not None and target in self.columns) else ncols
        x = np.empty((nrows, n_feat), dtype=np.float32)
        y = np.empty(nrows, dtype=np.float32) if (target is not None and target in self.columns) else None
        out_nf = _ffi.new("size_t*")
        tc = target.encode("utf-8") if target is not None else _ffi.NULL
        rc = _lib.ztab_df_to_dense_f32(
            self._handle,
            tc,
            1 if is_classification else 0,
            _ffi.cast("float*", x.ctypes.data),
            _ffi.cast("float*", y.ctypes.data) if y is not None else _ffi.NULL,
            out_nf,
        )
        _check_rc(rc, "ztab_df_to_dense_f32")
        if y is not None:
            return x, y
        return x

    def filter(self, col: str, op: str, value: float = 0.0) -> DataFrame:
        if op not in _FILTER_OPS:
            raise ValueError(f"Unsupported filter op {op!r}; choose from {sorted(_FILTER_OPS)}")
        h = _lib.ztab_df_filter_f64(self._handle, col.encode("utf-8"), _FILTER_OPS[op], float(value))
        if h == _ffi.NULL:
            raise RuntimeError(f"filter failed: {_last_error()}")
        return DataFrame(h)

    def sort(self, col: str, descending: bool = False) -> DataFrame:
        h = _lib.ztab_df_sort(self._handle, col.encode("utf-8"), 1 if descending else 0)
        if h == _ffi.NULL:
            raise RuntimeError(f"sort failed: {_last_error()}")
        return DataFrame(h)

    def groupby(self, key_col: str, val_col: str, agg: str = "mean") -> DataFrame:
        if agg not in _AGG_OPS:
            raise ValueError(f"Unsupported agg {agg!r}; choose from {sorted(_AGG_OPS)}")
        h = _lib.ztab_df_groupby(
            self._handle,
            key_col.encode("utf-8"),
            val_col.encode("utf-8"),
            _AGG_OPS[agg],
        )
        if h == _ffi.NULL:
            raise RuntimeError(f"groupby failed: {_last_error()}")
        return DataFrame(h)

    def join(self, other: DataFrame, left_on: str, right_on: str | None = None, how: str = "inner") -> DataFrame:
        rkey = right_on if right_on is not None else left_on
        how_i = 1 if how == "left" else 0
        h = _lib.ztab_df_join(self._handle, other._handle, left_on.encode("utf-8"), rkey.encode("utf-8"), how_i)
        if h == _ffi.NULL:
            raise RuntimeError(f"join failed: {_last_error()}")
        return DataFrame(h)

    def describe(self) -> DataFrame:
        h = _lib.ztab_df_describe(self._handle)
        if h == _ffi.NULL:
            raise RuntimeError(f"describe failed: {_last_error()}")
        return DataFrame(h)

    def format(self, max_rows: int = 10) -> str:
        cap = 65536
        buf = _ffi.new("char[]", cap)
        n = int(_lib.ztab_df_format(self._handle, max_rows, buf, cap))
        return _ffi.string(buf, n).decode("utf-8", errors="replace")

    def __repr__(self) -> str:
        return self.format(10)


def read_csv(path: str | os.PathLike[str] | Path) -> DataFrame:
    return DataFrame.read_csv(path)


def read_parquet(path: str | os.PathLike[str] | Path) -> DataFrame:
    return DataFrame.read_parquet(path)


def read_arrow(path: str | os.PathLike[str] | Path) -> DataFrame:
    return DataFrame.read_arrow(path)


def read_npy(path: str | os.PathLike[str] | Path) -> DataFrame:
    return DataFrame.read_npy(path)
