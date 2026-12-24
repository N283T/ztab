# AGENTS.md — ztab

## Project Overview

`ztab` (`v0.2.0`) is a standalone multi-model tabular DataFrame, classic ML, and foundation model engine written in **pure Zig 0.17.1 + native Apple Metal GPU & cross-platform multi-threaded SIMD/AMX CPU** (`--device auto|metal|cpu`), with a versioned C-ABI shared library (`libztab.{dylib,so}`, `ABI_VERSION = 1`) and a `scikit-learn`-compatible Python package (`python/ztab/`):

- **DataFrame (`src/df.zig` + `src/io/`)**: Pure-Zig columnar DataFrame with CSV/TSV, Apache Parquet (Snappy/Gzip/Zstd/LZ4), Arrow IPC/Feather v2, `.npy`/`.npz` I/O, `select`/`drop`/`rename`/`slice`/`head`/`tail`/`filter`/`sortBy`/`groupByAgg`/`join`/`describe`/`formatTable`/`toTable`, plus CLI `--df-info`, `--df-convert`, and auto-format `--train`/`--test`.
- **Classic ML, Unsupervised & Preprocessing (pure Zig)**:
  - `lgbm` — Histogram leaf-wise GBDT trainer, multi-threaded inference, bidirectional official LightGBM `.txt` compatibility.
  - `xgb` — Depth-wise histogram GBDT trainer (L1/L2/gamma, `default_left` NaN routing) + bidirectional official XGBoost 3.x JSON compatibility.
  - `catboost` — Symmetric oblivious decision trees (branchless bitmask inference) + CatBoost-style JSON import/export.
  - `rf`, `et` — Random Forest & ExtraTrees (Gini/MSE, NaN routing, ExtraTrees OOB bootstrap p-value check).
  - `ridge`, `logreg`, `lasso`, `elasticnet` — Exact `f64` Cholesky Ridge, Nesterov accelerated L2 LogReg, and coordinate-descent Lasso/ElasticNet.
  - `nb`, `knn`, `svm` — GaussianNB, parallel SIMD KNN, and Platt-SMO SVC/SVR (linear/RBF, binary/OvR).
  - `mlp` — Trainable Tabular ResNet-MLP (missingness indicators, LayerNorm, SiLU, analytical backprop, AdamW + cosine LR).
  - `pca`, `kmeans`, `dbscan` — Jacobi PCA/TruncatedSVD, parallel SIMD k-means++, and DBSCAN.
  - `metrics` & `preprocess` — ROC-AUC, PR-AUC, F1, LogLoss, R²/RMSE/MAE, KFold/StratifiedKFold (`--cv <K>`), Standard/MinMax/RobustScaler, SimpleImputer, QuantileTransformer, OneHotEncoder, TargetEncoder, PolynomialFeatures.
- **Tabular Foundation Models & Prior (Metal + CPU, FP32/FP16/BF16/Q8)**:
  - `tabicl` / `nanotabicl` — TabICL v2 & NanoTabICLv2 (+ pure-Zig SCM causal-graph synthetic prior generator `--gen-prior`).
  - `tabpfn` — Unified TabPFN v3.5 (835 MB direct `.safetensors`, 160-class + 5000-bucket regression).
  - `tabpfn-v2.6` — Compact TabPFN v2.6 (2D post-RMSNorm `PerFeatureTransformer` + 64 thinking rows).
  - `kumo-small` / `kumo-large` — NVIDIA Kumo-Tabular (`CellEmbedding`, interleaved Col/Row, `LogScale`/`GatedLogScale`, GQA `kv_heads_q=2` on `large`).
  - `causilo` — Nums AI Causilo 1.5 (1.0 GB direct `.safetensors`, ECDF + Fourier, SwiGLU, unit-RMS Q/K, `BoundedQASSMax`, final RowLayer broadcast-before-gather).

## Build & Verification Commands

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
zig fmt --check build.zig build.zig.zon src/
zig build -Dtarget=x86_64-linux-gnu   # verify cross-compile (then rebuild native ReleaseFast!)
PYTHONPATH=python uv run --no-project --with numpy --with cffi --with pytest --with scikit-learn --with pandas --with pyarrow pytest python/tests/test_ztab.py -v -s

# Oracles (via uv)
DYLD_LIBRARY_PATH="$(uv run --with torch python3 -c "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'lib')")" \
  uv run --with torch --with lightgbm --with tabicl --with safetensors --with numpy --with scikit-learn python3 scripts/verify_lgbm_tabicl_oracle.py
uv run --with xgboost --with numpy python3 scripts/verify_xgboost_oracle.py
uv run --with torch --with safetensors --with numpy python3 scripts/verify_nanotabicl_oracle.py
uv run --with torch --with safetensors --with numpy --with scikit-learn --with scipy --with pydantic --with pydantic-settings --with einops --with packaging python3 scripts/verify_tabpfn_oracle.py
uv run --with torch --with safetensors --with numpy --with scikit-learn --with scipy --with pydantic --with pydantic-settings --with einops --with packaging python3 scripts/verify_tabpfn_v26_oracle.py
uv run --with torch --with safetensors --with numpy --with scipy --with pandas --with pyarrow --with huggingface_hub python3 scripts/verify_kumo_oracle.py
uv run --with torch --with safetensors --with numpy --with scikit-learn --with pandas --with psutil python3 scripts/verify_causilo_oracle.py
```

## Module Map

- `src/metal.zig` — Self-contained Apple Metal runtime via `dlopen` + `objc_msgSend` (MSL 3.1 default + optional Metal 4 `compileLibraryOpt` / `pipelineFromLib`, `GPUStartTime`/`GPUEndTime`, `fastMathEnabled = false`) + 64-byte aligned CPU fallback.
- `src/shaders/mpp_gemm.metal` — Metal 4 TensorOps (`mpp::tensor_ops::matmul2d`) Neural Accelerator GEMMs (`64×32` and `64×64` tiles, cooperative tensor in-register bias/GELU/accum epilogue, up to `71.64 TFLOP/s` on M5 Ultra `half×half`) and `BN=64`/`BN=32` FlashAttention-2 (`mpp_sdpa_flash_f16_{out16_}d*`, direct `tS` store to threadgroup memory, aliased `Ps`, register-only `oT[i] *= row_alpha[ids[1]]`), silently falling back to MSL 3.1 on older GPUs (`--no-mpp` to compare).
- `src/shaders/ops.metal` — MSL 3.1 kernels: 9 KiB shared / 2-pass `Cs` GEMM (`gemm_f32_nt`, `gemm_f16_nt`, `gemm_f16_x{16,32}_y{16,32}_nt`, `gemm_bf16_nt`, `gemm_q8_nt`), 1-simdgroup warp norms (`dim <= 256`) & fused residual `add_{rms,layer}_norm{,_warp}{,_f16}`, fused `split_kv_rope_rmsnorm` & `q_rope_rmsnorm_scale`, `split_qkv`, `split_kv`, `swiglu_split_mul_{f32,f16}`, register-only FlashAttention-2 `sdpa_flash_{f32,f16}{,_out16}_d{16,32,64,128}` (`BN=32`, `diag(α)` `simdgroup_multiply`, `O_tile` epilogue, `float4` loads, `Ps` aliased onto `Ss` in FP16), `sdpa_batched_f16out`, FP16 layout kernels (`concat_3d_tokens_f16`, `slice_3d_prefix_f16`), and zero-sync single-CB assembly helpers (`add_col_y_emb`, `col_to_row_cls`, `assemble_tabpfn_v26`, `extract_col_slice`).
- `src/compute.zig` — Unified `Engine` (`auto|metal|cpu`, `f32|f16|bf16|q8`, `--profile`, `--bench-kernels`, `--no-mpp`), shape/dtype-aware MPP GEMM & hybrid SDPA dispatch, `sdpaBatchedActOut`, `actElemSize`, mixed-precision FP16 AMP & layout helpers, `splitKvRopeRmsNorm`, `qRopeRmsNormScale`, persistent thread pool, macOS Accelerate AMX `cblas_sgemm`, Metal-vs-CPU parity unit tests.
- `formal/ZtabFormal.lean` — Zero-dependency Lean 4.36.0 proofs (0 warnings, 0 `sorry`) verifying RMSNorm-weight folding, RoPE norm preservation & scalar commutation, online softmax / Split-K merge, Kumo-Large batch fusion, shared-memory tile aliasing/disjointness, `diag(α)` scaling, MPP register-only rescaling (`mpp_sdpa_register_rescale`), and single-CB composition / `col_to_row_cls` bijection (`pipeline_stage_compose_assoc`, `col_to_row_cls_bounds_and_injective`, `col_to_row_cls_src_disjoint`).
- `src/safetensors.zig` — Zero-copy `mmap` `.safetensors` loader (single & sharded) with `__metadata__` JSON support and `f16`/`f32` conversion helpers.
- `src/io/` — Self-contained pure-Zig columnar & compression I/O codecs vendored from MIT-licensed `zbiokit-commons` (`parquet.zig`, `parquet/{thrift,metadata,encoding,writer}.zig`, `arrow_ipc.zig`, `ml.zig`, `snappy.zig`, `gzip.zig`, `zstd.zig`, `lz4.zig`).
- `src/csv.zig`, `src/df.zig` — Pure-Zig CSV/TSV parser and columnar DataFrame (Parquet/Arrow IPC/Feather/NPY/NPZ via `src/io/`, Pandas/Polars-style ops, `toTable`).
- `src/metrics.zig`, `src/preprocess.zig` — Classification/regression metrics, deterministic KFold/StratifiedKFold, scalers, imputers, encoders, and polynomial features.
- `src/lgbm.zig`, `src/xgboost.zig`, `src/catboost.zig`, `src/forest.zig`, `src/linear.zig`, `src/mlp.zig`, `src/classic_ml.zig`, `src/unsupervised.zig` — Pure-Zig classic ML & unsupervised suite (`lgbm` auto-1t for `<20k` cells; `xgb`, `catboost`, `rf`, `et`, `mlp`, `knn`, `kmeans` parallelized via `compute.Pool`).
- `src/c_api.zig` — Versioned C-ABI shared library (`libztab.{dylib,so}`, `ABI_VERSION = 1`, `std.heap.c_allocator`, thread-local `ztab_last_error()`).
- `python/` — `hatchling` + `cffi` `ztab` Python package (`_ffi.py`, `foundation.py`, `classic.py`, `dataframe.py`, `metrics.py`, `tests/test_ztab.py`).
- `src/prior.zig` — Pure-Zig NanoTabICL SCM synthetic tabular dataset generator.
- `src/tabicl.zig` — TabICL v2 & NanoTabICLv2 Classifier & Regressor.
- `src/tabpfn.zig`, `src/tabpfn_v26.zig` — TabPFN v3.5 & v2.6.
- `src/kumo.zig` — NVIDIA Kumo-Tabular (`small` & `large`, Clf & Reg).
- `src/causilo.zig` — Nums AI Causilo 1.5 (Clf & Reg).
- `src/root.zig`, `src/main.zig` — Library root & unified CLI.

## Rules & Conventions

- **Zero external Zig dependencies** (`build.zig.zon` has `.dependencies = .{}`).
- **Never commit model weights** (`.ckpt`, `.safetensors`, `.pt`) or `__pycache__/`. Weights live under `~/.cache/ztab/`.
- **Metal memory safety**: Always call `try eng.sync(diag)` inside a lexical block before `defer buf.deinit()` frees Metal scratch buffers (`commandBufferWithUnretainedReferences`).
- **Correctness first**: Any kernel or architecture change must pass `zig build test` and preserve `< 1e-4` FP32 `rel_L2` parity vs official PyTorch / LightGBM / XGBoost oracles.
- Use Conventional Commits in English.
