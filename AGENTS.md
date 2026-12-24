# AGENTS.md — ztab

## Project Overview

`ztab` is a standalone multi-model tabular ML & foundation model engine written in **pure Zig 0.17.1 + native Apple Metal GPU & cross-platform multi-threaded SIMD/AMX CPU** (`--device auto|metal|cpu`), with **zero Python, PyTorch, LightGBM, XGBoost, or Xcode CLI runtime dependencies**:

- **Classic ML (pure Zig)**:
  - `lgbm` — Histogram leaf-wise GBDT trainer, multi-threaded inference, bidirectional official LightGBM `.txt` compatibility.
  - `xgb` — Depth-wise histogram GBDT trainer (L1/L2/gamma, `default_left` NaN routing) + bidirectional official XGBoost 3.x JSON compatibility.
  - `catboost` — Symmetric oblivious decision trees (branchless bitmask inference) + CatBoost-style JSON import/export.
  - `rf`, `et` — Random Forest & ExtraTrees (Gini/MSE, NaN routing, ExtraTrees OOB bootstrap p-value check).
  - `ridge`, `logreg` — Exact `f64` Cholesky Ridge & Nesterov accelerated L2 binary/multiclass softmax.
  - `mlp` — Trainable Tabular ResNet-MLP (missingness indicators, LayerNorm, SiLU, analytical backprop, AdamW + cosine LR).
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
zig fmt --check build.zig build.zig.zon src/*.zig
zig build -Dtarget=x86_64-linux-gnu   # verify cross-compile (then rebuild native ReleaseFast!)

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

- `src/metal.zig` — Self-contained Apple Metal runtime via `dlopen` + `objc_msgSend` (MSL 3.1, `fastMathEnabled = false`) + 64-byte aligned CPU fallback.
- `src/shaders/ops.metal` — Metal kernels: 9 KiB shared / 2-pass `Cs` GEMM (`gemm_f32_nt`, `gemm_f16_nt`, `gemm_f16_x{16,32}_y{16,32}_nt`, `gemm_bf16_nt`, `gemm_q8_nt` w/ direct global store & fused `apply_gelu`), 1-simdgroup warp norms (`dim <= 256`) & fused residual `add_{rms,layer}_norm{,_warp}{,_f16}`, `gelu_inplace`, `silu_inplace`, `relu_inplace`, `add_scaled`, `swiglu_mul`, `swiglu_split_mul_{f32,f16}`, `split_qkv`, `split_kv`, `rope_1d`, `qassmax_apply` (modes 0/1/2), `sdpa_batched`, generalized FlashAttention-2 `sdpa_flash_{f32,f16}_d{32,64,128}` (`Ps` aliased onto `Ss` in FP16), zero-sync layout/embedding kernels (`copy_f32`, `broadcast_rows`, `slice_3d_prefix`, `concat_3d_tokens`, `split_3d_tokens`, `extract_kumo_col`, `scatter_kumo_col`, `log_scale_apply`, `causilo_emb_post`), `transpose_rce`, `slice_kv_heads`.
- `src/compute.zig` — Unified `Engine` (`auto|metal|cpu`, `f32|f16|bf16|q8`), mixed-precision FP16 AMP helpers (`useActF16`, `allocActUninit`, `gemmAmp`, `linearActIn`, `linearActInOut`, `linearActInOutGelu`, `linearActOutGelu`, `{layer,rms}NormAct`, `add{Layer,Rms}NormAct`, `splitQkv`, `splitKv`, `swigluSplitMulAct`), `linearGelu`, `causiloEmbPost`, persistent thread pool, macOS Accelerate AMX `cblas_sgemm`, Metal-vs-CPU parity unit tests.
- `src/safetensors.zig` — Zero-copy `mmap` `.safetensors` loader (single & sharded) with `__metadata__` JSON support and `f16`/`f32` conversion helpers.
- `src/csv.zig` — Pure-Zig CSV/TSV parser with NaN handling and canonical categorical/label encoding.
- `src/lgbm.zig`, `src/xgboost.zig`, `src/catboost.zig`, `src/forest.zig`, `src/linear.zig`, `src/mlp.zig` — Pure-Zig classic ML suite (`lgbm` auto-1t for `<20k` cells; `xgb`, `catboost`, `rf`, `et`, `mlp` parallelized via `compute.Pool`; `mlp` SIMD `@Vector(8, f32)`).
- `src/prior.zig` — Pure-Zig NanoTabICL SCM synthetic tabular dataset generator.
- `src/tabicl.zig` — TabICL v2 & NanoTabICLv2 Classifier & Regressor.
- `src/tabpfn.zig`, `src/tabpfn_v26.zig` — TabPFN v3.5 & v2.6.
- `src/kumo.zig` — NVIDIA Kumo-Tabular (`small` & `large`, Clf & Reg).
- `src/causilo.zig` — Nums AI Causilo 1.5 (Clf & Reg).
- `src/root.zig`, `src/main.zig` — Library root & unified CLI.

## Rules & Conventions

- **Zero external Zig dependencies** (`build.zig.zon` has no third-party deps).
- **Never commit model weights** (`.ckpt`, `.safetensors`, `.pt`) or `__pycache__/`. Weights live under `~/.cache/ztab/`.
- **Metal memory safety**: Always call `try eng.sync(diag)` inside a lexical block before `defer buf.deinit()` frees Metal scratch buffers (`commandBufferWithUnretainedReferences`).
- **Correctness first**: Any kernel or architecture change must pass `zig build test` and preserve `< 1e-4` FP32 `rel_L2` parity vs official PyTorch / LightGBM / XGBoost oracles.
- Use Conventional Commits in English.
