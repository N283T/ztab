# AGENTS.md — ztab

## Project Overview

`ztab` is a standalone multi-model tabular ML & foundation model engine written in **pure Zig 0.17.1 + native Apple Metal GPU & cross-platform multi-threaded SIMD/AMX CPU** (`--device auto|metal|cpu`), with **zero Python, PyTorch, LightGBM, or Xcode CLI runtime dependencies**, implementing:

- **LightGBM (`--model lgbm`)**: Pure-Zig histogram leaf-wise GBDT trainer (L2 regression, binary logloss, multiclass softmax, optimal NaN missing-value routing, histogram subtraction, L1/L2 regularization) + multi-threaded inference + bidirectional official LightGBM `.txt` model compatibility.
- **TabICL v2 (`--model tabicl`)**: Full 3-stage `ColEmbedding` (ISAB + QASSMax) + `RowInteraction` (RoPE) + 12-block `ICLearning` (QASSMax) for both classification (up to 10 classes) and 999-quantile regression.
- **TabPFN v3.5 (`--model tabpfn`)**: Single-file unified `.safetensors` engine (835 MB, zero conversion) with Fourier+ECDF cell embedding, 3-block ISAB `FeatureDistributionEmbedder`, 3-block RoPE `ColumnAggregator` (8 CLS tokens), 24-block MQA `ICLTransformer` (`D=1024`), and unified `MultiTaskHeads` (160-class `ManyClassDecoder` + 5000-bucket bar-distribution regression head).
- **TabPFN v2.6 (`--model tabpfn-v2.6`)**: Compact 24-block 2D post-RMSNorm `PerFeatureTransformer` (`emsize=192, nhead=3`, 64 thinking rows, MQA test attention, pre-generated column embeddings) for classification and regression.

## Build & Verification Commands

```bash
# Build ReleaseFast binary
zig build -Doptimize=ReleaseFast

# Run unit tests (Metal runtime, safetensors, GEMM F32/BF16/Q8, LayerNorm, RMSNorm, RoPE, SDPA, CSV, LightGBM)
zig build test --summary all

# Format check
zig fmt --check build.zig build.zig.zon src/*.zig

# Verify numerical parity vs official Python LightGBM / PyTorch TabICL v2 / TabPFN v3.5 / TabPFN v2.6
python3 scripts/verify_lgbm_tabicl_oracle.py
python3 scripts/verify_tabpfn_oracle.py
python3 scripts/verify_tabpfn_v26_oracle.py
python3 scripts/benchmark_tabular.py
```

## Module Map

- `src/metal.zig` — Self-contained Apple Metal runtime via `dlopen` + `objc_msgSend` (MSL 3.1, `fastMathEnabled = false`) + 64-byte aligned CPU fallback.
- `src/shaders/ops.metal` — Metal compute kernels: `gemm_f32_nt`, `gemm_bf16_nt`, fused Group-32 INT8 `gemm_q8_nt`, `layer_norm`, `rms_norm`, `gelu_inplace`, `silu_inplace`, `relu_inplace`, `add_scaled`, `rope_1d`, `qassmax_apply`, batched MHA/GQA `sdpa_batched`, `transpose_rce`, `slice_kv_heads`.
- `src/compute.zig` — Unified `Engine` (`auto|metal|cpu`, `f32|bf16|q8`), persistent thread pool, macOS Accelerate AMX `cblas_sgemm`, and Metal-vs-CPU parity tests.
- `src/safetensors.zig` — Zero-copy `mmap` `.safetensors` loader (single & sharded) with `__metadata__` JSON support.
- `src/csv.zig` — Pure-Zig CSV/TSV parser with NaN handling and categorical column/label encoding.
- `src/lgbm.zig` — Pure-Zig histogram leaf-wise GBDT trainer, multi-threaded inference, and bidirectional official LightGBM `.txt` parser/writer.
- `src/tabicl.zig` — TabICL v2 Classifier & Regressor (`ColEmbedding` + `RowInteraction` + `ICLearning`).
- `src/tabpfn.zig` — Unified TabPFN v3.5 Classifier & Regressor (direct `.safetensors` loading).
- `src/tabpfn_v26.zig` — TabPFN v2.6 Classifier & Regressor (2D `PerFeatureTransformer` + 64 thinking rows).
- `src/main.zig` — Unified CLI supporting CSV training/inference, feature-permutation ensembling (`--ensemble K`), BF16/Q8 quantization, and raw-tensor oracle mode.

## Rules & Conventions

- **Zero external Zig dependencies** (`build.zig.zon` has no third-party deps).
- **Never commit model weights** (`.ckpt`, `.safetensors`). Weights live under `~/.cache/ztab/`.
- **Correctness first**: Any kernel or architecture change must pass `zig build test` and preserve `< 1e-4` FP32 `rel_L2` parity vs official PyTorch / LightGBM oracles.
- Use Conventional Commits in English.
