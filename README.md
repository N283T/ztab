# ztab

Standalone multi-model tabular machine learning & foundation model engine written in **pure Zig 0.17.1 + native Apple Metal GPU & cross-platform multi-threaded SIMD/AMX CPU** (`--device auto|metal|cpu`, macOS & Linux `x86_64`/`aarch64`), with **zero Python, PyTorch, LightGBM, XGBoost, libomp, or Xcode CLI runtime dependencies**.

Everything compiles into a single **`~1.1 MB`** native binary (`zig-out/bin/ztab`) with **zero external Zig dependencies**.

## Supported Models

### Classic ML Suite (Pure Zig)

| Model | Flag | Capabilities |
|---|---|---|
| **LightGBM (GBDT)** | `--model lgbm` | Leaf-wise histogram GBDT (L2, binary logloss, multiclass softmax, histogram subtraction, optimal NaN routing, L1/L2 reg) + **bidirectional official LightGBM `.txt` compatibility** |
| **XGBoost (GBDT)** | `--model xgb` | Depth-wise histogram GBDT (exact gain formula w/ L1/L2/gamma, `min_child_weight`, optimal `default_left` NaN routing) + **bidirectional official XGBoost 3.x JSON compatibility** (`--xgb-load`/`--xgb-save`) |
| **CatBoost (Oblivious Trees)** | `--model catboost` | Symmetric oblivious decision trees (branchless bitmask leaf indexing, optimal `nan_right` routing) + CatBoost-style JSON import/export (`--catboost-load`/`--catboost-save`) |
| **Random Forest / ExtraTrees** | `--model rf`, `--model et` | Gini / MSE trees with native NaN routing, feature subsampling, bootstrap sampling, plus ExtraTrees OOB bootstrap p-value check |
| **Ridge / Logistic Regression** | `--model ridge`, `--model logreg` | Train-only standardization (NaN -> 0), exact `f64` Cholesky Ridge & Nesterov accelerated L2 binary/multiclass softmax |
| **Tabular ResNet-MLP** | `--model mlp` | Trainable LayerNorm + SiLU residual MLP with missingness indicators, full analytical backprop, cosine LR schedule, and AdamW |

### Tabular Foundation Models & Synthetic Prior

| Model | Flag | Weight Size | Capabilities |
|---|---|---:|---|
| **TabICL v2** | `--model tabicl` | **105 MB** (clf) / **109 MB** (reg) | 3-stage `ColEmbedding` (ISAB + QASSMax) + `RowInteraction` (split-half RoPE, 4 CLS) + 12-block `ICLearning` (QASSMax); up to 10 classes & 999 quantiles |
| **NanoTabICLv2 + Prior** | `--model nanotabicl`, `--gen-prior` | custom `.safetensors` | Minimal `<170 LOC` TabICLv2 checkpoint compatibility + pure-Zig SCM causal-graph synthetic tabular dataset generator (`soda-inria/nanotabicl/prior.py`) w/ `--filter` ExtraTrees OOB p-value check |
| **TabPFN v3.5** | `--model tabpfn` | **835 MB** (unified `.safetensors`) | Direct zero-copy `mmap` unified classifier & regressor: Fourier + ECDF cell embedding, 3-block ISAB, 3-block RoPE (8 CLS), 24-block MQA `ICLTransformer` (`D=1024`), 160-class `ManyClassDecoder` + 5000-bucket regression |
| **TabPFN v2.6** | `--model tabpfn-v2.6` | **41 MB** (clf) / **49 MB** (reg) | Compact 24-block 2D post-RMSNorm `PerFeatureTransformer` (`emsize=192, nhead=3`, 64 thinking rows, MQA test attention); 10 classes & 5000-bucket regression |
| **NVIDIA Kumo-Tabular** | `--model kumo-small`, `--model kumo-large` | **105/109 MB** (small) / **815/823 MB** (large) | `CellEmbedding` (learned num/cat Fourier freq, `nanmean` imputation, `nan_lin`), interleaved Col (ISAB + `LogScale`) & Row (`K=4` readout, RoPE, `GatedLogScale`), 12/24-layer `ICLBlock` w/ GQA KV-head slicing (`kv_heads_q=2` on `large`); 10 classes & 999 quantiles |
| **Nums AI Causilo 1.5** | `--model causilo` | **1.0 GB** (clf) / **1.0 GB** (reg) | Direct zero-copy `mmap` native `.safetensors`: ECDF midrank + Fourier embedding, 8 paired Column/Row layers (SwiGLU, unit-RMS Q/K heads, `BoundedQASSMax`, final RowLayer broadcast-before-gather), 24-layer `PredictionBlock` (`W=1024, H=8`); 10 classes & 999 quantiles |

All 6 foundation models support:
- **FP32 (`default`), native FP16 (`--f16`), BF16 (`--bf16`), and Fused Group-32 INT8 (`--q8`)** on Apple Metal:
  - **Metal 4 TensorOps (`mpp::tensor_ops::matmul2d`)** Neural Accelerator GEMMs (`src/shaders/mpp_gemm.metal`, compiled dynamically with `MTLLanguageVersion4_0` and automatic silent fallback to MSL 3.1 `simdgroup_8x8` on older macOS/GPUs; `--no-mpp` for A/B comparison) — reaching **`70.6–71.9 TFLOP/s`** on `half×half` FFN projections on Apple M5 Ultra
  - **MSL 3.1 fallback kernels** (`src/shaders/ops.metal`): 9 KiB `shared` / 2-pass `Cs` GEMM w/ direct global store, fused `linearGelu`, 1-simdgroup warp norms (`dim <= 256`), fused residual `add_{rms,layer}_norm{,_warp}{,_f16}`, Lean-verified fused `split_kv_rope_rmsnorm` / `q_rope_rmsnorm_scale`, fused `qkv_proj`/`kv_proj`/`swiglu_split_mul`, tight `O(R*C)` scratch buffers in Kumo/Causilo, and zero-sync GPU layout/embedding pipelines
  - **Register-only FlashAttention-2 (`sdpa_flash_{f32,f16}_d{16,32,64,128}`, `BN=32`)**: `1 KiB` `diag(α)` `simdgroup_multiply` rescaling + `1 KiB` `O_tile` epilogue + vectorized `float4` global loads + `Ps`-on-`Ss` FP16 aliasing
  - **CPU backend**: macOS Accelerate AMX `cblas_sgemm` + persistent multi-threaded NEON/x86_64 SIMD pool
- **Lean 4.36.0 formalization (`formal/ZtabFormal.lean`)**: zero-dependency, zero-`sorry` proofs of `rmsnorm_fold_linear` (Theorem 1), `rope_preserves_pair_sq` / `rope_preserves_norm_sq` / `rope_commutes_scalar` (Theorem 2), `online_softmax_merge` (Theorem 3), `kumo_gqa_batch_equiv` (Theorem 4), `sdpa_f16_alias_disjoint` / `gemm_cs_*` (Theorem 5), and `diag_mul_scale`
- **Built-in profiling & microbenchmarking**: `--profile` (per-kernel GPU timestamps via `GPUStartTime`/`GPUEndTime`, top-12 shapes, buffer alloc time) and `--bench-kernels`
- **Feature-permutation ensembling (`--ensemble K --seed S`)** with 1× weight loading
- **Direct CSV/TSV training & inference** (`--train`, `--test`, `--target`, `--out`) with missing-value NaN handling and canonical label encoding

Classic ML trainers (`lgbm`, `xgb`, `catboost`, `rf`, `et`, `mlp`) use the persistent `compute.Pool` (`--threads N`, default 8; `lgbm` auto-selects 1 thread when `n_rows * n_features < 20_000`) with deterministic reductions/seeds, and `mlp` combines `@Vector(8, f32)` SIMD kernels with parallel mini-batch gradient accumulation.

## Verification & Benchmarks (Apple M5 Ultra, 96 GiB)

### 1. Numerical Parity vs Official PyTorch CPU / LightGBM / XGBoost 3.5 (FP32)

All verified models match official upstream implementations in FP32 (including inputs with missing `NaN` values):

| Model / Task | Backend | `max_abs` | `rel_L2` | Notes |
|---|---|---:|---:|---|
| **LightGBM** (`reg`, `bin`, `multi` `.txt` -> Zig) | CPU | **`0.00e+00`** | **`0.00e+00`** | Bit-exact match including NaNs |
| **LightGBM** (Zig train -> `.txt` -> Python `lightgbm`) | CPU | **`7.04e-07`** | — | Bidirectional `.txt` roundtrip |
| **XGBoost 3.5** (`reg`, `bin`, `multi` JSON -> Zig) | CPU | `5.96e-08`–`4.77e-07` | — | Bidirectional JSON, w/ NaNs |
| **XGBoost 3.5** (Zig train -> JSON -> Python `xgboost`) | CPU | `4.47e-07`–`9.54e-07` | — | Official `xgb.Booster.load_model` |
| **TabICL v2** Clf / Reg (`48+16×6`) | Metal / CPU | `1.86e-05` / `1.99e-05` | **`6.71e-07`** / **`7.80e-07`** | Reg `2.14e-06` / `3.66e-06` (`D=16` Flash) |
| **NanoTabICLv2** Clf / Reg | Metal / CPU | `3.20e-07` / `7.58e-07` | **`9.84e-07`** / **`1.65e-06`** | Reg `7.62e-07` / `1.37e-06` |
| **TabPFN v3.5** Clf (160-cls, w/ NaNs) | Metal / CPU | `1.31e-06` / `3.46e-06` | **`7.40e-09`** / **`1.82e-08`** | Direct `.safetensors` (`D=16`+`64` Flash) |
| **TabPFN v3.5** Reg (5000-bucket, w/ NaNs) | Metal / CPU | `2.10e-05` / `5.05e-05` | **`1.05e-06`** / **`2.91e-06`** | Direct `.safetensors` |
| **TabPFN v2.6** Clf (w/ NaNs) | Metal / CPU | `3.86e-04` / `2.98e-04` | **`4.40e-06`** / **`4.98e-06`** | 64 thinking rows + `sdpa_flash_f32_d64` |
| **TabPFN v2.6** Reg (5000-bucket, w/ NaNs) | Metal / CPU | `1.48e-05` / `3.00e-05` | **`8.87e-07`** / **`1.56e-06`** | 5000 bar logits |
| **Kumo-Small** Clf / Reg (w/ NaNs) | Metal / CPU | `3.77e-05` / `6.20e-05` | **`1.99e-06`** / **`3.95e-06`** | Reg `1.13e-06` / `2.35e-06` (Thm 1+2) |
| **Kumo-Large** Clf / Reg (w/ NaNs) | Metal / CPU | `2.71e-05` / `4.85e-05` | **`9.63e-06`** / **`2.36e-05`** | Reg `2.74e-06` / `4.30e-06` (Thm 1+2+4) |
| **Causilo 1.5** Clf / Reg (w/ NaNs) | Metal / CPU | `1.14e-05` / `1.53e-05` | **`5.50e-07`** / **`7.82e-07`** | Reg `1.31e-06` / `1.92e-06` (Thm 2, `D=128` BN=32) |

Native Metal `--f16` (Metal 4 MPP + FP16 activation path) vs Metal FP32 (`128+32×16`, zero NaN/Inf across all 6 models × 2 tasks): `tabicl` `5.26e-04` / `1.07e-03`, `tabpfn-v2.6` `1.19e-04` / `2.53e-04`, `tabpfn` `5.62e-06` / `1.86e-04`, `kumo-small` `7.26e-04` / `1.77e-04`, `kumo-large` `9.01e-04` / `2.89e-04`, `causilo` `2.63e-04` / `1.64e-04`. TabICL Metal output was verified bit-identical across 10 consecutive runs (`layer_norm` WAR race fix).

### 2. Full Tabular ML & Foundation Model Benchmarks (Apple M5 Ultra)

End-to-end wall time includes process launch, CSV parsing, training (or 1× weight load + 4× Metal BF16 feature-permutation ensemble for foundation models), and inference:

| Dataset | `lgbm` | `xgb` | `catboost` | `rf` | `et` | `logreg`/`ridge` | `mlp` | `tabicl` | `tabpfn-v2.6` | `tabpfn-v3.5` | `kumo-small` | `kumo-large` | `causilo` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BreastCancer** (`569×30`, Acc) | `0.9649` (`56ms`) | `0.9474` (`19ms`) | `0.9649` (`38ms`) | `0.9561` (`55ms`) | `0.9561` (`12ms`) | `0.9825` (`17ms`) | `0.9474` (`1967ms`) | `0.9737` (`325ms`) | `0.9737` (`565ms`) | `0.9825` (`524ms`) | `0.9737` (`539ms`) | **`0.9912`** (`1466ms`) | `0.9825` (`1519ms`) |
| **Wine** (`178×13`, Acc) | **`1.0000`** (`19ms`) | `0.9722` (`9ms`) | `0.9722` (`21ms`) | **`1.0000`** (`12ms`) | **`1.0000`** (`6ms`) | `0.9722` (`7ms`) | `0.9722` (`597ms`) | **`1.0000`** (`183ms`) | **`1.0000`** (`223ms`) | **`1.0000`** (`362ms`) | **`1.0000`** (`183ms`) | **`1.0000`** (`649ms`) | **`1.0000`** (`776ms`) |
| **Digits** (`1797×64`, Acc) | `0.9556` (`314ms`) | `0.9556` (`581ms`) | `0.9667` (`308ms`) | `0.9750` (`169ms`) | `0.9806` (`84ms`) | `0.9722` (`446ms`) | `0.9750` (`7033ms`) | **`0.9972`** (`991ms`) | `0.9806` (`3116ms`) | **`0.9972`** (`1536ms`) | **`0.9972`** (`3791ms`) | **`0.9972`** (`7364ms`) | `0.9944` (`9310ms`) |
| **Diabetes** (`442×10`, R²) | `0.3738` (`26ms`) | `0.4010` (`12ms`) | `0.4501` (`13ms`) | `0.4521` (`42ms`) | `0.4896` (`15ms`) | `0.4541` (`4ms`) | `0.1632` (`1449ms`) | `0.5144` (`342ms`) | `0.5049` (`353ms`) | `0.5084` (`1182ms`) | `0.5144` (`450ms`) | **`0.5192`** (`1740ms`) | `0.5094` (`2155ms`) |
| **Synth-NaN10%** (`1000×20`, R²) | `0.6366` (`126ms`) | `0.6010` (`44ms`) | `0.7765` (`34ms`) | `0.5236` (`285ms`) | `0.5226` (`49ms`) | `0.3194` (`5ms`) | `0.6686` (`3358ms`) | `0.8718` (`373ms`) | `0.8693` (`690ms`) | `0.8935` (`654ms`) | `0.8897` (`1003ms`) | **`0.8957`** (`2276ms`) | `0.8913` (`2740ms`) |
| **NanoTabICL-Prior** (`500×12`, Acc) | `0.9000` (`35ms`) | `0.9100` (`20ms`) | `0.8300` (`14ms`) | `0.6900` (`16ms`) | `0.5700` (`11ms`) | `0.5500` (`7ms`) | `0.4700` (`1663ms`) | `0.8700` (`371ms`) | `0.8500` (`315ms`) | **`0.9200`** (`417ms`) | `0.9100` (`507ms`) | **`0.9200`** (`1078ms`) | **`0.9200`** (`1219ms`) |

### 3. Single-Pass, Steady-State, Kernel & Scaling Throughput (Apple M5 Ultra, 64 GPU cores)

Median of 3 solo runs (min in parentheses) after Phase 4 (Metal 4 `mpp::tensor_ops::matmul2d` Neural Accelerator GEMMs, register-only FlashAttention-2 `D=16,32,64,128` w/ `BN=32` & `float4` loads, and Lean-verified Theorems 1/2/4 in Kumo & Causilo).

#### `512 train + 128 test × 20 features` (Single-Pass `wall / gpu` ms & Steady `ens=4`)

| Model | Weight Size | Base FP32 | Phase 3 `f16` | Phase 4 `f32` (`gpu`) | Phase 4 `f16` (`gpu`) | Phase 4 `q8` (`gpu`) | Steady `ens=4` (`f32`/`f16`/`q8` wall / gpu) | PyTorch MPS FP32 / AMP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TabICL v2** | 105 MB | `73 ms` | `37 ms` | `22 ms` (`6.6`) | **`22 ms`** (`5.9` min) | `36 ms` (`19.5`) | `28.3/18.6` · **`21.0/12.8`** · `28.7/19.5 ms` | `112.4` / `71.9 ms` |
| **TabPFN v2.6** | 41 MB | `143 ms` | `34 ms` | `43 ms` (`23.7` min) | **`26 ms`** (`16.7` min) | `27 ms` (`17.7` min) | **`16.7/12.9`** · `19.3/15.7` · `21.3/17.7 ms` | — |
| **TabPFN v3.5** | 835 MB | `129 ms` | `75 ms` | `77 ms` (`40.1` min) | **`54 ms`** (`36.6` min) | `71 ms` (`41.6` min) | **`30.7/18.8`** · `45.3/33.6` · `37.3/24.6 ms` | `28.6` / `31.3 ms` |
| **Kumo-Small** | 105 MB | `144 ms` | `36 ms` | **`22 ms`** (`10.2` min) | `25 ms` (`14.3` min) | `32 ms` (`21.4` min) | `27.7/21.5` · **`19.7/14.3`** · `28.0/21.5 ms` | `18.4` / `22.0 ms` |
| **Kumo-Large** | 815 MB | `324 ms` | `77 ms` | `72 ms` (`47.2` min) | **`64 ms`** (`41.0` min) | `69 ms` (`49.6` min) | `43.3/34.9` · **`40.3/32.3`** · `45.7/35.4 ms` | `41.7` / `32.2 ms` |
| **Causilo 1.5** | 1.0 GB | `376 ms` | `119 ms` | `101 ms` (`68.9` min) | **`93 ms`** (`69.8` min) | `99 ms` (`55.3` min) | `54.0/42.9` · **`48.0/38.0`** · `61.3/50.3 ms` | `64.9` / `55.1 ms` |

#### `1024 train + 256 test × 20 features` (Scaling vs Phase 2)

| Model | Phase 2 `f32` / `f16` | Phase 3 `f32` / `f16` | Phase 4 `f32` (`gpu`) | Phase 4 `f16` (`gpu`) | Phase 4 `q8` (`gpu`) | Speedup vs Phase 2 |
|---|---:|---:|---:|---:|---:|---:|
| **TabICL v2** | `66` / `63 ms` | `68` / `63 ms` | `36 ms` (`11.7`) | **`31 ms`** (`9.4` min) | `54 ms` (`31.6`) | **`2.0×`** (`6.7×` GPU) |
| **TabPFN v2.6** | `69` / `65 ms` | `70` / `65 ms` | `46 ms` (`35.0`) | **`44 ms`** (`32.8`) | `47 ms` (`35.9`) | **`1.5×`** |
| **TabPFN v3.5** | `130` / `126 ms` | `125` / `123 ms` | **`79 ms`** (`45.8`) | `94 ms` (`60.4`) | `89 ms` (`48.8`) | **`1.6×`** |
| **Kumo-Small** | `207` / `227 ms` | `38` / `46 ms` | **`33 ms`** (`15.0`) | `42 ms` (`25.4`) | `53 ms` (`36.2`) | **`6.3×`** (FP32) |
| **Kumo-Large** | `476` / `466 ms` | `129` / `123 ms` | `94 ms` (`66.0`) | **`82 ms`** (`44.7` min) | `98 ms` (`71.3`) | **`5.7×`** (FP16) |
| **Causilo 1.5** | `710` / `712 ms` | `170` / `160 ms` | `130 ms` (`94.5`) | **`102 ms`** (`68.5` min) | `128 ms` (`97.5`) | **`7.0×`** (FP16) |

#### Kernel Microbenchmark Highlights (`ztab --bench-kernels` vs `--no-mpp` vs PyTorch MPS)

| Kernel / Shape | MSL 3.1 (`--no-mpp`) | **Metal 4 MPP (`mpp=true`)** | PyTorch MPS | Notes |
|---|---:|---:|---:|---|
| GEMM `f16` `x16y16` `[640×1024]×[4096×1024]^T` | `244.5 µs` (`22.0 T`) | **`76.0 µs` (`70.6 TFLOP/s`)** | `186.1 µs` (`28.8 T`) | **`2.5×` faster than MPS** |
| GEMM `f16` `x16y16g` `[640×1024]×[2048×1024]^T` | `135.4 µs` (`19.8 T`) | **`43.8 µs` (`61.4 TFLOP/s`)** | `105.2 µs` (`25.5 T`) | **`2.4×` faster than MPS** |
| GEMM `f16` `x16y16g` `[640×1024]×[1024×1024]^T` | `90.7 µs` (`14.8 T`) | **`37.7 µs` (`35.7 TFLOP/s`)** | `33.8 µs` (`39.7 T`) | `2.4×` faster than MSL 3.1 |
| GEMM `f16` `x16y16` `[512×1024]×[128×1024]^T` | `61.9 µs` (`2.2 T`) | **`24.8 µs` (`5.4 TFLOP/s`)** | `67.8 µs` (`2.0 T`) | **`2.7×` faster than MPS** |
| GEMM `f32` nobias `[15360×128]×[256×128]^T` | **`53.0 µs` (`19.0 T`)** | `113.2 µs` (`8.9 TFLOP/s`) | `151.5 µs` (`6.6 T`) | MSL 3.1 wins small-K / FP32 |
| SDPA `f32`/`f16` `B=640 H=4 Lq=24 Lk=24 D=32` | — | **`30.2 / 30.1 µs`** | `32.5 / 64.7 µs` | **Beats MPS** (was `44.5 µs`) |
| SDPA `f32`/`f16` `B=1 H=16 Lq=640 Lk=512 D=64` | — | **`101.8 / 106.7 µs`** | `86.6 / 33.7 µs` | `2.7×` faster than Phase 3 |
| SDPA `f32`/`f16` `B=1 H=8 Lq=640 Lk=512 D=128` | — | **`145.2 / 153.7 µs`** | `117.9 / 53.8 µs` | `2.5×` faster than Phase 3 |

Steady-state per-pass time is `(ens=4 - ens=1) / 3` using end-to-end CSV `infer=XXms` and batched `gpu=XX.Xms`. Cold-start model load in `ztab` is `8–216 ms` (vs several seconds for Python + PyTorch import/init).

### 4. Classic ML Speedup vs Baseline & Python (`n_estimators=100`, `n_jobs=1`)

`ztab_cli` is full end-to-end process launch + CSV parse + train + predict (median of 3 runs, default 8 threads; `lgbm` auto-uses 1 thread when `n_rows * n_features < 20_000`); `py(1t)` is warm in-process Python fit+predict with `n_jobs=1` (macOS `libomp` spins heavily at `n_jobs>=4`):

| Dataset | Model | Base `ztab` | Phase 2 `ztab_cli` (`fit`) | Python `n_jobs=1` | Total Speedup vs Base |
|---|---|---:|---:|---:|---:|
| **BreastCancer** (`455×30`, bin) | `lgbm` | `56 ms` | **`25.4 ms`** (`19 ms`) | `42.6 ms` | **`2.2×`** (`1.7×` vs Python) |
| **BreastCancer** | `xgb` | `19 ms` | **`13.3 ms`** (`9 ms`) | `26.4 ms` | `1.4×` (`2.0×` vs Python) |
| **BreastCancer** | `catboost` | `38 ms` | **`14.3 ms`** (`10 ms`) | — | **`2.7×`** |
| **BreastCancer** | `rf` | `55 ms` | **`13.1 ms`** (`8 ms`) | `49.2 ms` | **`4.2×`** (`3.8×` vs sklearn) |
| **BreastCancer** | `et` | `12 ms` | **`6.2 ms`** (`2 ms`) | `30.2 ms` | **`1.9×`** (`4.9×` vs sklearn) |
| **BreastCancer** | `mlp` | `1967 ms` | **`279.6 ms`** (`274 ms`) | — | **`7.0×`** |
| **Digits** (`1437×64`, 10-cls) | `lgbm` | `314 ms` | `289.8 ms` (`278 ms`) | `217.8 ms` | `1.1×` |
| **Digits** | `xgb` | `581 ms` | **`152.6 ms`** (`146 ms`) | `85.9 ms` | **`3.8×`** |
| **Digits** | `catboost` | `308 ms` | **`60.1 ms`** (`52 ms`) | — | **`5.1×`** |
| **Digits** | `rf` | `169 ms` | **`35.4 ms`** (`28 ms`) | `113.1 ms` | **`4.8×`** (`3.2×` vs sklearn) |
| **Digits** | `et` | `84 ms` | **`22.2 ms`** (`15 ms`) | `89.2 ms` | **`3.8×`** (`4.0×` vs sklearn) |
| **Digits** | `mlp` | `7033 ms` | **`934.1 ms`** (`920 ms`) | — | **`7.5×`** |
| **Diabetes** (`353×10`, reg) | `lgbm` | `26 ms` | **`11.1 ms`** (`5 ms`) | `7.1 ms` | **`2.3×`** |
| **Diabetes** | `xgb` | `12 ms` | `15.6 ms` (`11 ms`) | `18.6 ms` | `1.2×` vs Python |
| **Diabetes** | `catboost` | `13 ms` | **`10.4 ms`** (`5 ms`) | — | `1.3×` |
| **Diabetes** | `rf` | `42 ms` | **`12.3 ms`** (`7 ms`) | `65.3 ms` | **`3.4×`** (`5.3×` vs sklearn) |
| **Diabetes** | `et` | `15 ms` | **`8.1 ms`** (`3 ms`) | `46.8 ms` | **`1.9×`** (`5.8×` vs sklearn) |
| **Diabetes** | `mlp` | `1449 ms` | **`206.9 ms`** (`200 ms`) | — | **`7.0×`** |

### Caveats & Limitations

- **Class count limits**: TabICL v2, TabPFN v2.6, Kumo-Tabular, and Causilo 1.5 use their native `<= 10`-class heads (ECOC / multi-class extension is not yet implemented for those). TabPFN v3.5 supports up to **160 classes** natively via `ManyClassDecoder`.
- **Preprocessing parity**: Foundation model CSV mode uses train-only standardization (plus `log` sigma-clipping for Kumo) and native missing-value handling, without the full multi-view power/rank-Gaussian preprocessing recipes used by default Python wrappers — accuracy on heavily skewed features may benefit from `--ensemble K` or upstream preprocessing.
- **Remaining optimization headroom & precision caveats**: In steady-state `ens=4` (`512+128×20`), `ztab` now beats warm PyTorch MPS on **TabICL v2** (`21.0 ms` wall / `12.8 ms` GPU vs `71.9–112.4 ms`), **Causilo 1.5** (`48.0 ms` / `38.0 ms` vs `55.1–64.9 ms`), and **Kumo-Small** (`19.7 ms` / `14.3 ms` vs `18.4–22.0 ms`), matches **Kumo-Large** (`40.3 ms` / `32.3 ms` vs `41.7 / 32.2 ms`), and matches/beats **TabPFN v3.5** in FP32 (`30.7 ms` / `18.8 ms` vs `28.6 / 31.3 ms`). Key remaining headroom: (1) Metal 4 MPP only activates Apple M5 Neural Accelerators (`35–72 TFLOP/s`) for pure `half×half` (`x16y16`), while `f32`/`bf16`/mixed `x32y16` and small-K `[15360×128]×[256×128]^T` currently perform better on our MSL 3.1 `64×64` tiled kernel (`53.0 µs` vs `113.2 µs`), so shape/dtype-aware MPP dispatch and FP16 `Q/K/V`/residual streams are natural next steps; (2) on `tabpfn v3.5` `ens=4`, `f32` (`30.7 ms` / `18.8 ms` GPU) beat `f16` (`45.3 ms` / `33.6 ms` GPU) in this run — likely mixed-precision dispatch / CPU preprocessing variance; (3) `forward - gpu` still includes `8–20 ms` of host-side preprocessing on large models.
- **CatBoost JSON**: `src/catboost.zig` uses a CatBoost-style oblivious-tree JSON schema (`oblivious_trees`/`splits`/`leaf_values`) and supports optional `features_info.float_features` border lookup, but has not been oracle-tested against the Python `catboost` package.
- **Tabular MLP**: `src/mlp.zig` runs parallel `@Vector(8, f32)` SIMD CPU analytical backprop with fixed simple defaults, explaining the uncalibrated logloss on small datasets.

## Build & Usage

Requires Zig `0.17.1` (compiles natively on `aarch64-macos` with Metal + CPU, and cross-compiles cleanly to `x86_64-linux-gnu` CPU).

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
```

### Model Weights (`~/.cache/ztab/`)

- **TabPFN v3.5**: `~/.cache/ztab/tabpfn/tabpfn-v3.5-20260909.safetensors` (direct mmap)
- **TabICL v2**: `~/.cache/ztab/tabicl/tabicl-{classifier,regressor}-v2.safetensors` (`scripts/export_tabicl_safetensors.py`)
- **TabPFN v2.6**: `~/.cache/ztab/tabpfn/tabpfn-v2.6-{classifier,regressor}.safetensors` (`scripts/export_tabpfn_v26_safetensors.py`)
- **Kumo-Tabular**: `~/.cache/ztab/kumo/{small,large}_{classifier,regressor}.safetensors` (`scripts/export_kumo_safetensors.py`)
- **Causilo 1.5**: `~/.cache/ztab/causilo/{classifier,regressor}.safetensors` (direct mmap)
- **Classic ML**: no pretrained weights needed

### Examples

```bash
# Generate a filtered synthetic tabular dataset using NanoTabICL's SCM prior
./zig-out/bin/ztab --gen-prior synth.csv --n-rows 500 --n-features 12 \
  --task classification --n-classes 3 --seed 42 --filter

# Classic ML (LightGBM, XGBoost, CatBoost, RF, ExtraTrees, Ridge, LogReg, ResNet-MLP)
./zig-out/bin/ztab --model xgb --task classification \
  --train train.csv --test test.csv --target label \
  --n-estimators 100 --max-depth 5 --xgb-save model.json --out preds_xgb.csv

./zig-out/bin/ztab --model catboost --task regression \
  --train train.csv --test test.csv --target y --n-estimators 150 --max-depth 6

# Tabular Foundation Models (FP32 / BF16 / Q8, Metal or CPU)
./zig-out/bin/ztab --model kumo-large --task classification --bf16 --ensemble 4 \
  --train train.csv --test test.csv --target label --out preds_kumo.csv

./zig-out/bin/ztab --model causilo --task regression --bf16 --ensemble 4 \
  --train train.csv --test test.csv --target y --out preds_causilo.csv

./zig-out/bin/ztab --model tabpfn --task classification --q8 --ensemble 4 \
  --train train.csv --test test.csv --target label --out preds_tabpfn35.csv

./zig-out/bin/ztab --model tabicl --task classification --bf16 --ensemble 4 \
  --train train.csv --test test.csv --target label --out preds_tabicl.csv
```

## License

MIT
