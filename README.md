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
- **FP32 (`default`), BF16 (`--bf16`), and Fused Group-32 INT8 (`--q8`)** on Apple Metal (`simdgroup_float8x8` / `simdgroup_bfloat8x8`, including tiled FlashAttention-2 `sdpa_flash_d64` for `D=64`) and CPU (macOS Accelerate AMX `cblas_sgemm` + persistent thread pool)
- **Feature-permutation ensembling (`--ensemble K --seed S`)** with 1× weight loading
- **Direct CSV/TSV training & inference** (`--train`, `--test`, `--target`, `--out`) with missing-value NaN handling and canonical label encoding

## Verification & Benchmarks (Apple M5 Ultra, 96 GiB)

### 1. Numerical Parity vs Official PyTorch CPU / LightGBM / XGBoost 3.5 (FP32)

All verified models match official upstream implementations in FP32 (including inputs with missing `NaN` values):

| Model / Task | Backend | `max_abs` | `rel_L2` | Notes |
|---|---|---:|---:|---|
| **LightGBM** (`reg`, `bin`, `multi` `.txt` -> Zig) | CPU | **`0.00e+00`** | **`0.00e+00`** | Bit-exact match including NaNs |
| **LightGBM** (Zig train -> `.txt` -> Python `lightgbm`) | CPU | **`7.04e-07`** | — | Bidirectional `.txt` roundtrip |
| **XGBoost 3.5** (`reg`, `bin`, `multi` JSON -> Zig) | CPU | `5.96e-08`–`4.77e-07` | — | Bidirectional JSON, w/ NaNs |
| **XGBoost 3.5** (Zig train -> JSON -> Python `xgboost`) | CPU | `4.47e-07`–`9.54e-07` | — | Official `xgb.Booster.load_model` |
| **TabICL v2** Clf / Reg (`48+16×6`) | Metal / CPU | `2.72e-05` / `1.99e-05` | **`1.20e-06`** / **`7.80e-07`** | Reg `1.76e-06` / `3.66e-06` |
| **NanoTabICLv2** Clf / Reg | Metal / CPU | `3.73e-07` / `7.58e-07` | **`9.63e-07`** / **`1.65e-06`** | Reg `7.95e-07` / `1.37e-06` |
| **TabPFN v3.5** Clf (160-cls, w/ NaNs) | Metal / CPU | `1.19e-06` / `3.81e-06` | **`7.04e-09`** / **`2.17e-08`** | Direct `.safetensors` |
| **TabPFN v3.5** Reg (5000-bucket, w/ NaNs) | Metal / CPU | `2.38e-05` / `5.05e-05` | **`1.26e-06`** / **`2.89e-06`** | Direct `.safetensors` |
| **TabPFN v2.6** Clf (w/ NaNs) | Metal / CPU | `4.81e-04` / `2.98e-04` | **`8.78e-06`** / **`4.98e-06`** | 64 thinking rows + `sdpa_flash_d64` |
| **TabPFN v2.6** Reg (5000-bucket, w/ NaNs) | Metal / CPU | `1.62e-05` / `3.00e-05` | **`7.60e-07`** / **`1.56e-06`** | 5000 bar logits |
| **Kumo-Small** Clf / Reg (w/ NaNs) | Metal / CPU | `2.67e-05` / `5.25e-05` | **`1.95e-06`** / **`3.90e-06`** | Reg `1.06e-06` / `3.00e-06` |
| **Kumo-Large** Clf / Reg (w/ NaNs) | Metal / CPU | `2.13e-05` / `5.48e-05` | **`1.02e-05`** / **`2.40e-05`** | Reg `2.54e-06` / `3.88e-06` (GQA `kv_heads_q=2`) |
| **Causilo 1.5** Clf / Reg (w/ NaNs) | Metal / CPU | `1.10e-05` / `1.76e-05` | **`4.86e-07`** / **`7.77e-07`** | Reg `1.02e-06` / `2.20e-06` (native mmap) |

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

### 3. Single-Pass Forward Throughput (`512 train + 128 test × 20 features`, Apple M5 Ultra)

| Model | Weight Size | Metal FP32 | Metal BF16 | Metal Q8 | CPU FP32 (30t AMX) |
|---|---:|---:|---:|---:|---:|
| **TabICL v2** | 105 MB | **`73.0 ms`** (`load 19ms`) | **`73.0 ms`** (`load 25ms`) | `81.0 ms` (`load 24ms`) | `253.0 ms` (`load 16ms`) |
| **TabPFN v2.6** | 41 MB | `143.0 ms` (`load 6ms`) | **`106.0 ms`** (`load 9ms`) | `109.0 ms` (`load 13ms`) | `643.0 ms` (`load 5ms`) |
| **TabPFN v3.5** | 835 MB | `129.0 ms` (`load 111ms`) | **`98.0 ms`** (`load 178ms`) | `103.0 ms` (`load 146ms`) | `646.0 ms` (`load 115ms`) |
| **Kumo-Small** | 105 MB | `144.0 ms` (`load 17ms`) | **`143.0 ms`** (`load 25ms`) | `154.0 ms` (`load 24ms`) | `330.0 ms` (`load 19ms`) |
| **Kumo-Large** | 815 MB | `324.0 ms` (`load 124ms`) | **`312.0 ms`** (`load 187ms`) | `360.0 ms` (`load 147ms`) | `1272.0 ms` (`load 124ms`) |
| **Causilo 1.5** | 1.0 GB | **`376.0 ms`** (`load 164ms`) | `394.0 ms` (`load 256ms`) | `424.0 ms` (`load 196ms`) | `1780.0 ms` (`load 165ms`) |

### Caveats & Limitations

- **Class count limits**: TabICL v2, TabPFN v2.6, Kumo-Tabular, and Causilo 1.5 use their native `<= 10`-class heads (ECOC / multi-class extension is not yet implemented for those). TabPFN v3.5 supports up to **160 classes** natively via `ManyClassDecoder`.
- **Preprocessing parity**: Foundation model CSV mode uses train-only standardization (plus `log` sigma-clipping for Kumo) and native missing-value handling, without the full multi-view power/rank-Gaussian preprocessing recipes used by default Python wrappers — accuracy on heavily skewed features may benefit from `--ensemble K` or upstream preprocessing.
- **Kumo / Causilo CPU-sync points**: `kumo.zig` and `causilo.zig` still synchronize between column/row token layout reshapes (`concat`/`slice`/`split`), which limits their Metal throughput relative to TabPFN v3.5.
- **CatBoost JSON**: `src/catboost.zig` uses a CatBoost-style oblivious-tree JSON schema (`oblivious_trees`/`splits`/`leaf_values`) and supports optional `features_info.float_features` border lookup, but has not been oracle-tested against the Python `catboost` package.
- **Tabular MLP**: `src/mlp.zig` runs single-threaded CPU analytical backprop with fixed simple defaults, explaining the higher wall time and uncalibrated logloss on small datasets.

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
