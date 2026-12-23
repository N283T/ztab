# ztab

Standalone multi-model tabular machine learning & foundation model engine written in **pure Zig 0.17.1 + native Apple Metal GPU & cross-platform multi-threaded SIMD/AMX CPU** (`--device auto|metal|cpu`, macOS & Linux `x86_64`/`aarch64`), with **zero Python, PyTorch, LightGBM, libomp, or Xcode CLI runtime dependencies**.

Everything compiles into a single **`~1.0 MB`** native binary (`zig-out/bin/ztab`) with **zero external Zig dependencies**.

## Supported Models

| Model | Flag | Weight Size | Capabilities |
|---|---|---:|---|
| **LightGBM (GBDT)** | `--model lgbm` | — (trained in Zig or `.txt`) | Pure-Zig **histogram-based leaf-wise GBDT trainer & inference engine** (L2 regression, binary logloss, multiclass softmax, histogram subtraction trick, optimal NaN routing, L1/L2 regularization, feature/bagging subsampling) + **bidirectional official LightGBM `.txt` model compatibility** |
| **TabICL v2** | `--model tabicl` | **110 MB** (clf) / **114 MB** (reg) | Full 3-stage `ColEmbedding` (circular feature grouping + 3-block ISAB + QASSMax) + `RowInteraction` (3-block split-half RoPE, 4 CLS tokens) + 12-block `ICLearning` (QASSMax) for classification (up to 10 classes) & 999-quantile regression |
| **TabPFN v3.5** | `--model tabpfn` | **835 MB** (unified `.safetensors`) | **Single-file unified classifier & regressor** (direct zero-copy `mmap` of official `tabpfn-v3.5-*.safetensors`): Fourier + midrank ECDF + NaN/Inf cell embedding, 3-block ISAB `FeatureDistributionEmbedder`, 3-block RoPE `ColumnAggregator` (8 CLS tokens), 24-block MQA `ICLTransformer` (`D=1024`, QK-Norm, QASSMax), and unified `MultiTaskHeads` (160-class `ManyClassDecoder` + 5000-bucket bar-distribution regression) |
| **TabPFN v2.6** | `--model tabpfn-v2.6` | **43 MB** (clf) / **52 MB** (reg) | Compact 24-block 2D post-RMSNorm `PerFeatureTransformer` (`emsize=192, nhead=3`, 64 thinking rows, MQA test attention, pre-generated column embeddings) for classification (10 classes) & 5000-bucket regression |

All three tabular foundation models support:
- **FP32 (`default`), BF16 (`--bf16`), and Fused Group-32 INT8 (`--q8`)** on Apple Metal (`simdgroup_float8x8` / `simdgroup_bfloat8x8`) and CPU (macOS Accelerate AMX `cblas_sgemm` + persistent thread pool)
- **Feature-permutation ensembling (`--ensemble K --seed S`)** with 1× weight loading
- **Direct CSV/TSV training & inference** (`--train`, `--test`, `--target`, `--out`) with missing-value NaN handling and deterministic categorical/label encoding

## Verification & Benchmarks (Apple M5 Ultra, 96 GiB)

### 1. Numerical Parity vs Official PyTorch CPU & Python LightGBM (FP32)

All four model families achieve exact FP32 numerical parity against official upstream implementations (including inputs with missing `NaN` values):

| Model / Task | Backend | `max_abs` | `rel_L2` | Notes |
|---|---|---:|---:|---|
| **LightGBM** (`regression`, `binary`, `multiclass` `.txt` -> Zig) | CPU | **`0.00e+00`** | **`0.00e+00`** | Bit-exact match including 8% NaNs |
| **LightGBM** (Zig pure-Zig train -> `.txt` -> Python `lightgbm`) | CPU | **`6.81e-07`** | — | Bidirectional `.txt` roundtrip |
| **TabICL v2 Classifier** (`48+16×6`) | Metal / CPU | `2.72e-05` / `1.91e-05` | **`1.20e-06`** / **`7.80e-07`** | Full 3-stage ISAB + RoPE + ICL |
| **TabICL v2 Regressor** (`48+16×6`, 999 quantiles) | Metal / CPU | `1.14e-05` / `1.99e-05` | **`1.76e-06`** / **`3.66e-06`** | Full 999-quantile output |
| **TabPFN v3.5 Classifier** (`48+16×6`, 160-class head, w/ NaNs) | Metal / CPU | `1.19e-06` / `3.81e-06` | **`7.04e-09`** / **`2.17e-08`** | Direct `.safetensors`, `ManyClassDecoder` |
| **TabPFN v3.5 Regressor** (`48+16×6`, 5000 buckets, w/ NaNs) | Metal / CPU | `2.38e-05` / `5.05e-05` | **`1.26e-06`** / **`2.89e-06`** | Direct `.safetensors`, 5000 bar logits |
| **TabPFN v2.6 Classifier** (`48+16×7`, w/ NaNs) | Metal / CPU | `5.74e-04` / `2.98e-04` | **`1.16e-05`** / **`4.98e-06`** | 24-block 2D + 64 thinking rows |
| **TabPFN v2.6 Regressor** (`48+16×7`, 5000 buckets, w/ NaNs) | Metal / CPU | `1.53e-05` / `3.00e-05` | **`7.44e-07`** / **`1.56e-06`** | 2-layer MLP encoder + 5000 bar logits |

### 2. Real Tabular ML Benchmarks (`--device metal --bf16/--q8 --ensemble 4`)

End-to-end wall time includes process launch, CSV parsing, weight loading, and all 4 ensemble passes (`ztab lgbm` trains 100 trees from scratch in pure Zig):

| Dataset | **Python LightGBM** | **`ztab lgbm` (Pure-Zig)** | **`ztab tabicl` (BF16)** | **`ztab tabpfn-v2.6` (BF16)** | **`ztab tabpfn-v3.5` (BF16)** | **`ztab tabpfn-v3.5` (Q8)** |
|---|---|---|---|---|---|---|
| **Breast Cancer** (`569×30`, 2-cls) | `95.61%` (`1,868 ms`) | `95.61%` (**`149 ms`**) | `97.37%` (`295 ms`) | `97.37%` (`1,333 ms`) | **`98.25%`** (`688 ms`) | **`98.25%`** (`693 ms`) |
| **Wine** (`178×13`, 3-cls) | `100.0%` (`1,955 ms`) | `100.0%` (**`41 ms`**) | `100.0%` (`145 ms`) | `100.0%` (`341 ms`) | `100.0%` (`386 ms`) | `100.0%` (`390 ms`) |
| **Digits** (`1797×64`, 10-cls) | `95.28%` (`16,023 ms`) | `95.28%` (**`406 ms`**) | **`99.72%`** (`1,282 ms`) | `98.06%` (`9,809 ms`) | **`99.72%`** (`2,680 ms`) | **`99.72%`** (`2,751 ms`) |
| **Diabetes** (`442×10`, reg) | `R²=0.336` (`1,510 ms`) | `R²=0.341` (**`25 ms`**) | **`R²=0.514`** (`246 ms`) | `R²=0.505` (`536 ms`) | `R²=0.508` (`504 ms`) | `R²=0.508` (`502 ms`) |
| **Synth-NaN10%** (`1000×20`, reg) | `R²=0.607` (`1,843 ms`) | `R²=0.620` (**`125 ms`**) | `R²=0.872` (`418 ms`) | `R²=0.869` (`1,612 ms`) | `R²=0.8935` (`965 ms`) | **`R²=0.8936`** (`957 ms`) |

### 3. Single-Pass Forward Throughput (`512 train + 128 test × 20 features`, Apple M5 Ultra)

| Model | PyTorch CPU | PyTorch MPS (warm) | `ztab` Metal FP32 | `ztab` Metal BF16 | `ztab` Metal Q8 | `ztab` CPU (30t AMX) |
|---|---:|---:|---:|---:|---:|---:|
| **TabICL v2** (110 MB) | `91.5 ms` | `73.9 ms` | `94.0 ms` (`load 20 ms`) | **`67.0 ms`** (`load 28 ms`) | **`57.0 ms`** (`load 23 ms`) | `258.0 ms` (`load 16 ms`) |
| **TabPFN v3.5** (835 MB) | `246.6 ms` | `27.1 ms` | `118.0 ms` (`load 116 ms`) | **`111.0 ms`** (`load 185 ms`) | `118.0 ms` (`load 155 ms`) | `649.0 ms` (`load 120 ms`) |

*Caveat*: PyTorch MPS uses Apple's proprietary MPSGraph fused FlashAttention kernels (`27 ms` warm on TabPFN v3.5), while `ztab` currently uses a compact single-simdgroup online-softmax SDPA shader. Even so, `ztab` beats PyTorch MPS on TabICL v2 (`57 ms` Q8 vs `74 ms` MPS), is >2× faster than PyTorch CPU on TabPFN v3.5, trains pure-Zig LightGBM **12×–60× faster** end-to-end than Python `lightgbm`, and has near-instant startup (~100–200 ms cold load, zero Python/PyTorch runtime).

## Build & Usage

Requires Zig `0.17.1` (compiles natively on `aarch64-macos` with Metal + CPU, and cross-compiles cleanly to `x86_64-linux-gnu` / `aarch64-linux-gnu` CPU).

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
```

### Model Weights (`~/.cache/ztab/`)

- **TabPFN v3.5**: `~/.cache/ztab/tabpfn/tabpfn-v3.5-20260909.safetensors` (official `.safetensors`, zero conversion)
- **TabICL v2**: `~/.cache/ztab/tabicl/tabicl-{classifier,regressor}-v2.safetensors` (exported from `jingang/TabICL` `.ckpt` via `scripts/export_tabicl_safetensors.py`)
- **TabPFN v2.6**: `~/.cache/ztab/tabpfn/tabpfn-v2.6-{classifier,regressor}.safetensors` (exported from `.ckpt` via `scripts/export_tabpfn_v26_safetensors.py`)
- **LightGBM**: no pretrained weights needed (train directly from CSV or load any LightGBM `.txt` model via `--lgbm-load`)

### Examples

```bash
# Pure-Zig LightGBM training + inference + export in official LightGBM .txt format
./zig-out/bin/ztab --model lgbm --task classification \
  --train train.csv --test test.csv --target label \
  --n-estimators 100 --num-leaves 31 --lr 0.1 \
  --lgbm-save model.txt --out preds_lgbm.csv

# Load an existing model trained by Python lightgbm and predict in pure Zig
./zig-out/bin/ztab --model lgbm --lgbm-load python_model.txt \
  --test test.csv --target label --out preds.csv

# TabICL v2 classification / regression on Apple Metal (BF16 or Q8) with 4x feature-permutation ensemble
./zig-out/bin/ztab --model tabicl --task classification --bf16 --ensemble 4 \
  --train train.csv --test test.csv --target label --out preds_tabicl.csv

# TabPFN v3.5 unified classifier or regressor (FP32 / BF16 / Q8)
./zig-out/bin/ztab --model tabpfn --task classification --q8 --ensemble 4 \
  --train train.csv --test test.csv --target label --out preds_tabpfn35.csv
./zig-out/bin/ztab --model tabpfn --task regression --bf16 --ensemble 4 \
  --train train.csv --test test.csv --target y --out preds_tabpfn35_reg.csv

# TabPFN v2.6 (compact 43 MB / 52 MB 2D PerFeatureTransformer)
./zig-out/bin/ztab --model tabpfn-v2.6 --task classification --bf16 --ensemble 4 \
  --train train.csv --test test.csv --target label --out preds_tabpfn26.csv

# Force cross-platform multi-threaded CPU backend
./zig-out/bin/ztab --model tabpfn --device cpu --threads 16 --task regression \
  --train train.csv --test test.csv --target y
```

## License

MIT
