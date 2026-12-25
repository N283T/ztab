//! ztab — Pure-Zig Tabular ML & Foundation Model Engine
//! Classic ML: LightGBM, XGBoost, CatBoost (oblivious trees), Random Forest, ExtraTrees, Ridge, LogReg, ResNet-MLP.
//! Foundation Models: TabICL v2, NanoTabICL (+ SCM prior generator), TabPFN v3.5, TabPFN v2.6, Kumo-Tabular, Causilo 1.5.

pub const safetensors = @import("safetensors.zig");
pub const cuda = @import("cuda.zig");
pub const metal = @import("metal.zig");
pub const compute = @import("compute.zig");
pub const csv = @import("csv.zig");
pub const df = @import("df.zig");
pub const metrics = @import("metrics.zig");
pub const preprocess = @import("preprocess.zig");
pub const classic_ml = @import("classic_ml.zig");
pub const unsupervised = @import("unsupervised.zig");
pub const lgbm = @import("lgbm.zig");
pub const xgboost = @import("xgboost.zig");
pub const catboost = @import("catboost.zig");
pub const forest = @import("forest.zig");
pub const linear = @import("linear.zig");
pub const mlp = @import("mlp.zig");
pub const prior = @import("prior.zig");
pub const tabicl = @import("tabicl.zig");
pub const tabpfn = @import("tabpfn.zig");
pub const tabpfn_v26 = @import("tabpfn_v26.zig");
pub const kumo = @import("kumo.zig");
pub const causilo = @import("causilo.zig");

test {
    _ = safetensors;
    _ = cuda;
    _ = metal;
    _ = compute;
    _ = csv;
    _ = df;
    _ = metrics;
    _ = preprocess;
    _ = classic_ml;
    _ = unsupervised;
    _ = lgbm;
    _ = xgboost;
    _ = catboost;
    _ = forest;
    _ = linear;
    _ = mlp;
    _ = prior;
    _ = tabicl;
    _ = tabpfn;
    _ = tabpfn_v26;
    _ = kumo;
    _ = causilo;
    _ = @import("io/parquet.zig");
    _ = @import("io/arrow_ipc.zig");
    _ = @import("io/ml.zig");
}
