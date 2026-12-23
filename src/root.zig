//! ztab — Pure-Zig Tabular ML & Foundation Model Engine (LightGBM, TabICL v2, TabPFN v3.5).

pub const safetensors = @import("safetensors.zig");
pub const metal = @import("metal.zig");
pub const compute = @import("compute.zig");
pub const csv = @import("csv.zig");
pub const lgbm = @import("lgbm.zig");
pub const tabicl = @import("tabicl.zig");
pub const tabpfn = @import("tabpfn.zig");
pub const tabpfn_v26 = @import("tabpfn_v26.zig");

test {
    _ = safetensors;
    _ = metal;
    _ = compute;
    _ = csv;
    _ = lgbm;
    _ = tabicl;
    _ = tabpfn;
    _ = tabpfn_v26;
}
