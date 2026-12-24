//! NaN-safe tabular preprocessors matching `sklearn.preprocessing` conventions.
//! Includes: StandardScaler, MinMaxScaler, RobustScaler, SimpleImputer,
//! QuantileTransformer (uniform / normal via Acklam probit), OneHotEncoder,
//! TargetEncoder (smoothed Bayesian m-estimate), and PolynomialFeatures (degree=2).

const std = @import("std");
const Allocator = std.mem.Allocator;

fn isFiniteF32(v: f32) bool {
    return !std.math.isNan(v) and std.math.isFinite(v);
}

fn quantileSortedF64(sorted: []const f64, q: f64) f64 {
    if (sorted.len == 0) return 0.0;
    if (sorted.len == 1) return sorted[0];
    const pos = std.math.clamp(q, 0.0, 1.0) * @as(f64, @floatFromInt(sorted.len - 1));
    const lo: usize = @intFromFloat(@floor(pos));
    const hi: usize = @min(lo + 1, sorted.len - 1);
    const frac = pos - @as(f64, @floatFromInt(lo));
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

/// Peter Acklam's rational approximation to the inverse standard normal CDF (|err| < 1.15e-9).
pub fn probit(p_in: f64) f64 {
    const p = std.math.clamp(p_in, 1e-12, 1.0 - 1e-12);
    const a = [_]f64{ -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00 };
    const b = [_]f64{ -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01 };
    const c = [_]f64{ -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00 };
    const d = [_]f64{ 7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00 };
    const plow: f64 = 0.02425;
    const phigh: f64 = 1.0 - plow;
    if (p < plow) {
        const q = @sqrt(-2.0 * @log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    if (p <= phigh) {
        const q = p - 0.5;
        const r = q * q;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    }
    const q = @sqrt(-2.0 * @log(1.0 - p));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
}

pub const StandardScaler = struct {
    allocator: Allocator,
    mean: []f64,
    scale: []f64,

    pub fn fit(allocator: Allocator, x: []const f32, n_rows: usize, n_cols: usize) !StandardScaler {
        const mean = try allocator.alloc(f64, n_cols);
        errdefer allocator.free(mean);
        const scale = try allocator.alloc(f64, n_cols);
        errdefer allocator.free(scale);
        for (0..n_cols) |c| {
            var sum: f64 = 0.0;
            var cnt: usize = 0;
            for (0..n_rows) |r| {
                const v = x[r * n_cols + c];
                if (isFiniteF32(v)) {
                    sum += @floatCast(v);
                    cnt += 1;
                }
            }
            const m = if (cnt > 0) sum / @as(f64, @floatFromInt(cnt)) else 0.0;
            mean[c] = m;
            var vs: f64 = 0.0;
            for (0..n_rows) |r| {
                const v = x[r * n_cols + c];
                if (isFiniteF32(v)) {
                    const diff = @as(f64, @floatCast(v)) - m;
                    vs += diff * diff;
                }
            }
            const sd = if (cnt > 0) @sqrt(vs / @as(f64, @floatFromInt(cnt))) else 1.0;
            scale[c] = if (sd > 1e-12) sd else 1.0;
        }
        return .{ .allocator = allocator, .mean = mean, .scale = scale };
    }

    pub fn deinit(self: *StandardScaler) void {
        self.allocator.free(self.mean);
        self.allocator.free(self.scale);
        self.* = undefined;
    }

    pub fn transform(self: *const StandardScaler, x: []const f32, n_rows: usize, out: []f32) void {
        const nc = self.mean.len;
        for (0..n_rows) |r| {
            for (0..nc) |c| {
                const v = x[r * nc + c];
                out[r * nc + c] = if (isFiniteF32(v)) @floatCast((@as(f64, @floatCast(v)) - self.mean[c]) / self.scale[c]) else std.math.nan(f32);
            }
        }
    }

    pub fn inverseTransform(self: *const StandardScaler, x: []const f32, n_rows: usize, out: []f32) void {
        const nc = self.mean.len;
        for (0..n_rows) |r| {
            for (0..nc) |c| {
                const v = x[r * nc + c];
                out[r * nc + c] = if (isFiniteF32(v)) @floatCast(@as(f64, @floatCast(v)) * self.scale[c] + self.mean[c]) else std.math.nan(f32);
            }
        }
    }
};

pub const MinMaxScaler = struct {
    allocator: Allocator,
    data_min: []f64,
    data_range: []f64,

    pub fn fit(allocator: Allocator, x: []const f32, n_rows: usize, n_cols: usize) !MinMaxScaler {
        const dmin = try allocator.alloc(f64, n_cols);
        errdefer allocator.free(dmin);
        const drng = try allocator.alloc(f64, n_cols);
        errdefer allocator.free(drng);
        for (0..n_cols) |c| {
            var mn: f64 = std.math.inf(f64);
            var mx: f64 = -std.math.inf(f64);
            for (0..n_rows) |r| {
                const v = x[r * n_cols + c];
                if (isFiniteF32(v)) {
                    const vf: f64 = @floatCast(v);
                    if (vf < mn) mn = vf;
                    if (vf > mx) mx = vf;
                }
            }
            if (!std.math.isFinite(mn)) {
                dmin[c] = 0.0;
                drng[c] = 1.0;
            } else {
                const rng = mx - mn;
                dmin[c] = mn;
                drng[c] = if (rng > 1e-12) rng else 1.0;
            }
        }
        return .{ .allocator = allocator, .data_min = dmin, .data_range = drng };
    }

    pub fn deinit(self: *MinMaxScaler) void {
        self.allocator.free(self.data_min);
        self.allocator.free(self.data_range);
        self.* = undefined;
    }

    pub fn transform(self: *const MinMaxScaler, x: []const f32, n_rows: usize, out: []f32) void {
        const nc = self.data_min.len;
        for (0..n_rows) |r| {
            for (0..nc) |c| {
                const v = x[r * nc + c];
                out[r * nc + c] = if (isFiniteF32(v)) @floatCast((@as(f64, @floatCast(v)) - self.data_min[c]) / self.data_range[c]) else std.math.nan(f32);
            }
        }
    }

    pub fn inverseTransform(self: *const MinMaxScaler, x: []const f32, n_rows: usize, out: []f32) void {
        const nc = self.data_min.len;
        for (0..n_rows) |r| {
            for (0..nc) |c| {
                const v = x[r * nc + c];
                out[r * nc + c] = if (isFiniteF32(v)) @floatCast(@as(f64, @floatCast(v)) * self.data_range[c] + self.data_min[c]) else std.math.nan(f32);
            }
        }
    }
};

pub const RobustScaler = struct {
    allocator: Allocator,
    median: []f64,
    iqr: []f64,

    pub fn fit(allocator: Allocator, x: []const f32, n_rows: usize, n_cols: usize) !RobustScaler {
        const med = try allocator.alloc(f64, n_cols);
        errdefer allocator.free(med);
        const iqr = try allocator.alloc(f64, n_cols);
        errdefer allocator.free(iqr);
        var vals: std.ArrayList(f64) = .empty;
        defer vals.deinit(allocator);
        for (0..n_cols) |c| {
            vals.clearRetainingCapacity();
            for (0..n_rows) |r| {
                const v = x[r * n_cols + c];
                if (isFiniteF32(v)) try vals.append(allocator, @floatCast(v));
            }
            if (vals.items.len == 0) {
                med[c] = 0.0;
                iqr[c] = 1.0;
                continue;
            }
            std.mem.sort(f64, vals.items, {}, std.sort.asc(f64));
            med[c] = quantileSortedF64(vals.items, 0.50);
            const q = quantileSortedF64(vals.items, 0.75) - quantileSortedF64(vals.items, 0.25);
            iqr[c] = if (q > 1e-12) q else 1.0;
        }
        return .{ .allocator = allocator, .median = med, .iqr = iqr };
    }

    pub fn deinit(self: *RobustScaler) void {
        self.allocator.free(self.median);
        self.allocator.free(self.iqr);
        self.* = undefined;
    }

    pub fn transform(self: *const RobustScaler, x: []const f32, n_rows: usize, out: []f32) void {
        const nc = self.median.len;
        for (0..n_rows) |r| {
            for (0..nc) |c| {
                const v = x[r * nc + c];
                out[r * nc + c] = if (isFiniteF32(v)) @floatCast((@as(f64, @floatCast(v)) - self.median[c]) / self.iqr[c]) else std.math.nan(f32);
            }
        }
    }
};

pub const ImputeStrategy = enum(u8) { mean = 0, median = 1, constant = 2 };

pub const SimpleImputer = struct {
    allocator: Allocator,
    statistics: []f32,

    pub fn fit(allocator: Allocator, x: []const f32, n_rows: usize, n_cols: usize, strategy: ImputeStrategy, fill_value: f32) !SimpleImputer {
        const stats = try allocator.alloc(f32, n_cols);
        errdefer allocator.free(stats);
        var vals: std.ArrayList(f64) = .empty;
        defer vals.deinit(allocator);
        for (0..n_cols) |c| {
            if (strategy == .constant) {
                stats[c] = fill_value;
                continue;
            }
            vals.clearRetainingCapacity();
            var sum: f64 = 0.0;
            for (0..n_rows) |r| {
                const v = x[r * n_cols + c];
                if (isFiniteF32(v)) {
                    const vf: f64 = @floatCast(v);
                    try vals.append(allocator, vf);
                    sum += vf;
                }
            }
            if (vals.items.len == 0) {
                stats[c] = 0.0;
            } else if (strategy == .mean) {
                stats[c] = @floatCast(sum / @as(f64, @floatFromInt(vals.items.len)));
            } else {
                std.mem.sort(f64, vals.items, {}, std.sort.asc(f64));
                stats[c] = @floatCast(quantileSortedF64(vals.items, 0.5));
            }
        }
        return .{ .allocator = allocator, .statistics = stats };
    }

    pub fn deinit(self: *SimpleImputer) void {
        self.allocator.free(self.statistics);
        self.* = undefined;
    }

    pub fn transform(self: *const SimpleImputer, x: []const f32, n_rows: usize, out: []f32) void {
        const nc = self.statistics.len;
        for (0..n_rows) |r| {
            for (0..nc) |c| {
                const v = x[r * nc + c];
                out[r * nc + c] = if (isFiniteF32(v)) v else self.statistics[c];
            }
        }
    }
};

pub const OutputDist = enum(u8) { uniform = 0, normal = 1 };

pub const QuantileTransformer = struct {
    allocator: Allocator,
    n_cols: usize,
    n_quantiles: usize,
    dist: OutputDist,
    /// Flattened [n_cols, n_quantiles] sorted reference quantile values.
    quantiles: []f64,

    pub fn fit(allocator: Allocator, x: []const f32, n_rows: usize, n_cols: usize, max_quantiles: usize, dist: OutputDist) !QuantileTransformer {
        const nq = @max(@as(usize, 2), @min(max_quantiles, @max(n_rows, 2)));
        const quantiles = try allocator.alloc(f64, n_cols * nq);
        errdefer allocator.free(quantiles);
        var vals: std.ArrayList(f64) = .empty;
        defer vals.deinit(allocator);
        for (0..n_cols) |c| {
            vals.clearRetainingCapacity();
            for (0..n_rows) |r| {
                const v = x[r * n_cols + c];
                if (isFiniteF32(v)) try vals.append(allocator, @floatCast(v));
            }
            const dst = quantiles[c * nq .. (c + 1) * nq];
            if (vals.items.len == 0) {
                @memset(dst, 0.0);
                continue;
            }
            std.mem.sort(f64, vals.items, {}, std.sort.asc(f64));
            for (0..nq) |i| {
                const q = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(nq - 1));
                dst[i] = quantileSortedF64(vals.items, q);
            }
        }
        return .{ .allocator = allocator, .n_cols = n_cols, .n_quantiles = nq, .dist = dist, .quantiles = quantiles };
    }

    pub fn deinit(self: *QuantileTransformer) void {
        self.allocator.free(self.quantiles);
        self.* = undefined;
    }

    fn mapOne(ref: []const f64, val: f64) f64 {
        const nq = ref.len;
        if (val <= ref[0]) return 0.0;
        if (val >= ref[nq - 1]) return 1.0;
        var lo: usize = 0;
        var hi: usize = nq - 1;
        while (lo + 1 < hi) {
            const mid = lo + ((hi - lo) >> 1);
            if (ref[mid] <= val) lo = mid else hi = mid;
        }
        const span = ref[hi] - ref[lo];
        const frac = if (span > 0.0) (val - ref[lo]) / span else 0.0;
        return (@as(f64, @floatFromInt(lo)) + frac) / @as(f64, @floatFromInt(nq - 1));
    }

    pub fn transform(self: *const QuantileTransformer, x: []const f32, n_rows: usize, out: []f32) void {
        const nc = self.n_cols;
        const nq = self.n_quantiles;
        const eps: f64 = 1e-7;
        for (0..n_rows) |r| {
            for (0..nc) |c| {
                const v = x[r * nc + c];
                if (!isFiniteF32(v)) {
                    out[r * nc + c] = std.math.nan(f32);
                    continue;
                }
                const ref = self.quantiles[c * nq .. (c + 1) * nq];
                const u = mapOne(ref, @floatCast(v));
                if (self.dist == .uniform) {
                    out[r * nc + c] = @floatCast(u);
                } else {
                    const clipped = std.math.clamp(u, eps, 1.0 - eps);
                    out[r * nc + c] = @floatCast(std.math.clamp(probit(clipped), -5.199337582605575, 5.199337582605575));
                }
            }
        }
    }
};

pub const OneHotEncoder = struct {
    allocator: Allocator,
    n_cols: usize,
    /// Sorted unique category values per column.
    categories: [][]i64,
    total_out: usize,

    pub fn fit(allocator: Allocator, x: []const f32, n_rows: usize, n_cols: usize) !OneHotEncoder {
        const cats = try allocator.alloc([]i64, n_cols);
        var built: usize = 0;
        errdefer {
            for (cats[0..built]) |s| allocator.free(s);
            allocator.free(cats);
        }
        var total_out: usize = 0;
        var seen: std.AutoHashMapUnmanaged(i64, void) = .empty;
        defer seen.deinit(allocator);
        for (0..n_cols) |c| {
            seen.clearRetainingCapacity();
            for (0..n_rows) |r| {
                const v = x[r * n_cols + c];
                if (isFiniteF32(v)) try seen.put(allocator, @intFromFloat(@round(v)), {});
            }
            const arr = try allocator.alloc(i64, seen.count());
            var it = seen.keyIterator();
            var i: usize = 0;
            while (it.next()) |k| {
                arr[i] = k.*;
                i += 1;
            }
            std.mem.sort(i64, arr, {}, std.sort.asc(i64));
            cats[c] = arr;
            total_out += arr.len;
            built += 1;
        }
        return .{ .allocator = allocator, .n_cols = n_cols, .categories = cats, .total_out = total_out };
    }

    pub fn deinit(self: *OneHotEncoder) void {
        for (self.categories) |s| self.allocator.free(s);
        self.allocator.free(self.categories);
        self.* = undefined;
    }

    pub fn transform(self: *const OneHotEncoder, x: []const f32, n_rows: usize, out: []f32) void {
        @memset(out[0 .. n_rows * self.total_out], 0.0);
        for (0..n_rows) |r| {
            var off: usize = 0;
            for (0..self.n_cols) |c| {
                const cats = self.categories[c];
                const v = x[r * self.n_cols + c];
                if (isFiniteF32(v)) {
                    const key: i64 = @intFromFloat(@round(v));
                    for (cats, 0..) |cv, j| {
                        if (cv == key) {
                            out[r * self.total_out + off + j] = 1.0;
                            break;
                        }
                    }
                }
                off += cats.len;
            }
        }
    }
};

pub const TargetEncoder = struct {
    allocator: Allocator,
    n_cols: usize,
    prior: f64,
    maps: []std.AutoHashMapUnmanaged(i64, f64),

    pub fn fit(allocator: Allocator, x: []const f32, y: []const f32, n_rows: usize, n_cols: usize, smooth_m: f64) !TargetEncoder {
        var ysum: f64 = 0.0;
        for (y) |yv| ysum += @floatCast(yv);
        const prior = if (n_rows > 0) ysum / @as(f64, @floatFromInt(n_rows)) else 0.0;
        const maps = try allocator.alloc(std.AutoHashMapUnmanaged(i64, f64), n_cols);
        for (maps) |*m| m.* = .empty;
        errdefer {
            for (maps) |*m| m.deinit(allocator);
            allocator.free(maps);
        }
        const Acc = struct { sum: f64, cnt: f64 };
        var acc: std.AutoHashMapUnmanaged(i64, Acc) = .empty;
        defer acc.deinit(allocator);
        for (0..n_cols) |c| {
            acc.clearRetainingCapacity();
            for (0..n_rows) |r| {
                const v = x[r * n_cols + c];
                if (!isFiniteF32(v)) continue;
                const k: i64 = @intFromFloat(@round(v));
                const gop = try acc.getOrPut(allocator, k);
                if (!gop.found_existing) gop.value_ptr.* = .{ .sum = 0.0, .cnt = 0.0 };
                gop.value_ptr.sum += @floatCast(y[r]);
                gop.value_ptr.cnt += 1.0;
            }
            var it = acc.iterator();
            while (it.next()) |e| {
                const enc = (e.value_ptr.sum + smooth_m * prior) / (e.value_ptr.cnt + smooth_m);
                try maps[c].put(allocator, e.key_ptr.*, enc);
            }
        }
        return .{ .allocator = allocator, .n_cols = n_cols, .prior = prior, .maps = maps };
    }

    pub fn deinit(self: *TargetEncoder) void {
        for (self.maps) |*m| m.deinit(self.allocator);
        self.allocator.free(self.maps);
        self.* = undefined;
    }

    pub fn transform(self: *const TargetEncoder, x: []const f32, n_rows: usize, out: []f32) void {
        for (0..n_rows) |r| {
            for (0..self.n_cols) |c| {
                const v = x[r * self.n_cols + c];
                if (!isFiniteF32(v)) {
                    out[r * self.n_cols + c] = @floatCast(self.prior);
                } else {
                    const k: i64 = @intFromFloat(@round(v));
                    out[r * self.n_cols + c] = @floatCast(self.maps[c].get(k) orelse self.prior);
                }
            }
        }
    }
};

pub fn polynomialFeaturesDim(n_cols: usize, interaction_only: bool, include_bias: bool) usize {
    const bias: usize = if (include_bias) 1 else 0;
    const pairs: usize = if (interaction_only) (n_cols * (n_cols -| 1)) / 2 else (n_cols * (n_cols + 1)) / 2;
    return bias + n_cols + pairs;
}

pub fn polynomialFeaturesTransform(x: []const f32, n_rows: usize, n_cols: usize, interaction_only: bool, include_bias: bool, out: []f32) void {
    const out_d = polynomialFeaturesDim(n_cols, interaction_only, include_bias);
    for (0..n_rows) |r| {
        const src = x[r * n_cols .. (r + 1) * n_cols];
        var off: usize = 0;
        if (include_bias) {
            out[r * out_d + off] = 1.0;
            off += 1;
        }
        for (0..n_cols) |i| {
            out[r * out_d + off] = src[i];
            off += 1;
        }
        for (0..n_cols) |i| {
            const j_start: usize = if (interaction_only) i + 1 else i;
            for (j_start..n_cols) |j| {
                out[r * out_d + off] = src[i] * src[j];
                off += 1;
            }
        }
    }
}

test "preprocess scalers, imputer, quantile, ohe, target encoder, poly" {
    const allocator = std.testing.allocator;
    const x = [_]f32{ 1, 10, 2, std.math.nan(f32), 3, 30 };
    var out: [6]f32 = undefined;
    var imp = try SimpleImputer.fit(allocator, &x, 3, 2, .mean, 0.0);
    defer imp.deinit();
    imp.transform(&x, 3, &out);
    try std.testing.expect(@abs(out[3] - 20.0) < 1e-6);

    var ss = try StandardScaler.fit(allocator, &out, 3, 2);
    defer ss.deinit();
    var z: [6]f32 = undefined;
    var inv: [6]f32 = undefined;
    ss.transform(&out, 3, &z);
    ss.inverseTransform(&z, 3, &inv);
    try std.testing.expect(@abs(z[0] + 1.2247449) < 1e-5);
    try std.testing.expect(@abs(inv[0] - 1.0) < 1e-5);

    var mm = try MinMaxScaler.fit(allocator, &out, 3, 2);
    defer mm.deinit();
    mm.transform(&out, 3, &z);
    try std.testing.expect(@abs(z[0] - 0.0) < 1e-6);
    try std.testing.expect(@abs(z[4] - 1.0) < 1e-6);

    var rs = try RobustScaler.fit(allocator, &out, 3, 2);
    defer rs.deinit();
    rs.transform(&out, 3, &z);
    try std.testing.expect(@abs(z[2] - 0.0) < 1e-6);

    var qt = try QuantileTransformer.fit(allocator, &out, 3, 2, 10, .normal);
    defer qt.deinit();
    qt.transform(&out, 3, &z);
    try std.testing.expect(@abs(z[2] - 0.0) < 1e-5);
    try std.testing.expect(z[0] < -4.0 and z[4] > 4.0);

    const cat_x = [_]f32{ 0, 1, 2, 0 };
    var ohe = try OneHotEncoder.fit(allocator, &cat_x, 4, 1);
    defer ohe.deinit();
    try std.testing.expectEqual(@as(usize, 3), ohe.total_out);
    var oh_out: [12]f32 = undefined;
    ohe.transform(&cat_x, 4, &oh_out);
    try std.testing.expectEqual(@as(f32, 1.0), oh_out[0]);
    try std.testing.expectEqual(@as(f32, 1.0), oh_out[4]);

    const ty = [_]f32{ 0, 1, 1, 1 };
    var te = try TargetEncoder.fit(allocator, &cat_x, &ty, 4, 1, 2.0);
    defer te.deinit();
    var te_out: [4]f32 = undefined;
    te.transform(&cat_x, 4, &te_out);
    try std.testing.expect(@abs(te_out[0] - (1.0 + 1.5) / 4.0) < 1e-5);

    const px = [_]f32{ 2, 3 };
    var pout: [6]f32 = undefined;
    polynomialFeaturesTransform(&px, 1, 2, false, true, &pout);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4, 6, 9 }, &pout);
}
