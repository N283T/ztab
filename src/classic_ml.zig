//! Additional pure-Zig classic ML algorithms (`zlearn` layer):
//! - `ElasticNet` / `Lasso` (exact centered Coordinate Descent in f64)
//! - `GaussianNB` (exact MLE per-class mean/var + `var_smoothing` + log-sum-exp)
//! - `KNN` (SIMD `@Vector(8, f32)` Euclidean/Manhattan + uniform/distance weights + parallel Pool)
//! - `SVC` / `SVR` (Platt SMO with linear / RBF kernels, binary & one-vs-rest multiclass)

const std = @import("std");
const Allocator = std.mem.Allocator;
const compute = @import("compute.zig");

fn isFiniteF32(v: f32) bool {
    return !std.math.isNan(v) and std.math.isFinite(v);
}

// ============================================================================
// 1. Lasso / ElasticNet (Coordinate Descent in f64 matching scikit-learn)
// ============================================================================

pub const ElasticNetParams = struct {
    alpha: f64 = 1.0,
    l1_ratio: f64 = 0.5, // 1.0 = Lasso
    max_iter: usize = 1000,
    tol: f64 = 1e-6,
};

pub const ElasticNetModel = struct {
    allocator: Allocator,
    weights: []f64,
    intercept: f64,

    pub fn deinit(self: *ElasticNetModel) void {
        self.allocator.free(self.weights);
        self.* = undefined;
    }

    pub fn predict(self: *const ElasticNetModel, x: []const f32, n_rows: usize, out: []f64) void {
        const nf = self.weights.len;
        for (0..n_rows) |r| {
            var acc = self.intercept;
            for (0..nf) |c| {
                const v = x[r * nf + c];
                if (isFiniteF32(v)) acc += @as(f64, @floatCast(v)) * self.weights[c];
            }
            out[r] = acc;
        }
    }
};

fn softThreshold(z: f64, gamma: f64) f64 {
    if (z > gamma) return z - gamma;
    if (z < -gamma) return z + gamma;
    return 0.0;
}

pub fn trainElasticNet(allocator: Allocator, x: []const f32, y: []const f64, n_rows: usize, n_feat: usize, params: ElasticNetParams) !ElasticNetModel {
    const x_mean = try allocator.alloc(f64, n_feat);
    defer allocator.free(x_mean);
    const xc = try allocator.alloc(f64, n_rows * n_feat);
    defer allocator.free(xc);
    const col_norm = try allocator.alloc(f64, n_feat);
    defer allocator.free(col_norm);

    var y_sum: f64 = 0.0;
    for (0..n_rows) |r| y_sum += y[r];
    const y_mean = if (n_rows > 0) y_sum / @as(f64, @floatFromInt(n_rows)) else 0.0;

    const yc = try allocator.alloc(f64, n_rows);
    defer allocator.free(yc);
    for (0..n_rows) |r| yc[r] = y[r] - y_mean;

    for (0..n_feat) |c| {
        var s: f64 = 0.0;
        var cnt: usize = 0;
        for (0..n_rows) |r| {
            const v = x[r * n_feat + c];
            if (isFiniteF32(v)) {
                s += @floatCast(v);
                cnt += 1;
            }
        }
        const m = if (cnt > 0) s / @as(f64, @floatFromInt(cnt)) else 0.0;
        x_mean[c] = m;
        var nrm: f64 = 0.0;
        for (0..n_rows) |r| {
            const v = x[r * n_feat + c];
            const d = if (isFiniteF32(v)) (@as(f64, @floatCast(v)) - m) else 0.0;
            xc[r * n_feat + c] = d;
            nrm += d * d;
        }
        col_norm[c] = nrm;
    }

    const w = try allocator.alloc(f64, n_feat);
    errdefer allocator.free(w);
    @memset(w, 0.0);
    const resid = try allocator.dupe(f64, yc);
    defer allocator.free(resid);

    const n_f: f64 = @floatFromInt(@max(n_rows, 1));
    const l1_pen = params.alpha * params.l1_ratio * n_f;
    const l2_pen = params.alpha * (1.0 - params.l1_ratio) * n_f;

    for (0..params.max_iter) |_| {
        var max_diff: f64 = 0.0;
        for (0..n_feat) |c| {
            const denom = col_norm[c] + l2_pen;
            if (denom <= 1e-18) continue;
            const w_old = w[c];
            var rho: f64 = 0.0;
            for (0..n_rows) |r| {
                const xval = xc[r * n_feat + c];
                rho += xval * (resid[r] + w_old * xval);
            }
            const w_new = softThreshold(rho, l1_pen) / denom;
            const dw = w_new - w_old;
            if (dw != 0.0) {
                for (0..n_rows) |r| resid[r] -= dw * xc[r * n_feat + c];
                w[c] = w_new;
                const ad = @abs(dw);
                if (ad > max_diff) max_diff = ad;
            }
        }
        if (max_diff < params.tol) break;
    }

    var intercept = y_mean;
    for (0..n_feat) |c| intercept -= x_mean[c] * w[c];
    return .{ .allocator = allocator, .weights = w, .intercept = intercept };
}

// ============================================================================
// 2. Gaussian Naive Bayes (exact match to sklearn.naive_bayes.GaussianNB)
// ============================================================================

pub const GaussianNBModel = struct {
    allocator: Allocator,
    n_classes: usize,
    n_feat: usize,
    theta: []f64, // [n_classes, n_feat]
    sigma: []f64, // [n_classes, n_feat]
    log_prior: []f64, // [n_classes]

    pub fn deinit(self: *GaussianNBModel) void {
        self.allocator.free(self.theta);
        self.allocator.free(self.sigma);
        self.allocator.free(self.log_prior);
        self.* = undefined;
    }

    pub fn predictProba(self: *const GaussianNBModel, x: []const f32, n_rows: usize, out_probs: []f64) void {
        const nc = self.n_classes;
        const nf = self.n_feat;
        var jll: [256]f64 = undefined;
        for (0..n_rows) |r| {
            var mx: f64 = -std.math.inf(f64);
            for (0..nc) |c| {
                var lp = self.log_prior[c];
                for (0..nf) |f| {
                    const v = x[r * nf + f];
                    if (!isFiniteF32(v)) continue;
                    const mu = self.theta[c * nf + f];
                    const sig = self.sigma[c * nf + f];
                    const d = @as(f64, @floatCast(v)) - mu;
                    lp -= 0.5 * (@log(2.0 * std.math.pi * sig) + (d * d) / sig);
                }
                jll[c] = lp;
                if (lp > mx) mx = lp;
            }
            var sum: f64 = 0.0;
            for (0..nc) |c| {
                const e = @exp(jll[c] - mx);
                out_probs[r * nc + c] = e;
                sum += e;
            }
            const inv = if (sum > 0.0) 1.0 / sum else 1.0 / @as(f64, @floatFromInt(nc));
            for (0..nc) |c| out_probs[r * nc + c] *= inv;
        }
    }
};

pub fn trainGaussianNB(allocator: Allocator, x: []const f32, y: []const f32, n_rows: usize, n_feat: usize, n_classes: usize, var_smoothing: f64) !GaussianNBModel {
    const theta = try allocator.alloc(f64, n_classes * n_feat);
    errdefer allocator.free(theta);
    const sigma = try allocator.alloc(f64, n_classes * n_feat);
    errdefer allocator.free(sigma);
    const log_prior = try allocator.alloc(f64, n_classes);
    errdefer allocator.free(log_prior);
    @memset(theta, 0.0);
    @memset(sigma, 0.0);

    var max_var: f64 = 0.0;
    for (0..n_feat) |f| {
        var s: f64 = 0.0;
        var cnt: usize = 0;
        for (0..n_rows) |r| {
            const v = x[r * n_feat + f];
            if (isFiniteF32(v)) {
                s += @floatCast(v);
                cnt += 1;
            }
        }
        const m = if (cnt > 0) s / @as(f64, @floatFromInt(cnt)) else 0.0;
        var vs: f64 = 0.0;
        for (0..n_rows) |r| {
            const v = x[r * n_feat + f];
            if (isFiniteF32(v)) {
                const d = @as(f64, @floatCast(v)) - m;
                vs += d * d;
            }
        }
        const v_col = if (cnt > 0) vs / @as(f64, @floatFromInt(cnt)) else 0.0;
        if (v_col > max_var) max_var = v_col;
    }
    const eps = var_smoothing * max_var;

    for (0..n_classes) |c| {
        var cnt_c: usize = 0;
        for (0..n_rows) |r| {
            const cls: usize = @min(n_classes - 1, @as(usize, @intFromFloat(@max(0.0, @round(y[r])))));
            if (cls == c) cnt_c += 1;
        }
        log_prior[c] = if (cnt_c > 0 and n_rows > 0)
            @log(@as(f64, @floatFromInt(cnt_c)) / @as(f64, @floatFromInt(n_rows)))
        else
            -1e30;
        for (0..n_feat) |f| {
            var s: f64 = 0.0;
            var cnt: usize = 0;
            for (0..n_rows) |r| {
                const cls: usize = @min(n_classes - 1, @as(usize, @intFromFloat(@max(0.0, @round(y[r])))));
                if (cls != c) continue;
                const v = x[r * n_feat + f];
                if (isFiniteF32(v)) {
                    s += @floatCast(v);
                    cnt += 1;
                }
            }
            const m = if (cnt > 0) s / @as(f64, @floatFromInt(cnt)) else 0.0;
            theta[c * n_feat + f] = m;
            var vs: f64 = 0.0;
            for (0..n_rows) |r| {
                const cls: usize = @min(n_classes - 1, @as(usize, @intFromFloat(@max(0.0, @round(y[r])))));
                if (cls != c) continue;
                const v = x[r * n_feat + f];
                if (isFiniteF32(v)) {
                    const d = @as(f64, @floatCast(v)) - m;
                    vs += d * d;
                }
            }
            sigma[c * n_feat + f] = (if (cnt > 0) vs / @as(f64, @floatFromInt(cnt)) else 0.0) + eps + 1e-15;
        }
    }
    return .{ .allocator = allocator, .n_classes = n_classes, .n_feat = n_feat, .theta = theta, .sigma = sigma, .log_prior = log_prior };
}

// ============================================================================
// 3. K-Nearest Neighbors (SIMD + parallel Pool)
// ============================================================================

pub const KnnMetric = enum(u8) { euclidean = 0, manhattan = 1 };
pub const KnnWeights = enum(u8) { uniform = 0, distance = 1 };

pub const KnnModel = struct {
    allocator: Allocator,
    x_train: []f32,
    y_train: []f32,
    n_train: usize,
    n_feat: usize,
    n_classes: usize, // 0 = regression
    k: usize,
    metric: KnnMetric,
    weights: KnnWeights,

    pub fn fit(allocator: Allocator, x: []const f32, y: []const f32, n_train: usize, n_feat: usize, n_classes: usize, k: usize, metric: KnnMetric, weights: KnnWeights) !KnnModel {
        const xt = try allocator.dupe(f32, x[0 .. n_train * n_feat]);
        errdefer allocator.free(xt);
        const yt = try allocator.dupe(f32, y[0..n_train]);
        return .{
            .allocator = allocator,
            .x_train = xt,
            .y_train = yt,
            .n_train = n_train,
            .n_feat = n_feat,
            .n_classes = n_classes,
            .k = @max(@as(usize, 1), @min(k, n_train)),
            .metric = metric,
            .weights = weights,
        };
    }

    pub fn deinit(self: *KnnModel) void {
        self.allocator.free(self.x_train);
        self.allocator.free(self.y_train);
        self.* = undefined;
    }

    fn distSimd(a: []const f32, b: []const f32, metric: KnnMetric) f32 {
        const nf = a.len;
        var i: usize = 0;
        var acc_v: @Vector(8, f32) = @splat(0.0);
        while (i + 8 <= nf) : (i += 8) {
            const va: @Vector(8, f32) = a[i..][0..8].*;
            const vb: @Vector(8, f32) = b[i..][0..8].*;
            const diff = va - vb;
            if (metric == .euclidean) {
                acc_v += diff * diff;
            } else {
                acc_v += @abs(diff);
            }
        }
        var acc: f32 = @reduce(.Add, acc_v);
        while (i < nf) : (i += 1) {
            const d = a[i] - b[i];
            acc += if (metric == .euclidean) d * d else @abs(d);
        }
        return if (metric == .euclidean) @sqrt(acc) else acc;
    }

    pub fn predict(self: *const KnnModel, x_test: []const f32, n_test: usize, out: []f64, pool: ?*compute.Pool) void {
        const out_dim: usize = if (self.n_classes > 0) self.n_classes else 1;
        const Ctx = struct {
            m: *const KnnModel,
            x_te: []const f32,
            out: []f64,
            out_dim: usize,
        };
        const runFn = struct {
            fn run(ctx: Ctx, s: usize, e: usize) void {
                const k = ctx.m.k;
                const nf = ctx.m.n_feat;
                var top_d: [256]f32 = undefined;
                var top_i: [256]usize = undefined;
                const kk = @min(k, top_d.len);
                for (s..e) |r| {
                    const q = ctx.x_te[r * nf .. (r + 1) * nf];
                    var filled: usize = 0;
                    var worst_pos: usize = 0;
                    for (0..ctx.m.n_train) |t| {
                        const d = distSimd(q, ctx.m.x_train[t * nf .. (t + 1) * nf], ctx.m.metric);
                        if (filled < kk) {
                            top_d[filled] = d;
                            top_i[filled] = t;
                            if (filled == 0 or d > top_d[worst_pos]) worst_pos = filled;
                            filled += 1;
                        } else if (d < top_d[worst_pos]) {
                            top_d[worst_pos] = d;
                            top_i[worst_pos] = t;
                            worst_pos = 0;
                            for (1..kk) |j| {
                                if (top_d[j] > top_d[worst_pos]) worst_pos = j;
                            }
                        }
                    }
                    const dst = ctx.out[r * ctx.out_dim .. (r + 1) * ctx.out_dim];
                    @memset(dst, 0.0);
                    var wsum: f64 = 0.0;
                    var exact_zero = false;
                    if (ctx.m.weights == .distance) {
                        for (0..filled) |j| {
                            if (top_d[j] == 0.0) {
                                exact_zero = true;
                                break;
                            }
                        }
                    }
                    for (0..filled) |j| {
                        const w: f64 = if (ctx.m.weights == .uniform)
                            1.0
                        else if (exact_zero)
                            (if (top_d[j] == 0.0) 1.0 else 0.0)
                        else
                            1.0 / @as(f64, @floatCast(top_d[j]));
                        const yv = ctx.m.y_train[top_i[j]];
                        if (ctx.m.n_classes > 0) {
                            const cls: usize = @min(ctx.m.n_classes - 1, @as(usize, @intFromFloat(@max(0.0, @round(yv)))));
                            dst[cls] += w;
                        } else {
                            dst[0] += w * @as(f64, @floatCast(yv));
                        }
                        wsum += w;
                    }
                    if (wsum > 0.0) {
                        for (dst) |*v| v.* /= wsum;
                    }
                }
            }
        }.run;
        const ctx = Ctx{ .m = self, .x_te = x_test, .out = out, .out_dim = out_dim };
        if (pool) |p| {
            p.parallelFor(n_test, 4, ctx, runFn);
        } else {
            runFn(ctx, 0, n_test);
        }
    }
};

// ============================================================================
// 4. Support Vector Machines: SVC (Platt SMO, binary / OvR) & SVR (Dual SMO)
// ============================================================================

pub const SvmKernel = enum(u8) { linear = 0, rbf = 1 };

pub const SvmParams = struct {
    C: f64 = 1.0,
    gamma: f64 = 0.0, // <= 0 => "scale" (1 / (n_features * var(X)))
    epsilon: f64 = 0.1, // SVR only
    kernel: SvmKernel = .rbf,
    tol: f64 = 1e-3,
    max_iter: usize = 500,
    seed: u64 = 42,
};

fn computeScaleGamma(x: []const f32, n_rows: usize, n_feat: usize) f64 {
    if (n_rows == 0 or n_feat == 0) return 1.0;
    const total = n_rows * n_feat;
    var s: f64 = 0.0;
    var cnt: usize = 0;
    for (0..total) |i| {
        if (isFiniteF32(x[i])) {
            s += @floatCast(x[i]);
            cnt += 1;
        }
    }
    const mean = if (cnt > 0) s / @as(f64, @floatFromInt(cnt)) else 0.0;
    var vs: f64 = 0.0;
    for (0..total) |i| {
        if (isFiniteF32(x[i])) {
            const d = @as(f64, @floatCast(x[i])) - mean;
            vs += d * d;
        }
    }
    const var_x = if (cnt > 0) vs / @as(f64, @floatFromInt(cnt)) else 1.0;
    const denom = @as(f64, @floatFromInt(n_feat)) * var_x;
    return if (denom > 1e-12) 1.0 / denom else 1.0;
}

fn kernelEval(a: []const f32, b: []const f32, kernel: SvmKernel, gamma: f64) f64 {
    const nf = a.len;
    var acc: f64 = 0.0;
    if (kernel == .linear) {
        for (0..nf) |i| acc += @as(f64, @floatCast(a[i])) * @as(f64, @floatCast(b[i]));
        return acc;
    }
    for (0..nf) |i| {
        const d = @as(f64, @floatCast(a[i])) - @as(f64, @floatCast(b[i]));
        acc += d * d;
    }
    return @exp(-gamma * acc);
}

const BinarySvm = struct {
    sv_x: []f32, // [n_sv, n_feat]
    coef: []f64, // alpha_i * y_i (for SVC) or alpha_i - alpha_i* (for SVR)
    b: f64,
    n_sv: usize,

    fn deinit(self: *BinarySvm, allocator: Allocator) void {
        allocator.free(self.sv_x);
        allocator.free(self.coef);
    }

    fn decisionOne(self: *const BinarySvm, x: []const f32, kernel: SvmKernel, gamma: f64) f64 {
        const nf = x.len;
        var s = self.b;
        for (0..self.n_sv) |i| {
            s += self.coef[i] * kernelEval(self.sv_x[i * nf .. (i + 1) * nf], x, kernel, gamma);
        }
        return s;
    }
};

fn trainBinarySvc(allocator: Allocator, x: []const f32, y_pm: []const f64, n_rows: usize, n_feat: usize, params: SvmParams, gamma: f64) !BinarySvm {
    const alphas = try allocator.alloc(f64, n_rows);
    defer allocator.free(alphas);
    @memset(alphas, 0.0);
    const f_cache = try allocator.alloc(f64, n_rows);
    defer allocator.free(f_cache);
    for (0..n_rows) |i| f_cache[i] = -y_pm[i];
    var b: f64 = 0.0;

    // Precompute kernel matrix when n_rows <= 2048 for fast SMO.
    var kmat: ?[]f64 = null;
    defer if (kmat) |km| allocator.free(km);
    if (n_rows <= 2048) {
        const km = try allocator.alloc(f64, n_rows * n_rows);
        for (0..n_rows) |i| {
            for (i..n_rows) |j| {
                const kv = kernelEval(x[i * n_feat .. (i + 1) * n_feat], x[j * n_feat .. (j + 1) * n_feat], params.kernel, gamma);
                km[i * n_rows + j] = kv;
                km[j * n_rows + i] = kv;
            }
        }
        kmat = km;
    }

    const C = params.C;
    const tol = params.tol;
    var rng = std.Random.DefaultPrng.init(params.seed);
    const rand = rng.random();

    for (0..params.max_iter) |_| {
        var changed: usize = 0;
        for (0..n_rows) |i| {
            const yi = y_pm[i];
            const ai = alphas[i];
            const Ei = f_cache[i];
            const r_i = Ei * yi;
            if ((r_i < -tol and ai < C) or (r_i > tol and ai > 0.0)) {
                var j = rand.intRangeLessThan(usize, 0, n_rows);
                if (j == i) j = (i + 1) % n_rows;
                const yj = y_pm[j];
                const aj = alphas[j];
                const Ej = f_cache[j];

                const L: f64 = if (yi != yj) @max(0.0, aj - ai) else @max(0.0, ai + aj - C);
                const H: f64 = if (yi != yj) @min(C, C + aj - ai) else @min(C, ai + aj);
                if (L == H) continue;

                const kii = if (kmat) |km| km[i * n_rows + i] else kernelEval(x[i * n_feat .. (i + 1) * n_feat], x[i * n_feat .. (i + 1) * n_feat], params.kernel, gamma);
                const kjj = if (kmat) |km| km[j * n_rows + j] else kernelEval(x[j * n_feat .. (j + 1) * n_feat], x[j * n_feat .. (j + 1) * n_feat], params.kernel, gamma);
                const kij = if (kmat) |km| km[i * n_rows + j] else kernelEval(x[i * n_feat .. (i + 1) * n_feat], x[j * n_feat .. (j + 1) * n_feat], params.kernel, gamma);
                const eta = 2.0 * kij - kii - kjj;
                if (eta >= -1e-12) continue;

                var aj_new = aj - yj * (Ei - Ej) / eta;
                aj_new = std.math.clamp(aj_new, L, H);
                if (@abs(aj_new - aj) < 1e-6) continue;
                const ai_new = ai + yi * yj * (aj - aj_new);

                const b1 = b - Ei - yi * (ai_new - ai) * kii - yj * (aj_new - aj) * kij;
                const b2 = b - Ej - yi * (ai_new - ai) * kij - yj * (aj_new - aj) * kjj;
                const b_new = if (ai_new > 0.0 and ai_new < C) b1 else if (aj_new > 0.0 and aj_new < C) b2 else 0.5 * (b1 + b2);

                const di = yi * (ai_new - ai);
                const dj = yj * (aj_new - aj);
                const db = b_new - b;
                if (kmat) |km| {
                    for (0..n_rows) |t| f_cache[t] += di * km[i * n_rows + t] + dj * km[j * n_rows + t] + db;
                } else {
                    for (0..n_rows) |t| {
                        const kit = kernelEval(x[i * n_feat .. (i + 1) * n_feat], x[t * n_feat .. (t + 1) * n_feat], params.kernel, gamma);
                        const kjt = kernelEval(x[j * n_feat .. (j + 1) * n_feat], x[t * n_feat .. (t + 1) * n_feat], params.kernel, gamma);
                        f_cache[t] += di * kit + dj * kjt + db;
                    }
                }
                alphas[i] = ai_new;
                alphas[j] = aj_new;
                b = b_new;
                changed += 1;
            }
        }
        if (changed == 0) break;
    }

    var n_sv: usize = 0;
    for (alphas) |a| {
        if (a > 1e-8) n_sv += 1;
    }
    const sv_x = try allocator.alloc(f32, n_sv * n_feat);
    errdefer allocator.free(sv_x);
    const coef = try allocator.alloc(f64, n_sv);
    errdefer allocator.free(coef);
    var si: usize = 0;
    for (0..n_rows) |i| {
        if (alphas[i] > 1e-8) {
            @memcpy(sv_x[si * n_feat .. (si + 1) * n_feat], x[i * n_feat .. (i + 1) * n_feat]);
            coef[si] = alphas[i] * y_pm[i];
            si += 1;
        }
    }
    return .{ .sv_x = sv_x, .coef = coef, .b = b, .n_sv = n_sv };
}

pub const SvcModel = struct {
    allocator: Allocator,
    n_classes: usize,
    n_feat: usize,
    kernel: SvmKernel,
    gamma: f64,
    clfs: []BinarySvm,

    pub fn deinit(self: *SvcModel) void {
        for (self.clfs) |*c| c.deinit(self.allocator);
        self.allocator.free(self.clfs);
        self.* = undefined;
    }

    pub fn predictProba(self: *const SvcModel, x: []const f32, n_rows: usize, out_probs: []f64) void {
        const nf = self.n_feat;
        const nc = self.n_classes;
        if (nc <= 2) {
            for (0..n_rows) |r| {
                const dec = self.clfs[0].decisionOne(x[r * nf .. (r + 1) * nf], self.kernel, self.gamma);
                const p1 = 1.0 / (1.0 + @exp(-std.math.clamp(dec * 2.0, -30.0, 30.0)));
                out_probs[r * 2 + 0] = 1.0 - p1;
                out_probs[r * 2 + 1] = p1;
            }
            return;
        }
        var scores: [256]f64 = undefined;
        for (0..n_rows) |r| {
            var mx: f64 = -std.math.inf(f64);
            for (0..nc) |c| {
                const d = self.clfs[c].decisionOne(x[r * nf .. (r + 1) * nf], self.kernel, self.gamma);
                scores[c] = d;
                if (d > mx) mx = d;
            }
            var sum: f64 = 0.0;
            for (0..nc) |c| {
                const e = @exp(std.math.clamp(scores[c] - mx, -30.0, 0.0));
                out_probs[r * nc + c] = e;
                sum += e;
            }
            const inv = if (sum > 0.0) 1.0 / sum else 1.0 / @as(f64, @floatFromInt(nc));
            for (0..nc) |c| out_probs[r * nc + c] *= inv;
        }
    }
};

pub fn trainSvc(allocator: Allocator, x: []const f32, y: []const f32, n_rows: usize, n_feat: usize, n_classes: usize, params: SvmParams) !SvcModel {
    const gamma = if (params.gamma > 0.0) params.gamma else computeScaleGamma(x, n_rows, n_feat);
    const n_clfs: usize = if (n_classes <= 2) 1 else n_classes;
    const clfs = try allocator.alloc(BinarySvm, n_clfs);
    var built: usize = 0;
    errdefer {
        for (clfs[0..built]) |*c| c.deinit(allocator);
        allocator.free(clfs);
    }
    const y_pm = try allocator.alloc(f64, n_rows);
    defer allocator.free(y_pm);
    for (0..n_clfs) |ci| {
        const target: usize = if (n_classes <= 2) 1 else ci;
        for (0..n_rows) |r| {
            const cls: usize = @min(n_classes - 1, @as(usize, @intFromFloat(@max(0.0, @round(y[r])))));
            y_pm[r] = if (cls == target) 1.0 else -1.0;
        }
        var p = params;
        p.seed = params.seed +% ci;
        clfs[ci] = try trainBinarySvc(allocator, x, y_pm, n_rows, n_feat, p, gamma);
        built += 1;
    }
    return .{ .allocator = allocator, .n_classes = n_classes, .n_feat = n_feat, .kernel = params.kernel, .gamma = gamma, .clfs = clfs };
}

pub const SvrModel = struct {
    allocator: Allocator,
    n_feat: usize,
    kernel: SvmKernel,
    gamma: f64,
    svm: BinarySvm,

    pub fn deinit(self: *SvrModel) void {
        self.svm.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn predict(self: *const SvrModel, x: []const f32, n_rows: usize, out: []f64) void {
        const nf = self.n_feat;
        for (0..n_rows) |r| out[r] = self.svm.decisionOne(x[r * nf .. (r + 1) * nf], self.kernel, self.gamma);
    }
};

pub fn trainSvr(allocator: Allocator, x: []const f32, y: []const f64, n_rows: usize, n_feat: usize, params: SvmParams) !SvrModel {
    const gamma = if (params.gamma > 0.0) params.gamma else computeScaleGamma(x, n_rows, n_feat);
    // Reduce epsilon-SVR to a 2N quadratic dual solved via coordinate descent on beta_i = alpha_i - alpha_i* in [-C, C].
    const beta = try allocator.alloc(f64, n_rows);
    defer allocator.free(beta);
    @memset(beta, 0.0);
    const f_cache = try allocator.alloc(f64, n_rows);
    defer allocator.free(f_cache);
    for (0..n_rows) |i| f_cache[i] = 0.0;

    var km: []f64 = try allocator.alloc(f64, n_rows * n_rows);
    defer allocator.free(km);
    for (0..n_rows) |i| {
        for (i..n_rows) |j| {
            const kv = kernelEval(x[i * n_feat .. (i + 1) * n_feat], x[j * n_feat .. (j + 1) * n_feat], params.kernel, gamma);
            km[i * n_rows + j] = kv;
            km[j * n_rows + i] = kv;
        }
    }

    const C = params.C;
    const eps = params.epsilon;
    var b: f64 = 0.0;
    for (0..params.max_iter) |_| {
        var max_chg: f64 = 0.0;
        for (0..n_rows) |i| {
            const kii = km[i * n_rows + i];
            if (kii <= 1e-12) continue;
            const r = y[i] - (f_cache[i] + b);
            const old = beta[i];
            const cand_pos = old + (r - eps) / kii;
            const cand_neg = old + (r + eps) / kii;
            var new_b: f64 = 0.0;
            if (cand_pos > 0.0) {
                new_b = @min(C, cand_pos);
            } else if (cand_neg < 0.0) {
                new_b = @max(-C, cand_neg);
            }
            const d = new_b - old;
            if (d != 0.0) {
                beta[i] = new_b;
                for (0..n_rows) |j| f_cache[j] += d * km[i * n_rows + j];
                const ad = @abs(d);
                if (ad > max_chg) max_chg = ad;
            }
        }
        // Update bias from mean residual of free support vectors (or all samples if none)
        var bsum: f64 = 0.0;
        var bcnt: usize = 0;
        for (0..n_rows) |i| {
            if (@abs(beta[i]) > 1e-8 and @abs(beta[i]) < C - 1e-8) {
                const shift: f64 = if (beta[i] > 0.0) eps else -eps;
                bsum += y[i] - f_cache[i] - shift;
                bcnt += 1;
            }
        }
        if (bcnt == 0) {
            for (0..n_rows) |i| bsum += y[i] - f_cache[i];
            bcnt = n_rows;
        }
        b = if (bcnt > 0) bsum / @as(f64, @floatFromInt(bcnt)) else 0.0;
        if (max_chg < params.tol) break;
    }

    var n_sv: usize = 0;
    for (beta) |bv| {
        if (@abs(bv) > 1e-8) n_sv += 1;
    }
    const sv_x = try allocator.alloc(f32, n_sv * n_feat);
    errdefer allocator.free(sv_x);
    const coef = try allocator.alloc(f64, n_sv);
    errdefer allocator.free(coef);
    var si: usize = 0;
    for (0..n_rows) |i| {
        if (@abs(beta[i]) > 1e-8) {
            @memcpy(sv_x[si * n_feat .. (si + 1) * n_feat], x[i * n_feat .. (i + 1) * n_feat]);
            coef[si] = beta[i];
            si += 1;
        }
    }
    return .{ .allocator = allocator, .n_feat = n_feat, .kernel = params.kernel, .gamma = gamma, .svm = .{ .sv_x = sv_x, .coef = coef, .b = b, .n_sv = n_sv } };
}

test "classic_ml elasticnet, gaussian_nb, knn, svc, svr" {
    const allocator = std.testing.allocator;
    // Linear y = 2*x0 - x1 + 3
    const xl = [_]f32{ 0, 0, 1, 0, 0, 1, 1, 1, 2, 1, 3, 2 };
    const yl = [_]f64{ 3, 5, 2, 4, 6, 7 };
    var en = try trainElasticNet(allocator, &xl, &yl, 6, 2, .{ .alpha = 0.001, .l1_ratio = 1.0, .max_iter = 2000, .tol = 1e-8 });
    defer en.deinit();
    var ep: [6]f64 = undefined;
    en.predict(&xl, 6, &ep);
    try std.testing.expect(@abs(ep[5] - 7.0) < 0.05);

    var svr = try trainSvr(allocator, &xl, &yl, 6, 2, .{ .C = 20.0, .epsilon = 0.05, .kernel = .linear, .max_iter = 500, .tol = 1e-5 });
    defer svr.deinit();
    svr.predict(&xl, 6, &ep);
    try std.testing.expect(@abs(ep[5] - 7.0) < 0.3);

    // Separable binary classification
    const xc = [_]f32{ -2, -2, -1, -2, -2, -1, 2, 2, 1, 2, 2, 1 };
    const yc = [_]f32{ 0, 0, 0, 1, 1, 1 };
    var nb = try trainGaussianNB(allocator, &xc, &yc, 6, 2, 2, 1e-9);
    defer nb.deinit();
    var probs: [12]f64 = undefined;
    nb.predictProba(&xc, 6, &probs);
    try std.testing.expect(probs[0] > 0.99 and probs[11] > 0.99);

    var knn = try KnnModel.fit(allocator, &xc, &yc, 6, 2, 2, 3, .euclidean, .distance);
    defer knn.deinit();
    knn.predict(&xc, 6, &probs, null);
    try std.testing.expect(probs[0] > 0.99 and probs[11] > 0.99);

    var svc = try trainSvc(allocator, &xc, &yc, 6, 2, 2, .{ .C = 5.0, .kernel = .rbf });
    defer svc.deinit();
    svc.predictProba(&xc, 6, &probs);
    try std.testing.expect(probs[0] > 0.8 and probs[11] > 0.8);
}
