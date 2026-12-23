//! Pure-Zig Linear Models: Exact Cholesky Ridge Regression & L2 Logistic / Softmax Regression
//! with train-only standardization and NaN mean-imputation.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Task = enum {
    ridge,
    logreg,
};

pub const Model = struct {
    allocator: Allocator,
    task: Task,
    num_features: usize,
    out_dim: usize, // 1 for ridge/binary, C for multiclass
    means: []f64,
    stds: []f64,
    weights: []f64, // [out_dim, num_features]
    bias: []f64, // [out_dim]

    pub fn deinit(self: *Model) void {
        self.allocator.free(self.means);
        self.allocator.free(self.stds);
        self.allocator.free(self.weights);
        self.allocator.free(self.bias);
        self.* = undefined;
    }

    pub fn predict(self: *const Model, x: []const f32, n_rows: usize, out: []f64) void {
        const f = self.num_features;
        const od = self.out_dim;
        for (0..n_rows) |r| {
            const row = x[r * f .. (r + 1) * f];
            for (0..od) |k| {
                var acc = self.bias[k];
                const wk = self.weights[k * f .. (k + 1) * f];
                for (0..f) |j| {
                    const v = row[j];
                    const z: f64 = if (std.math.isNan(v) or !std.math.isFinite(v))
                        0.0
                    else
                        (@as(f64, @floatCast(v)) - self.means[j]) / self.stds[j];
                    acc += z * wk[j];
                }
                out[r * od + k] = acc;
            }
            if (self.task == .logreg) {
                if (od == 1) {
                    out[r] = sigmoid(out[r]);
                } else {
                    const ro = out[r * od .. (r + 1) * od];
                    var m = ro[0];
                    for (ro[1..]) |v| m = @max(m, v);
                    var s: f64 = 0;
                    for (ro) |*v| {
                        v.* = @exp(v.* - m);
                        s += v.*;
                    }
                    const inv = if (s > 0) 1.0 / s else 0.0;
                    for (ro) |*v| v.* *= inv;
                }
            }
        }
    }
};

inline fn sigmoid(x: f64) f64 {
    if (x >= 0.0) {
        const z = @exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        const z = @exp(x);
        return z / (1.0 + z);
    }
}

fn fitStandardize(allocator: Allocator, x: []const f32, n_rows: usize, f: usize) !struct { means: []f64, stds: []f64, z: []f64 } {
    const means = try allocator.alloc(f64, f);
    errdefer allocator.free(means);
    const stds = try allocator.alloc(f64, f);
    errdefer allocator.free(stds);
    const z = try allocator.alloc(f64, n_rows * f);
    errdefer allocator.free(z);

    for (0..f) |j| {
        var s: f64 = 0;
        var cnt: usize = 0;
        for (0..n_rows) |r| {
            const v = x[r * f + j];
            if (!std.math.isNan(v) and std.math.isFinite(v)) {
                s += @floatCast(v);
                cnt += 1;
            }
        }
        const mean = if (cnt > 0) s / @as(f64, @floatFromInt(cnt)) else 0.0;
        var vs: f64 = 0;
        for (0..n_rows) |r| {
            const v = x[r * f + j];
            if (!std.math.isNan(v) and std.math.isFinite(v)) {
                const d = @as(f64, @floatCast(v)) - mean;
                vs += d * d;
            }
        }
        const sd_raw = if (cnt > 0) @sqrt(vs / @as(f64, @floatFromInt(cnt))) else 1.0;
        const sd = if (sd_raw > 1e-12) sd_raw else 1.0;
        means[j] = mean;
        stds[j] = sd;
        for (0..n_rows) |r| {
            const v = x[r * f + j];
            z[r * f + j] = if (std.math.isNan(v) or !std.math.isFinite(v))
                0.0
            else
                (@as(f64, @floatCast(v)) - mean) / sd;
        }
    }
    return .{ .means = means, .stds = stds, .z = z };
}

fn solveCholesky(allocator: Allocator, a_in: []const f64, b_in: []const f64, n: usize, out: []f64) !void {
    const L = try allocator.alloc(f64, n * n);
    defer allocator.free(L);

    var jitter: f64 = 0.0;
    while (true) {
        @memset(L, 0.0);
        var ok = true;
        for (0..n) |i| {
            for (0..i + 1) |j| {
                var sum = a_in[i * n + j];
                if (i == j) sum += jitter;
                for (0..j) |k| sum -= L[i * n + k] * L[j * n + k];
                if (i == j) {
                    if (sum <= 1e-15) {
                        ok = false;
                        break;
                    }
                    L[i * n + j] = @sqrt(sum);
                } else {
                    L[i * n + j] = sum / L[j * n + j];
                }
            }
            if (!ok) break;
        }
        if (ok) break;
        jitter = if (jitter == 0.0) 1e-10 else jitter * 10.0;
        if (jitter > 1.0) return error.MatrixNotPositiveDefinite;
    }

    const y = try allocator.alloc(f64, n);
    defer allocator.free(y);
    for (0..n) |i| {
        var s = b_in[i];
        for (0..i) |k| s -= L[i * n + k] * y[k];
        y[i] = s / L[i * n + i];
    }
    var ii: usize = n;
    while (ii > 0) {
        ii -= 1;
        var s = y[ii];
        for (ii + 1..n) |k| s -= L[k * n + ii] * out[k];
        out[ii] = s / L[ii * n + ii];
    }
}

pub fn trainRidge(allocator: Allocator, x: []const f32, y: []const f64, n_rows: usize, f: usize, alpha: f64) !Model {
    const std_res = try fitStandardize(allocator, x, n_rows, f);
    defer allocator.free(std_res.z);
    errdefer allocator.free(std_res.means);
    errdefer allocator.free(std_res.stds);

    var y_mean: f64 = 0;
    for (y[0..n_rows]) |v| y_mean += v;
    y_mean = if (n_rows > 0) y_mean / @as(f64, @floatFromInt(n_rows)) else 0.0;

    const ata = try allocator.alloc(f64, f * f);
    defer allocator.free(ata);
    @memset(ata, 0.0);
    const atb = try allocator.alloc(f64, f);
    defer allocator.free(atb);
    @memset(atb, 0.0);

    for (0..n_rows) |r| {
        const zr = std_res.z[r * f .. (r + 1) * f];
        const yc = y[r] - y_mean;
        for (0..f) |i| {
            const zi = zr[i];
            atb[i] += zi * yc;
            for (0..i + 1) |j| ata[i * f + j] += zi * zr[j];
        }
    }
    for (0..f) |i| {
        ata[i * f + i] += @max(alpha, 1e-12);
        for (0..i) |j| ata[j * f + i] = ata[i * f + j];
    }

    const weights = try allocator.alloc(f64, f);
    errdefer allocator.free(weights);
    try solveCholesky(allocator, ata, atb, f, weights);

    const bias = try allocator.alloc(f64, 1);
    bias[0] = y_mean;

    return .{
        .allocator = allocator,
        .task = .ridge,
        .num_features = f,
        .out_dim = 1,
        .means = std_res.means,
        .stds = std_res.stds,
        .weights = weights,
        .bias = bias,
    };
}

pub fn trainLogreg(allocator: Allocator, x: []const f32, y: []const f64, n_rows: usize, f: usize, num_class: usize, alpha: f64, max_iters: usize) !Model {
    const std_res = try fitStandardize(allocator, x, n_rows, f);
    defer allocator.free(std_res.z);
    errdefer allocator.free(std_res.means);
    errdefer allocator.free(std_res.stds);

    const od: usize = if (num_class <= 2) 1 else num_class;
    const weights = try allocator.alloc(f64, od * f);
    errdefer allocator.free(weights);
    @memset(weights, 0.0);
    const bias = try allocator.alloc(f64, od);
    errdefer allocator.free(bias);
    @memset(bias, 0.0);

    const g_w = try allocator.alloc(f64, od * f);
    defer allocator.free(g_w);
    const g_b = try allocator.alloc(f64, od);
    defer allocator.free(g_b);
    const y_w = try allocator.alloc(f64, od * f);
    defer allocator.free(y_w);
    const y_b = try allocator.alloc(f64, od);
    defer allocator.free(y_b);
    const prev_w = try allocator.alloc(f64, od * f);
    defer allocator.free(prev_w);
    const prev_b = try allocator.alloc(f64, od);
    defer allocator.free(prev_b);
    const logits = try allocator.alloc(f64, od);
    defer allocator.free(logits);
    const probs = try allocator.alloc(f64, od);
    defer allocator.free(probs);

    @memcpy(y_w, weights);
    @memcpy(y_b, bias);

    const inv_n = 1.0 / @as(f64, @floatFromInt(@max(@as(usize, 1), n_rows)));
    const reg = alpha * inv_n;

    var step_size: f64 = 1.0;
    var t: f64 = 1.0;

    const evalObjGrad = struct {
        fn call(
            z: []const f64,
            yy: []const f64,
            nr: usize,
            nf: usize,
            dim: usize,
            reg_c: f64,
            w: []const f64,
            b: []const f64,
            gw: []f64,
            gb: []f64,
            lg: []f64,
            pr: []f64,
        ) f64 {
            @memset(gw, 0.0);
            @memset(gb, 0.0);
            var loss: f64 = 0.0;
            const scale = 1.0 / @as(f64, @floatFromInt(@max(@as(usize, 1), nr)));
            for (0..nr) |r| {
                const zr = z[r * nf .. (r + 1) * nf];
                if (dim == 1) {
                    var s = b[0];
                    for (0..nf) |j| s += zr[j] * w[j];
                    const p = sigmoid(s);
                    const tgt: f64 = if (yy[r] > 0.5) 1.0 else 0.0;
                    loss += -(tgt * @log(@max(p, 1e-15)) + (1.0 - tgt) * @log(@max(1.0 - p, 1e-15)));
                    const diff = (p - tgt) * scale;
                    gb[0] += diff;
                    for (0..nf) |j| gw[j] += diff * zr[j];
                } else {
                    var m: f64 = -std.math.inf(f64);
                    for (0..dim) |k| {
                        var s = b[k];
                        const wk = w[k * nf .. (k + 1) * nf];
                        for (0..nf) |j| s += zr[j] * wk[j];
                        lg[k] = s;
                        if (s > m) m = s;
                    }
                    var es: f64 = 0.0;
                    for (0..dim) |k| {
                        pr[k] = @exp(lg[k] - m);
                        es += pr[k];
                    }
                    const tgt_k = @min(@as(usize, @intFromFloat(@round(yy[r]))), dim - 1);
                    loss += -@log(@max(pr[tgt_k] / es, 1e-15));
                    for (0..dim) |k| {
                        const p = pr[k] / es;
                        const diff = (p - (if (k == tgt_k) @as(f64, 1.0) else 0.0)) * scale;
                        gb[k] += diff;
                        const gwk = gw[k * nf .. (k + 1) * nf];
                        for (0..nf) |j| gwk[j] += diff * zr[j];
                    }
                }
            }
            loss *= scale;
            for (0..dim * nf) |i| {
                loss += 0.5 * reg_c * w[i] * w[i];
                gw[i] += reg_c * w[i];
            }
            return loss;
        }
    }.call;

    const evalObjOnly = struct {
        fn call(z: []const f64, yy: []const f64, nr: usize, nf: usize, dim: usize, reg_c: f64, w: []const f64, b: []const f64, lg: []f64) f64 {
            var loss: f64 = 0.0;
            const scale = 1.0 / @as(f64, @floatFromInt(@max(@as(usize, 1), nr)));
            for (0..nr) |r| {
                const zr = z[r * nf .. (r + 1) * nf];
                if (dim == 1) {
                    var s = b[0];
                    for (0..nf) |j| s += zr[j] * w[j];
                    const p = sigmoid(s);
                    const tgt: f64 = if (yy[r] > 0.5) 1.0 else 0.0;
                    loss += -(tgt * @log(@max(p, 1e-15)) + (1.0 - tgt) * @log(@max(1.0 - p, 1e-15)));
                } else {
                    var m: f64 = -std.math.inf(f64);
                    for (0..dim) |k| {
                        var s = b[k];
                        const wk = w[k * nf .. (k + 1) * nf];
                        for (0..nf) |j| s += zr[j] * wk[j];
                        lg[k] = s;
                        if (s > m) m = s;
                    }
                    var es: f64 = 0.0;
                    for (0..dim) |k| es += @exp(lg[k] - m);
                    const tgt_k = @min(@as(usize, @intFromFloat(@round(yy[r]))), dim - 1);
                    loss += -(lg[tgt_k] - m - @log(es));
                }
            }
            loss *= scale;
            for (0..dim * nf) |i| loss += 0.5 * reg_c * w[i] * w[i];
            return loss;
        }
    }.call;

    const iters = if (max_iters == 0) 500 else max_iters;
    for (0..iters) |_| {
        const f_y = evalObjGrad(std_res.z, y, n_rows, f, od, reg, y_w, y_b, g_w, g_b, logits, probs);
        var gnorm2: f64 = 0.0;
        for (g_w) |v| gnorm2 += v * v;
        for (g_b) |v| gnorm2 += v * v;
        if (@sqrt(gnorm2) < 1e-7) break;

        @memcpy(prev_w, weights);
        @memcpy(prev_b, bias);

        var ls: usize = 0;
        var accepted = false;
        while (ls < 30) : (ls += 1) {
            for (0..od * f) |i| weights[i] = y_w[i] - step_size * g_w[i];
            for (0..od) |i| bias[i] = y_b[i] - step_size * g_b[i];
            const f_new = evalObjOnly(std_res.z, y, n_rows, f, od, reg, weights, bias, logits);
            if (f_new <= f_y - 0.5 * step_size * gnorm2 + 1e-12) {
                accepted = true;
                break;
            }
            step_size *= 0.5;
        }
        if (!accepted) break;

        const t_next = 0.5 * (1.0 + @sqrt(1.0 + 4.0 * t * t));
        const beta = (t - 1.0) / t_next;
        for (0..od * f) |i| y_w[i] = weights[i] + beta * (weights[i] - prev_w[i]);
        for (0..od) |i| y_b[i] = bias[i] + beta * (bias[i] - prev_b[i]);
        t = t_next;
        step_size *= 1.1;
    }

    return .{
        .allocator = allocator,
        .task = .logreg,
        .num_features = f,
        .out_dim = od,
        .means = std_res.means,
        .stds = std_res.stds,
        .weights = weights,
        .bias = bias,
    };
}

test "ridge exact recovery and logreg binary/multiclass classification" {
    const allocator = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(99);
    const rand = rng.random();

    const n: usize = 120;
    const f: usize = 3;
    const x = try allocator.alloc(f32, n * f);
    defer allocator.free(x);
    const y_reg = try allocator.alloc(f64, n);
    defer allocator.free(y_reg);
    const y_bin = try allocator.alloc(f64, n);
    defer allocator.free(y_bin);
    const y_mc = try allocator.alloc(f64, n);
    defer allocator.free(y_mc);

    for (0..n) |r| {
        const a = (rand.float(f32) - 0.5) * 4.0;
        const b = (rand.float(f32) - 0.5) * 4.0;
        const c = (rand.float(f32) - 0.5) * 4.0;
        x[r * f + 0] = a;
        x[r * f + 1] = b;
        x[r * f + 2] = c;
        y_reg[r] = 1.0 + 3.0 * a - 2.0 * b + 0.5 * c;
        y_bin[r] = if (a + b > 0.0) 1.0 else 0.0;
        y_mc[r] = if (a < -0.5) 0.0 else if (a > 0.5) 2.0 else 1.0;
    }

    var ridge = try trainRidge(allocator, x, y_reg, n, f, 1e-4);
    defer ridge.deinit();
    const pr = try allocator.alloc(f64, n);
    defer allocator.free(pr);
    ridge.predict(x, n, pr);
    var max_err: f64 = 0;
    for (0..n) |r| max_err = @max(max_err, @abs(pr[r] - y_reg[r]));
    try std.testing.expect(max_err < 1e-3);

    var lr_bin = try trainLogreg(allocator, x, y_bin, n, f, 2, 0.1, 400);
    defer lr_bin.deinit();
    lr_bin.predict(x, n, pr);
    var ok: usize = 0;
    for (0..n) |r| {
        const pred: f64 = if (pr[r] >= 0.5) 1.0 else 0.0;
        if (pred == y_bin[r]) ok += 1;
    }
    try std.testing.expect(ok >= 115);

    var lr_mc = try trainLogreg(allocator, x, y_mc, n, f, 3, 0.1, 400);
    defer lr_mc.deinit();
    const pmc = try allocator.alloc(f64, n * 3);
    defer allocator.free(pmc);
    lr_mc.predict(x, n, pmc);
    ok = 0;
    for (0..n) |r| {
        var best: usize = 0;
        for (1..3) |k| if (pmc[r * 3 + k] > pmc[r * 3 + best]) {
            best = k;
        };
        if (best == @as(usize, @intFromFloat(y_mc[r]))) ok += 1;
    }
    try std.testing.expect(ok >= 115);
}
