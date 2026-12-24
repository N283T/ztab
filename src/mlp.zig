//! Pure-Zig Trainable Tabular ResNet-MLP (Standardize + Missingness Indicators + LayerNorm + SiLU + AdamW).
//! Supports MSE regression, binary cross-entropy, and multiclass cross-entropy with full analytical backprop.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Objective = enum {
    regression,
    binary,
    multiclass,
};

pub const TrainParams = struct {
    objective: Objective = .regression,
    num_class: usize = 1,
    hidden_dim: usize = 128,
    n_blocks: usize = 2,
    epochs: usize = 100,
    batch_size: usize = 64,
    lr: f64 = 3e-3,
    weight_decay: f64 = 1e-4,
    seed: u64 = 42,
};

const ParamBuf = struct {
    w: []f32,
    g: []f32,
    m: []f32,
    v: []f32,

    fn init(allocator: Allocator, n: usize) !ParamBuf {
        const w = try allocator.alloc(f32, n);
        errdefer allocator.free(w);
        const g = try allocator.alloc(f32, n);
        errdefer allocator.free(g);
        const m = try allocator.alloc(f32, n);
        errdefer allocator.free(m);
        const v = try allocator.alloc(f32, n);
        errdefer allocator.free(v);
        @memset(w, 0.0);
        @memset(g, 0.0);
        @memset(m, 0.0);
        @memset(v, 0.0);
        return .{ .w = w, .g = g, .m = m, .v = v };
    }

    fn deinit(self: ParamBuf, allocator: Allocator) void {
        allocator.free(self.w);
        allocator.free(self.g);
        allocator.free(self.m);
        allocator.free(self.v);
    }

    fn zeroGrad(self: ParamBuf) void {
        @memset(self.g, 0.0);
    }

    fn adamwStep(self: ParamBuf, lr: f32, wd: f32, bc1: f32, bc2: f32, use_wd: bool) void {
        const b1: f32 = 0.9;
        const b2: f32 = 0.999;
        const eps: f32 = 1e-8;
        for (0..self.w.len) |i| {
            const gi = self.g[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi;
            const mh = self.m[i] / bc1;
            const vh = self.v[i] / bc2;
            if (use_wd) self.w[i] -= lr * wd * self.w[i];
            self.w[i] -= lr * mh / (@sqrt(vh) + eps);
        }
    }
};

const ResBlock = struct {
    ln_w: ParamBuf,
    ln_b: ParamBuf,
    fc1_w: ParamBuf,
    fc1_b: ParamBuf,
    fc2_w: ParamBuf,
    fc2_b: ParamBuf,

    fn deinit(self: ResBlock, allocator: Allocator) void {
        self.ln_w.deinit(allocator);
        self.ln_b.deinit(allocator);
        self.fc1_w.deinit(allocator);
        self.fc1_b.deinit(allocator);
        self.fc2_w.deinit(allocator);
        self.fc2_b.deinit(allocator);
    }
};

pub const Model = struct {
    allocator: Allocator,
    objective: Objective,
    num_features: usize,
    hidden_dim: usize,
    out_dim: usize,
    means: []f32,
    stds: []f32,
    y_mean: f64,
    y_std: f64,
    in_w: []f32, // [H, 2F]
    in_b: []f32, // [H]
    blocks: []ResBlockParams,
    out_ln_w: []f32,
    out_ln_b: []f32,
    out_w: []f32, // [O, H]
    out_b: []f32, // [O]

    pub const ResBlockParams = struct {
        ln_w: []f32,
        ln_b: []f32,
        fc1_w: []f32,
        fc1_b: []f32,
        fc2_w: []f32,
        fc2_b: []f32,

        fn deinit(self: ResBlockParams, allocator: Allocator) void {
            allocator.free(self.ln_w);
            allocator.free(self.ln_b);
            allocator.free(self.fc1_w);
            allocator.free(self.fc1_b);
            allocator.free(self.fc2_w);
            allocator.free(self.fc2_b);
        }
    };

    pub fn deinit(self: *Model) void {
        self.allocator.free(self.means);
        self.allocator.free(self.stds);
        self.allocator.free(self.in_w);
        self.allocator.free(self.in_b);
        for (self.blocks) |b| b.deinit(self.allocator);
        self.allocator.free(self.blocks);
        self.allocator.free(self.out_ln_w);
        self.allocator.free(self.out_ln_b);
        self.allocator.free(self.out_w);
        self.allocator.free(self.out_b);
        self.* = undefined;
    }

    pub fn predict(self: *const Model, x: []const f32, n_rows: usize, out: []f64) void {
        const f = self.num_features;
        const in_dim = 2 * f;
        const h = self.hidden_dim;
        const od = self.out_dim;

        const xin = self.allocator.alloc(f32, in_dim) catch @panic("OOM");
        defer self.allocator.free(xin);
        const cur = self.allocator.alloc(f32, h) catch @panic("OOM");
        defer self.allocator.free(cur);
        const norm = self.allocator.alloc(f32, h) catch @panic("OOM");
        defer self.allocator.free(norm);
        const hid = self.allocator.alloc(f32, h) catch @panic("OOM");
        defer self.allocator.free(hid);
        const logits = self.allocator.alloc(f32, od) catch @panic("OOM");
        defer self.allocator.free(logits);

        for (0..n_rows) |r| {
            for (0..f) |j| {
                const v = x[r * f + j];
                if (std.math.isNan(v) or !std.math.isFinite(v)) {
                    xin[j] = 0.0;
                    xin[f + j] = 1.0;
                } else {
                    xin[j] = (v - self.means[j]) / self.stds[j];
                    xin[f + j] = 0.0;
                }
            }
            linearFwd1(xin, self.in_w, self.in_b, cur, h, in_dim);
            for (self.blocks) |bk| {
                layerNormFwd1(cur, bk.ln_w, bk.ln_b, norm, h);
                linearFwd1(norm, bk.fc1_w, bk.fc1_b, hid, h, h);
                for (hid) |*v| v.* = silu(v.*);
                linearFwdAdd1(hid, bk.fc2_w, bk.fc2_b, cur, h, h);
            }
            layerNormFwd1(cur, self.out_ln_w, self.out_ln_b, norm, h);
            linearFwd1(norm, self.out_w, self.out_b, logits, od, h);

            switch (self.objective) {
                .regression => out[r] = @as(f64, logits[0]) * self.y_std + self.y_mean,
                .binary => out[r] = sigmoid(@as(f64, logits[0])),
                .multiclass => {
                    var m: f32 = logits[0];
                    for (logits[1..]) |v| m = @max(m, v);
                    var s: f64 = 0.0;
                    for (0..od) |k| {
                        const ev = @exp(@as(f64, logits[k] - m));
                        out[r * od + k] = ev;
                        s += ev;
                    }
                    const inv = if (s > 0) 1.0 / s else 0.0;
                    for (0..od) |k| out[r * od + k] *= inv;
                },
            }
        }
    }
};

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn sigmoid(x: f64) f64 {
    if (x >= 0.0) {
        const z = @exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        const z = @exp(x);
        return z / (1.0 + z);
    }
}

const V8 = @Vector(8, f32);

fn linearFwd1(x: []const f32, w: []const f32, b: []const f32, y: []f32, out_d: usize, in_d: usize) void {
    for (0..out_d) |i| {
        const wi = w[i * in_d .. (i + 1) * in_d];
        var vsum: V8 = @splat(0.0);
        var j: usize = 0;
        while (j + 8 <= in_d) : (j += 8) {
            const vw: V8 = wi[j..][0..8].*;
            const vx: V8 = x[j..][0..8].*;
            vsum += vw * vx;
        }
        var acc: f32 = b[i] + @reduce(.Add, vsum);
        while (j < in_d) : (j += 1) acc += wi[j] * x[j];
        y[i] = acc;
    }
}

fn linearFwdAdd1(x: []const f32, w: []const f32, b: []const f32, y: []f32, out_d: usize, in_d: usize) void {
    for (0..out_d) |i| {
        const wi = w[i * in_d .. (i + 1) * in_d];
        var vsum: V8 = @splat(0.0);
        var j: usize = 0;
        while (j + 8 <= in_d) : (j += 8) {
            const vw: V8 = wi[j..][0..8].*;
            const vx: V8 = x[j..][0..8].*;
            vsum += vw * vx;
        }
        var acc: f32 = b[i] + @reduce(.Add, vsum);
        while (j < in_d) : (j += 1) acc += wi[j] * x[j];
        y[i] += acc;
    }
}

fn linearBwdV8(d_out: []const f32, w: []const f32, w_g: []f32, b_g: []f32, act: []const f32, d_in: []f32, out_d: usize, in_d: usize) void {
    @memset(d_in[0..in_d], 0.0);
    for (0..out_d) |i| {
        const di = d_out[i];
        b_g[i] += di;
        const vdi: V8 = @splat(di);
        const wi = w[i * in_d .. (i + 1) * in_d];
        const gi = w_g[i * in_d .. (i + 1) * in_d];
        var j: usize = 0;
        while (j + 8 <= in_d) : (j += 8) {
            const va: V8 = act[j..][0..8].*;
            const vw: V8 = wi[j..][0..8].*;
            const vg: V8 = gi[j..][0..8].*;
            const vd: V8 = d_in[j..][0..8].*;
            gi[j..][0..8].* = vg + vdi * va;
            d_in[j..][0..8].* = vd + vdi * vw;
        }
        while (j < in_d) : (j += 1) {
            gi[j] += di * act[j];
            d_in[j] += di * wi[j];
        }
    }
}

fn layerNormFwd1(x: []const f32, w: []const f32, b: []const f32, y: []f32, d: usize) void {
    var mean: f32 = 0;
    for (x[0..d]) |v| mean += v;
    mean /= @as(f32, @floatFromInt(d));
    var vsum: f32 = 0;
    for (x[0..d]) |v| {
        const diff = v - mean;
        vsum += diff * diff;
    }
    const inv_std = 1.0 / @sqrt(vsum / @as(f32, @floatFromInt(d)) + 1e-5);
    for (0..d) |i| y[i] = (x[i] - mean) * inv_std * w[i] + b[i];
}

fn initKaiming(w: []f32, in_d: usize, rng: std.Random) void {
    const scale: f32 = @sqrt(2.0 / @as(f32, @floatFromInt(@max(@as(usize, 1), in_d))));
    for (w) |*v| v.* = @as(f32, @floatCast(rng.floatNorm(f64))) * scale;
}

pub fn train(
    allocator: Allocator,
    x: []const f32,
    y: []const f64,
    n_rows: usize,
    n_features: usize,
    params: TrainParams,
) !Model {
    const f = n_features;
    const in_dim = 2 * f;
    const h = @max(@as(usize, 8), params.hidden_dim);
    const od: usize = if (params.objective == .multiclass) @max(@as(usize, 2), params.num_class) else 1;
    const nb = params.n_blocks;

    // Fit standardization on train features
    const means = try allocator.alloc(f32, f);
    errdefer allocator.free(means);
    const stds = try allocator.alloc(f32, f);
    errdefer allocator.free(stds);
    const x_enc = try allocator.alloc(f32, n_rows * in_dim);
    defer allocator.free(x_enc);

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
        const m: f64 = if (cnt > 0) s / @as(f64, @floatFromInt(cnt)) else 0.0;
        var vs: f64 = 0;
        for (0..n_rows) |r| {
            const v = x[r * f + j];
            if (!std.math.isNan(v) and std.math.isFinite(v)) {
                const d = @as(f64, @floatCast(v)) - m;
                vs += d * d;
            }
        }
        const sd_raw = if (cnt > 0) @sqrt(vs / @as(f64, @floatFromInt(cnt))) else 1.0;
        const sd: f64 = if (sd_raw > 1e-8) sd_raw else 1.0;
        means[j] = @floatCast(m);
        stds[j] = @floatCast(sd);
        for (0..n_rows) |r| {
            const v = x[r * f + j];
            if (std.math.isNan(v) or !std.math.isFinite(v)) {
                x_enc[r * in_dim + j] = 0.0;
                x_enc[r * in_dim + f + j] = 1.0;
            } else {
                x_enc[r * in_dim + j] = @floatCast((@as(f64, @floatCast(v)) - m) / sd);
                x_enc[r * in_dim + f + j] = 0.0;
            }
        }
    }

    // Target normalization for regression
    var y_mean: f64 = 0.0;
    var y_std: f64 = 1.0;
    if (params.objective == .regression and n_rows > 0) {
        for (y[0..n_rows]) |v| y_mean += v;
        y_mean /= @as(f64, @floatFromInt(n_rows));
        var vs: f64 = 0;
        for (y[0..n_rows]) |v| {
            const d = v - y_mean;
            vs += d * d;
        }
        const s = @sqrt(vs / @as(f64, @floatFromInt(n_rows)));
        if (s > 1e-8) y_std = s;
    }

    var prng = std.Random.DefaultPrng.init(params.seed);
    const rng = prng.random();

    const in_w = try ParamBuf.init(allocator, h * in_dim);
    defer in_w.deinit(allocator);
    initKaiming(in_w.w, in_dim, rng);
    const in_b = try ParamBuf.init(allocator, h);
    defer in_b.deinit(allocator);

    const blocks = try allocator.alloc(ResBlock, nb);
    defer {
        for (blocks) |bk| bk.deinit(allocator);
        allocator.free(blocks);
    }
    for (0..nb) |bi| {
        const ln_w = try ParamBuf.init(allocator, h);
        @memset(ln_w.w, 1.0);
        const ln_b = try ParamBuf.init(allocator, h);
        const fc1_w = try ParamBuf.init(allocator, h * h);
        initKaiming(fc1_w.w, h, rng);
        const fc1_b = try ParamBuf.init(allocator, h);
        const fc2_w = try ParamBuf.init(allocator, h * h);
        initKaiming(fc2_w.w, h, rng);
        for (fc2_w.w) |*v| v.* *= 0.25; // stable residual init
        const fc2_b = try ParamBuf.init(allocator, h);
        blocks[bi] = .{ .ln_w = ln_w, .ln_b = ln_b, .fc1_w = fc1_w, .fc1_b = fc1_b, .fc2_w = fc2_w, .fc2_b = fc2_b };
    }

    const out_ln_w = try ParamBuf.init(allocator, h);
    defer out_ln_w.deinit(allocator);
    @memset(out_ln_w.w, 1.0);
    const out_ln_b = try ParamBuf.init(allocator, h);
    defer out_ln_b.deinit(allocator);
    const out_w = try ParamBuf.init(allocator, od * h);
    defer out_w.deinit(allocator);
    initKaiming(out_w.w, h, rng);
    const out_b = try ParamBuf.init(allocator, od);
    defer out_b.deinit(allocator);

    // Per-sample activation buffers for exact analytical backprop
    const act_in = try allocator.alloc(f32, h);
    defer allocator.free(act_in);
    const b_x = try allocator.alloc(f32, (nb + 1) * h);
    defer allocator.free(b_x);
    const b_norm = try allocator.alloc(f32, (nb + 1) * h);
    defer allocator.free(b_norm);
    const b_xhat = try allocator.alloc(f32, (nb + 1) * h);
    defer allocator.free(b_xhat);
    const b_invstd = try allocator.alloc(f32, nb + 1);
    defer allocator.free(b_invstd);
    const b_pre = try allocator.alloc(f32, nb * h);
    defer allocator.free(b_pre);
    const b_hid = try allocator.alloc(f32, nb * h);
    defer allocator.free(b_hid);

    const logits = try allocator.alloc(f32, od);
    defer allocator.free(logits);
    const d_logits = try allocator.alloc(f32, od);
    defer allocator.free(d_logits);
    const d_cur = try allocator.alloc(f32, h);
    defer allocator.free(d_cur);
    const d_norm = try allocator.alloc(f32, h);
    defer allocator.free(d_norm);
    const d_hid = try allocator.alloc(f32, h);
    defer allocator.free(d_hid);

    const order = try allocator.alloc(usize, n_rows);
    defer allocator.free(order);
    for (0..n_rows) |r| order[r] = r;

    const bs = @max(@as(usize, 1), @min(params.batch_size, n_rows));
    const steps_per_epoch = (n_rows + bs - 1) / bs;
    const total_steps = params.epochs * steps_per_epoch;
    var step: usize = 0;

    for (0..params.epochs) |_| {
        rng.shuffle(usize, order);
        var b0: usize = 0;
        while (b0 < n_rows) : (b0 += bs) {
            const b1 = @min(b0 + bs, n_rows);
            const bcnt: f32 = @floatFromInt(b1 - b0);
            const inv_b: f32 = 1.0 / bcnt;

            in_w.zeroGrad();
            in_b.zeroGrad();
            for (blocks) |bk| {
                bk.ln_w.zeroGrad();
                bk.ln_b.zeroGrad();
                bk.fc1_w.zeroGrad();
                bk.fc1_b.zeroGrad();
                bk.fc2_w.zeroGrad();
                bk.fc2_b.zeroGrad();
            }
            out_ln_w.zeroGrad();
            out_ln_b.zeroGrad();
            out_w.zeroGrad();
            out_b.zeroGrad();

            for (order[b0..b1]) |r| {
                const xr = x_enc[r * in_dim .. (r + 1) * in_dim];
                // Forward
                linearFwd1(xr, in_w.w, in_b.w, b_x[0..h], h, in_dim);

                for (0..nb) |bi| {
                    const bk = blocks[bi];
                    const cur = b_x[bi * h .. (bi + 1) * h];
                    const nxt = b_x[(bi + 1) * h .. (bi + 2) * h];
                    const nm = b_norm[bi * h .. (bi + 1) * h];
                    const xh = b_xhat[bi * h .. (bi + 1) * h];
                    var mean: f32 = 0;
                    for (cur) |v| mean += v;
                    mean /= @as(f32, @floatFromInt(h));
                    var vs: f32 = 0;
                    for (cur) |v| {
                        const d = v - mean;
                        vs += d * d;
                    }
                    const inv_s = 1.0 / @sqrt(vs / @as(f32, @floatFromInt(h)) + 1e-5);
                    b_invstd[bi] = inv_s;
                    for (0..h) |i| {
                        xh[i] = (cur[i] - mean) * inv_s;
                        nm[i] = xh[i] * bk.ln_w.w[i] + bk.ln_b.w[i];
                    }
                    const pre = b_pre[bi * h .. (bi + 1) * h];
                    const hid = b_hid[bi * h .. (bi + 1) * h];
                    linearFwd1(nm, bk.fc1_w.w, bk.fc1_b.w, pre, h, h);
                    for (0..h) |i| hid[i] = silu(pre[i]);
                    @memcpy(nxt, cur);
                    linearFwdAdd1(hid, bk.fc2_w.w, bk.fc2_b.w, nxt, h, h);
                }

                // Output LayerNorm + Head
                {
                    const cur = b_x[nb * h .. (nb + 1) * h];
                    const nm = b_norm[nb * h .. (nb + 1) * h];
                    const xh = b_xhat[nb * h .. (nb + 1) * h];
                    var mean: f32 = 0;
                    for (cur) |v| mean += v;
                    mean /= @as(f32, @floatFromInt(h));
                    var vs: f32 = 0;
                    for (cur) |v| {
                        const d = v - mean;
                        vs += d * d;
                    }
                    const inv_s = 1.0 / @sqrt(vs / @as(f32, @floatFromInt(h)) + 1e-5);
                    b_invstd[nb] = inv_s;
                    for (0..h) |i| {
                        xh[i] = (cur[i] - mean) * inv_s;
                        nm[i] = xh[i] * out_ln_w.w[i] + out_ln_b.w[i];
                    }
                    linearFwd1(nm, out_w.w, out_b.w, logits, od, h);
                }

                // Loss gradient w.r.t. logits
                switch (params.objective) {
                    .regression => {
                        const yt: f32 = @floatCast((y[r] - y_mean) / y_std);
                        d_logits[0] = (logits[0] - yt) * inv_b;
                    },
                    .binary => {
                        const p: f32 = @floatCast(sigmoid(@as(f64, logits[0])));
                        const yt: f32 = if (y[r] > 0.5) 1.0 else 0.0;
                        d_logits[0] = (p - yt) * inv_b;
                    },
                    .multiclass => {
                        var m: f32 = logits[0];
                        for (logits[1..]) |v| m = @max(m, v);
                        var es: f32 = 0;
                        for (0..od) |k| {
                            d_logits[k] = @exp(logits[k] - m);
                            es += d_logits[k];
                        }
                        const tgt_k = @min(@as(usize, @intFromFloat(@round(y[r]))), od - 1);
                        for (0..od) |k| {
                            const p = d_logits[k] / es;
                            d_logits[k] = (p - (if (k == tgt_k) @as(f32, 1.0) else 0.0)) * inv_b;
                        }
                    },
                }

                // Backprop out head
                {
                    const nm = b_norm[nb * h .. (nb + 1) * h];
                    linearBwdV8(d_logits, out_w.w, out_w.g, out_b.g, nm, d_norm, od, h);
                    // Backprop out LayerNorm -> d_cur
                    const xh = b_xhat[nb * h .. (nb + 1) * h];
                    var sum_dxh: f32 = 0;
                    var sum_dxh_xh: f32 = 0;
                    for (0..h) |i| {
                        out_ln_w.g[i] += d_norm[i] * xh[i];
                        out_ln_b.g[i] += d_norm[i];
                        const dxh = d_norm[i] * out_ln_w.w[i];
                        act_in[i] = dxh;
                        sum_dxh += dxh;
                        sum_dxh_xh += dxh * xh[i];
                    }
                    const sc = b_invstd[nb] / @as(f32, @floatFromInt(h));
                    const hf: f32 = @floatFromInt(h);
                    for (0..h) |i| d_cur[i] = sc * (hf * act_in[i] - sum_dxh - xh[i] * sum_dxh_xh);
                }

                // Backprop residual blocks in reverse
                var bi: usize = nb;
                while (bi > 0) {
                    bi -= 1;
                    const bk = blocks[bi];
                    const hid = b_hid[bi * h .. (bi + 1) * h];
                    const pre = b_pre[bi * h .. (bi + 1) * h];
                    const nm = b_norm[bi * h .. (bi + 1) * h];
                    const xh = b_xhat[bi * h .. (bi + 1) * h];

                    // fc2 backward
                    linearBwdV8(d_cur, bk.fc2_w.w, bk.fc2_w.g, bk.fc2_b.g, hid, d_hid, h, h);
                    // SiLU backward
                    for (0..h) |i| {
                        const sig = 1.0 / (1.0 + @exp(-pre[i]));
                        d_hid[i] *= sig * (1.0 + pre[i] * (1.0 - sig));
                    }
                    // fc1 backward
                    linearBwdV8(d_hid, bk.fc1_w.w, bk.fc1_w.g, bk.fc1_b.g, nm, d_norm, h, h);
                    // LayerNorm backward + residual skip (d_cur += d_ln_in)
                    var sum_dxh: f32 = 0;
                    var sum_dxh_xh: f32 = 0;
                    for (0..h) |i| {
                        bk.ln_w.g[i] += d_norm[i] * xh[i];
                        bk.ln_b.g[i] += d_norm[i];
                        const dxh = d_norm[i] * bk.ln_w.w[i];
                        act_in[i] = dxh;
                        sum_dxh += dxh;
                        sum_dxh_xh += dxh * xh[i];
                    }
                    const sc = b_invstd[bi] / @as(f32, @floatFromInt(h));
                    const hf: f32 = @floatFromInt(h);
                    for (0..h) |i| d_cur[i] += sc * (hf * act_in[i] - sum_dxh - xh[i] * sum_dxh_xh);
                }

                // Backprop input linear
                for (0..h) |i| {
                    const di = d_cur[i];
                    in_b.g[i] += di;
                    const vdi: V8 = @splat(di);
                    const gi = in_w.g[i * in_dim .. (i + 1) * in_dim];
                    var j: usize = 0;
                    while (j + 8 <= in_dim) : (j += 8) {
                        const vx: V8 = xr[j..][0..8].*;
                        const vg: V8 = gi[j..][0..8].*;
                        gi[j..][0..8].* = vg + vdi * vx;
                    }
                    while (j < in_dim) : (j += 1) gi[j] += di * xr[j];
                }
            }

            // Cosine LR schedule + AdamW
            step += 1;
            const prog = @as(f64, @floatFromInt(step)) / @as(f64, @floatFromInt(@max(@as(usize, 1), total_steps)));
            const cos_lr: f32 = @floatCast(params.lr * 0.5 * (1.0 + @cos(std.math.pi * prog)));
            const wd: f32 = @floatCast(params.weight_decay);
            const sf: f64 = @floatFromInt(step);
            const bc1: f32 = @floatCast(1.0 - std.math.pow(f64, 0.9, sf));
            const bc2: f32 = @floatCast(1.0 - std.math.pow(f64, 0.999, sf));

            in_w.adamwStep(cos_lr, wd, bc1, bc2, true);
            in_b.adamwStep(cos_lr, wd, bc1, bc2, false);
            for (blocks) |bk| {
                bk.ln_w.adamwStep(cos_lr, wd, bc1, bc2, false);
                bk.ln_b.adamwStep(cos_lr, wd, bc1, bc2, false);
                bk.fc1_w.adamwStep(cos_lr, wd, bc1, bc2, true);
                bk.fc1_b.adamwStep(cos_lr, wd, bc1, bc2, false);
                bk.fc2_w.adamwStep(cos_lr, wd, bc1, bc2, true);
                bk.fc2_b.adamwStep(cos_lr, wd, bc1, bc2, false);
            }
            out_ln_w.adamwStep(cos_lr, wd, bc1, bc2, false);
            out_ln_b.adamwStep(cos_lr, wd, bc1, bc2, false);
            out_w.adamwStep(cos_lr, wd, bc1, bc2, true);
            out_b.adamwStep(cos_lr, wd, bc1, bc2, false);
        }
    }

    const res_params = try allocator.alloc(Model.ResBlockParams, nb);
    errdefer allocator.free(res_params);
    for (0..nb) |bi| {
        const bk = blocks[bi];
        res_params[bi] = .{
            .ln_w = try allocator.dupe(f32, bk.ln_w.w),
            .ln_b = try allocator.dupe(f32, bk.ln_b.w),
            .fc1_w = try allocator.dupe(f32, bk.fc1_w.w),
            .fc1_b = try allocator.dupe(f32, bk.fc1_b.w),
            .fc2_w = try allocator.dupe(f32, bk.fc2_w.w),
            .fc2_b = try allocator.dupe(f32, bk.fc2_b.w),
        };
    }

    return .{
        .allocator = allocator,
        .objective = params.objective,
        .num_features = f,
        .hidden_dim = h,
        .out_dim = od,
        .means = means,
        .stds = stds,
        .y_mean = y_mean,
        .y_std = y_std,
        .in_w = try allocator.dupe(f32, in_w.w),
        .in_b = try allocator.dupe(f32, in_b.w),
        .blocks = res_params,
        .out_ln_w = try allocator.dupe(f32, out_ln_w.w),
        .out_ln_b = try allocator.dupe(f32, out_ln_b.w),
        .out_w = try allocator.dupe(f32, out_w.w),
        .out_b = try allocator.dupe(f32, out_b.w),
    };
}

test "tabular ResNet-MLP learns nonlinear XOR and quadratic regression" {
    const allocator = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(55);
    const rand = rng.random();

    const n: usize = 120;
    const f: usize = 2;
    const x = try allocator.alloc(f32, n * f);
    defer allocator.free(x);
    const y_xor = try allocator.alloc(f64, n);
    defer allocator.free(y_xor);
    const y_reg = try allocator.alloc(f64, n);
    defer allocator.free(y_reg);

    for (0..n) |r| {
        const a = (rand.float(f32) - 0.5) * 4.0;
        const b = (rand.float(f32) - 0.5) * 4.0;
        x[r * f + 0] = a;
        x[r * f + 1] = b;
        y_xor[r] = if (a * b > 0.0) 1.0 else 0.0;
        y_reg[r] = a * a - 0.5 * b * b;
    }

    var clf = try train(allocator, x, y_xor, n, f, .{ .objective = .binary, .hidden_dim = 32, .n_blocks = 2, .epochs = 80, .batch_size = 32, .lr = 1e-2 });
    defer clf.deinit();
    const p = try allocator.alloc(f64, n);
    defer allocator.free(p);
    clf.predict(x, n, p);
    var ok: usize = 0;
    for (0..n) |r| {
        const pred: f64 = if (p[r] >= 0.5) 1.0 else 0.0;
        if (pred == y_xor[r]) ok += 1;
    }
    try std.testing.expect(ok > 105);

    var reg = try train(allocator, x, y_reg, n, f, .{ .objective = .regression, .hidden_dim = 32, .n_blocks = 2, .epochs = 80, .batch_size = 32, .lr = 1e-2 });
    defer reg.deinit();
    reg.predict(x, n, p);
    var mse: f64 = 0;
    for (0..n) |r| mse += (p[r] - y_reg[r]) * (p[r] - y_reg[r]);
    mse /= @as(f64, @floatFromInt(n));
    try std.testing.expect(mse < 0.8);
}
