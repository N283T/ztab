//! Pure-Zig port of NanoTabICL's synthetic SCM tabular prior generator (`prior.py`).
//! Generates diverse, causal-graph-driven classification and regression datasets with optional
//! ExtraTrees OOB p-value filtering (`forest.extraTreesOobPval < 0.05`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const forest = @import("forest.zig");

pub const Task = enum {
    classification,
    regression,
};

pub const Options = struct {
    n_rows: usize = 300,
    n_features: usize = 10,
    task: Task = .classification,
    n_classes: usize = 2,
    filter: bool = false,
    seed: u64 = 42,
    max_retries: usize = 50,
};

pub const Dataset = struct {
    allocator: Allocator,
    n_rows: usize,
    n_features: usize,
    task: Task,
    n_classes: usize,
    x: []f32, // [n_rows, n_features]
    y: []f32, // [n_rows]
    is_cat: []bool, // [n_features]

    pub fn deinit(self: *Dataset) void {
        self.allocator.free(self.x);
        self.allocator.free(self.y);
        self.allocator.free(self.is_cat);
        self.* = undefined;
    }

    pub fn writeCsv(self: *const Dataset, path: []const u8) !void {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.allocator);
        for (0..self.n_features) |c| {
            if (c > 0) try buf.append(self.allocator, ',');
            try buf.print(self.allocator, "x{d}", .{c});
        }
        try buf.appendSlice(self.allocator, ",target\n");
        for (0..self.n_rows) |r| {
            for (0..self.n_features) |c| {
                if (c > 0) try buf.append(self.allocator, ',');
                if (self.is_cat[c]) {
                    try buf.print(self.allocator, "{d}", .{@as(i64, @intFromFloat(@round(self.x[r * self.n_features + c])))});
                } else {
                    try buf.print(self.allocator, "{d:.6}", .{@as(f64, self.x[r * self.n_features + c])});
                }
            }
            if (self.task == .classification) {
                try buf.print(self.allocator, ",{d}\n", .{@as(i64, @intFromFloat(@round(self.y[r])))});
            } else {
                try buf.print(self.allocator, ",{d:.6}\n", .{@as(f64, self.y[r])});
            }
        }
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer file.close(io);
        try file.writePositionalAll(io, buf.items, 0);
    }
};

const Matrix = struct {
    rows: usize,
    cols: usize,
    data: []f32, // row-major [rows, cols]

    fn init(allocator: Allocator, rows: usize, cols: usize) !Matrix {
        const d = try allocator.alloc(f32, rows * cols);
        @memset(d, 0.0);
        return .{ .rows = rows, .cols = cols, .data = d };
    }

    fn deinit(self: Matrix, allocator: Allocator) void {
        allocator.free(self.data);
    }
};

const Gen = struct {
    allocator: Allocator,
    rng: std.Random,

    fn randBool(self: *Gen) bool {
        return self.rng.float(f64) < 0.5;
    }

    fn randLogNum(self: *Gen, low: f64, high: f64) f64 {
        const ll = @log(low);
        const lh = @log(high);
        return @exp(ll + self.rng.float(f64) * (lh - ll));
    }

    fn randLogInt(self: *Gen, low: usize, high_excl: usize) usize {
        if (high_excl <= low + 1) return low;
        const v = @floor(self.randLogNum(@floatFromInt(low), @floatFromInt(high_excl)));
        const iv: usize = @intFromFloat(std.math.clamp(v, @as(f64, @floatFromInt(low)), @as(f64, @floatFromInt(high_excl - 1))));
        return iv;
    }

    fn randCauchy(self: *Gen) f64 {
        const u = std.math.clamp(self.rng.float(f64), 1e-6, 1.0 - 1e-6);
        return @tan(std.math.pi * (u - 0.5));
    }

    fn randNormal(self: *Gen) f32 {
        return @floatCast(self.rng.floatNorm(f64));
    }

    fn randWeights(self: *Gen, n: usize, out: []f32) void {
        const nf: f64 = @floatFromInt(n);
        const low_d = 0.1 / @log(1.0 + nf);
        const decay = self.randLogNum(low_d, 6.0);
        const std_scale = self.randLogNum(1e-4, 10.0);

        var max_l: f64 = -std.math.inf(f64);
        var buf_l: [512]f64 = undefined;
        const use_heap = n > buf_l.len;
        const logits = if (use_heap) (self.allocator.alloc(f64, n) catch unreachable) else buf_l[0..n];
        defer if (use_heap) self.allocator.free(logits);

        for (0..n) |i| {
            const lg = -decay * @log(@as(f64, @floatFromInt(i + 1))) + std_scale * self.rng.floatNorm(f64);
            logits[i] = lg;
            if (lg > max_l) max_l = lg;
        }
        var sum_e: f64 = 0.0;
        for (0..n) |i| {
            const e = @exp(logits[i] - max_l);
            logits[i] = e;
            sum_e += e;
        }
        var norm2: f64 = 0.0;
        for (0..n) |i| {
            const p = logits[i] / sum_e;
            logits[i] = p;
            norm2 += p * p;
        }
        const scale = @sqrt(nf) / (@sqrt(norm2) + 1e-12);
        for (0..n) |i| out[i] = @floatCast(logits[i] * scale);
        self.rng.shuffle(f32, out[0..n]);
    }

    fn standardizeCols(self: *Gen, m: Matrix) void {
        _ = self;
        for (0..m.cols) |c| {
            var s: f64 = 0.0;
            for (0..m.rows) |r| {
                const v = m.data[r * m.cols + c];
                if (std.math.isFinite(v)) s += v;
            }
            const mean = s / @as(f64, @floatFromInt(@max(@as(usize, 1), m.rows)));
            var vs: f64 = 0.0;
            for (0..m.rows) |r| {
                const v = m.data[r * m.cols + c];
                if (std.math.isFinite(v)) {
                    const d = @as(f64, v) - mean;
                    vs += d * d;
                }
            }
            const sd = @sqrt(vs / @as(f64, @floatFromInt(@max(@as(usize, 1), m.rows)))) + 1e-4;
            for (0..m.rows) |r| {
                const v = m.data[r * m.cols + c];
                m.data[r * m.cols + c] = if (std.math.isFinite(v)) @floatCast((@as(f64, v) - mean) / sd) else 0.0;
            }
        }
    }

    fn l2Normalize(self: *Gen, m: Matrix) void {
        _ = self;
        var sum_sq: f64 = 0.0;
        for (0..m.rows) |r| {
            var rs: f64 = 0.0;
            for (0..m.cols) |c| {
                const v: f64 = m.data[r * m.cols + c];
                if (std.math.isFinite(v)) rs += v * v;
            }
            sum_sq += rs;
        }
        const denom = @sqrt(sum_sq / @as(f64, @floatFromInt(@max(@as(usize, 1), m.rows)))) + 1e-8;
        const inv: f32 = @floatCast(1.0 / denom);
        for (m.data) |*v| v.* = if (std.math.isFinite(v.*)) v.* * inv else 0.0;
    }

    fn randMatrix(self: *Gen, rows: usize, cols: usize, no_act: bool) !Matrix {
        const m = try Matrix.init(self.allocator, rows, cols);
        const choice = self.rng.intRangeLessThan(usize, 0, if (no_act) 4 else 5);
        switch (choice) {
            0 => { // Gaussian
                for (m.data) |*v| v.* = self.randNormal();
            },
            1 => { // Weighted Gaussian
                const w = try self.allocator.alloc(f32, cols);
                defer self.allocator.free(w);
                for (0..rows) |r| {
                    self.randWeights(cols, w);
                    for (0..cols) |c| m.data[r * cols + c] = w[c] * self.randNormal();
                }
            },
            2 => { // SVD-like low-rank U * D * V
                const k = @min(rows, cols);
                const d = try self.allocator.alloc(f32, k);
                defer self.allocator.free(d);
                self.randWeights(k, d);
                const u = try self.allocator.alloc(f32, rows * k);
                defer self.allocator.free(u);
                const v = try self.allocator.alloc(f32, k * cols);
                defer self.allocator.free(v);
                for (u) |*e| e.* = self.randNormal();
                for (v) |*e| e.* = self.randNormal();
                for (0..rows) |r| {
                    for (0..cols) |c| {
                        var acc: f32 = 0.0;
                        for (0..k) |t| acc += u[r * k + t] * d[t] * v[t * cols + c];
                        m.data[r * cols + c] = acc;
                    }
                }
            },
            3 => { // Laplace kernel in d=3
                const p_n = try self.allocator.alloc(f32, rows * 3);
                defer self.allocator.free(p_n);
                const p_m = try self.allocator.alloc(f32, cols * 3);
                defer self.allocator.free(p_m);
                for (p_n) |*e| e.* = self.randNormal();
                for (p_m) |*e| e.* = self.randNormal();
                const sc: f32 = @floatCast(self.randLogNum(0.1, 10.0));
                for (0..rows) |r| {
                    for (0..cols) |c| {
                        var d2: f32 = 0.0;
                        for (0..3) |t| {
                            const diff = p_n[r * 3 + t] - p_m[c * 3 + t];
                            d2 += diff * diff;
                        }
                        const sgn: f32 = if (self.randBool()) 1.0 else -1.0;
                        m.data[r * cols + c] = @exp(-sc * @sqrt(d2)) * sgn;
                    }
                }
            },
            else => { // Activation matrix
                const base = try self.randMatrix(rows, cols, true);
                defer base.deinit(self.allocator);
                @memcpy(m.data, base.data);
                self.applyPlainAct(m.data, 1, rows * cols);
                for (m.data) |*e| e.* += 1e-3 * self.randNormal();
            },
        }
        // Row normalize
        for (0..rows) |r| {
            var n2: f64 = 0.0;
            for (0..cols) |c| {
                const v = m.data[r * cols + c] + 1e-6 * self.randNormal();
                m.data[r * cols + c] = if (std.math.isFinite(v)) v else 0.0;
                n2 += @as(f64, m.data[r * cols + c]) * m.data[r * cols + c];
            }
            const inv: f32 = @floatCast(1.0 / (@sqrt(n2) + 1e-6));
            for (0..cols) |c| m.data[r * cols + c] *= inv;
        }
        return m;
    }

    fn applyPlainAct(self: *Gen, buf: []f32, rows: usize, cols: usize) void {
        const mode = self.rng.intRangeLessThan(usize, 0, 6);
        if (mode == 4) {
            const p: f32 = @floatCast(self.randLogNum(0.1, 10.0));
            for (buf) |*v| v.* = std.math.pow(f32, @max(v.*, 0.0), p);
            return;
        } else if (mode == 5) {
            const p: f32 = @floatCast(self.randLogNum(0.1, 10.0));
            for (buf) |*v| {
                const s: f32 = if (v.* < 0) -1.0 else 1.0;
                v.* = s * std.math.pow(f32, @abs(v.*), p);
            }
            return;
        }
        const act_id = self.rng.intRangeLessThan(usize, 0, 27);
        for (buf) |*vp| {
            const x = vp.*;
            vp.* = switch (act_id) {
                0 => x,
                1 => std.math.tanh(x),
                2 => if (x >= 0) x else 0.01 * x,
                3 => if (x >= 0) x else @exp(std.math.clamp(x, -20.0, 20.0)) - 1.0,
                4 => 1.050700987 * (if (x >= 0) x else 1.673263242 * (@exp(std.math.clamp(x, -20.0, 20.0)) - 1.0)),
                5 => x / (1.0 + @exp(-std.math.clamp(x, -20.0, 20.0))),
                6 => @max(x, 0.0),
                7 => @log(1.0 + @exp(std.math.clamp(x, -20.0, 20.0))),
                8 => std.math.clamp(x, 0.0, 6.0),
                9 => std.math.clamp(x, -1.0, 1.0),
                10 => if (x > 0) @as(f32, 1.0) else if (x < 0) @as(f32, -1.0) else 0.0,
                11 => @exp(std.math.clamp(x, -10.0, 10.0)),
                12 => @sin(x),
                13 => x * x,
                14 => @abs(x),
                15 => if (x >= 0) @as(f32, 1.0) else 0.0,
                16 => @exp(-std.math.clamp(x * x, 0.0, 40.0)),
                17 => if (@abs(x) <= 1.0) @as(f32, 1.0) else 0.0,
                18 => @log(@max(@abs(x), 1e-6)),
                19 => 1.0 / (1.0 + @exp(-std.math.clamp(x, -20.0, 20.0))),
                20 => @round(x),
                21 => x - @floor(x),
                22 => -@log(1.0 + @exp(-std.math.clamp(x, -20.0, 20.0))),
                else => x,
            };
            if (!std.math.isFinite(vp.*)) vp.* = 0.0;
        }
        // Row-wise ops: softmax (23), argmax (24), argsort (25), ranks (26)
        if (act_id >= 23 and cols > 0) {
            for (0..rows) |r| {
                const row = buf[r * cols .. (r + 1) * cols];
                if (act_id == 23) {
                    var mx = row[0];
                    for (row[1..]) |v| mx = @max(mx, v);
                    var s: f32 = 0.0;
                    for (row) |*v| {
                        v.* = @exp(std.math.clamp(v.* - mx, -30.0, 0.0));
                        s += v.*;
                    }
                    const inv = if (s > 0) 1.0 / s else 0.0;
                    for (row) |*v| v.* *= inv;
                } else if (act_id == 24) {
                    var bi: usize = 0;
                    for (1..cols) |c| if (row[c] > row[bi]) {
                        bi = c;
                    };
                    @memset(row, 0.0);
                    row[bi] = 1.0;
                } else {
                    // argsort / ranks approximation (normalized count of smaller elements)
                    for (0..cols) |c| {
                        var rk: f32 = 0.0;
                        const vc = row[c];
                        for (0..cols) |j| if (row[j] < vc) {
                            rk += 1.0;
                        };
                        row[c] = rk / @as(f32, @floatFromInt(cols));
                    }
                }
            }
        }
    }

    fn applyRandAct(self: *Gen, m: Matrix) !void {
        self.standardizeCols(m);
        const sc: f32 = @floatCast(self.randLogNum(1.0, 10.0));
        for (0..m.cols) |c| {
            const pick = self.rng.intRangeLessThan(usize, 0, m.rows);
            const bias = -m.data[pick * m.cols + c];
            for (0..m.rows) |r| m.data[r * m.cols + c] = sc * (m.data[r * m.cols + c] + bias);
        }
        self.applyPlainAct(m.data, m.rows, m.cols);
        self.standardizeCols(m);
    }

    fn randPoints(self: *Gen, n_rows: usize, dim: usize) !Matrix {
        const base = try Matrix.init(self.allocator, n_rows, dim);
        defer base.deinit(self.allocator);
        const kind = self.rng.intRangeLessThan(usize, 0, 4);
        switch (kind) {
            0 => { // cov points
                const use_unif = self.randBool();
                const tmp = try Matrix.init(self.allocator, n_rows, dim);
                defer tmp.deinit(self.allocator);
                for (tmp.data) |*v| v.* = if (use_unif) (2.0 * self.rng.float(f32) - 1.0) else self.randNormal();
                const w = try self.allocator.alloc(f32, dim);
                defer self.allocator.free(w);
                self.randWeights(dim, w);
                const mat = try Matrix.init(self.allocator, dim, dim);
                defer mat.deinit(self.allocator);
                for (0..dim) |i| {
                    for (0..dim) |j| mat.data[i * dim + j] = self.randNormal() * w[j];
                }
                for (0..n_rows) |r| {
                    for (0..dim) |o| {
                        var acc: f32 = 0.0;
                        for (0..dim) |k| acc += tmp.data[r * dim + k] * mat.data[o * dim + k];
                        base.data[r * dim + o] = acc;
                    }
                }
            },
            1 => { // Gaussian
                for (base.data) |*v| v.* = self.randNormal();
            },
            2 => { // Uniform [-1, 1]
                for (base.data) |*v| v.* = 2.0 * self.rng.float(f32) - 1.0;
            },
            else => { // Ball
                for (0..n_rows) |r| {
                    const rad: f32 = std.math.pow(f32, self.rng.float(f32), 1.0 / @as(f32, @floatFromInt(dim)));
                    var n2: f32 = 0.0;
                    for (0..dim) |c| {
                        const g = self.randNormal();
                        base.data[r * dim + c] = g;
                        n2 += g * g;
                    }
                    const inv = rad / (@sqrt(n2) + 1e-8);
                    for (0..dim) |c| base.data[r * dim + c] *= inv;
                }
            },
        }
        return self.randFunc(base, dim, false);
    }

    fn randLinFunc(self: *Gen, x: Matrix, d_out: usize) !Matrix {
        const w = try self.randMatrix(d_out, x.cols, false);
        defer w.deinit(self.allocator);
        const out = try Matrix.init(self.allocator, x.rows, d_out);
        for (0..x.rows) |r| {
            for (0..d_out) |o| {
                var acc: f32 = 0.0;
                for (0..x.cols) |c| acc += x.data[r * x.cols + c] * w.data[o * x.cols + c];
                out.data[r * d_out + o] = acc;
            }
        }
        return out;
    }

    fn randQuadFunc(self: *Gen, x: Matrix, d_out: usize) !Matrix {
        const use_k = @min(x.cols, @as(usize, 12));
        const perm = try self.allocator.alloc(usize, x.cols);
        defer self.allocator.free(perm);
        for (0..x.cols) |i| perm[i] = i;
        self.rng.shuffle(usize, perm);
        const idxs = perm[0..use_k];
        const d1 = use_k + 1;
        const out = try Matrix.init(self.allocator, x.rows, d_out);
        const q = try Matrix.init(self.allocator, d1, d1);
        defer q.deinit(self.allocator);
        const xv = try self.allocator.alloc(f32, d1);
        defer self.allocator.free(xv);
        for (0..d_out) |o| {
            const inv_d1: f32 = 1.0 / @as(f32, @floatFromInt(d1));
            for (q.data) |*e| e.* = self.randNormal() * inv_d1;
            for (0..x.rows) |r| {
                for (0..use_k) |i| xv[i] = x.data[r * x.cols + idxs[i]];
                xv[use_k] = 1.0;
                var acc: f32 = 0.0;
                for (0..d1) |i| {
                    const xi = xv[i];
                    for (0..d1) |j| acc += q.data[i * d1 + j] * xi * xv[j];
                }
                out.data[r * d_out + o] = acc;
            }
        }
        return out;
    }

    fn randMlpFunc(self: *Gen, x: Matrix, d_out: usize) !Matrix {
        const hidden = self.randLogInt(1, 64);
        var cur = try Matrix.init(self.allocator, x.rows, x.cols);
        @memcpy(cur.data, x.data);
        if (self.randBool()) try self.applyRandAct(cur);
        const n_hid_layers = self.randLogInt(1, 4) - 1;
        for (0..n_hid_layers) |_| {
            const nxt = try self.randLinFunc(cur, hidden);
            cur.deinit(self.allocator);
            try self.applyRandAct(nxt);
            cur = nxt;
        }
        const out = try self.randLinFunc(cur, d_out);
        cur.deinit(self.allocator);
        if (self.randBool()) try self.applyRandAct(out);
        return out;
    }

    fn randTreeFunc(self: *Gen, x: Matrix, d_out: usize) !Matrix {
        const n_trees = self.randLogInt(1, 64);
        const depth = self.rng.intRangeLessThan(usize, 1, 7);
        const n_leaves: usize = @as(usize, 1) << @intCast(depth);
        const out = try Matrix.init(self.allocator, x.rows, d_out);

        const split_dims = try self.allocator.alloc(usize, depth);
        defer self.allocator.free(split_dims);
        const split_pts = try self.allocator.alloc(f32, depth);
        defer self.allocator.free(split_pts);
        const leaf_vals = try self.allocator.alloc(f32, n_leaves * d_out);
        defer self.allocator.free(leaf_vals);

        for (0..n_trees) |_| {
            for (0..depth) |d| {
                const dim = self.rng.intRangeLessThan(usize, 0, x.cols);
                const row = self.rng.intRangeLessThan(usize, 0, x.rows);
                split_dims[d] = dim;
                split_pts[d] = x.data[row * x.cols + dim];
            }
            for (leaf_vals) |*v| v.* = self.randNormal();
            for (0..x.rows) |r| {
                var li: usize = 0;
                for (0..depth) |d| {
                    if (x.data[r * x.cols + split_dims[d]] > split_pts[d]) li |= (@as(usize, 1) << @intCast(d));
                }
                for (0..d_out) |o| out.data[r * d_out + o] += leaf_vals[li * d_out + o];
            }
        }
        const inv: f32 = 1.0 / @as(f32, @floatFromInt(n_trees));
        for (out.data) |*v| v.* *= inv;
        return out;
    }

    fn randDiscretizationFunc(self: *Gen, x: Matrix, d_out: usize) !Matrix {
        const n_centers = if (x.rows <= 2) x.rows else self.randLogInt(2, @min(x.rows, 64));
        const centers = try Matrix.init(self.allocator, n_centers, x.cols);
        defer centers.deinit(self.allocator);
        for (0..n_centers) |k| {
            const pick = self.rng.intRangeLessThan(usize, 0, x.rows);
            @memcpy(centers.data[k * x.cols .. (k + 1) * x.cols], x.data[pick * x.cols .. (pick + 1) * x.cols]);
        }
        const targets = try self.randLinFunc(centers, d_out);
        defer targets.deinit(self.allocator);
        const p = self.randLogNum(0.5, 4.0);
        const out = try Matrix.init(self.allocator, x.rows, d_out);
        for (0..x.rows) |r| {
            var best_k: usize = 0;
            var best_d: f64 = std.math.inf(f64);
            for (0..n_centers) |k| {
                var d: f64 = 0.0;
                for (0..x.cols) |c| d += std.math.pow(f64, @abs(@as(f64, x.data[r * x.cols + c] - centers.data[k * x.cols + c])), p);
                if (d < best_d) {
                    best_d = d;
                    best_k = k;
                }
            }
            @memcpy(out.data[r * d_out .. (r + 1) * d_out], targets.data[best_k * d_out .. (best_k + 1) * d_out]);
        }
        return out;
    }

    fn randGpFunc(self: *Gen, x: Matrix, d_out: usize) !Matrix {
        const n_freqs: usize = 64;
        const a = self.randLogNum(2.0, 20.0);
        const freqs = try Matrix.init(self.allocator, x.cols, n_freqs);
        defer freqs.deinit(self.allocator);
        if (self.randBool()) {
            const gsc = self.randLogNum(0.5, 10.0);
            for (0..n_freqs) |f| {
                const u = std.math.clamp(self.rng.float(f64), 1e-6, 1.0 - 1e-6);
                const rad = gsc * (std.math.pow(f64, u, 1.0 / (1.0 - a)) - 1.0);
                var n2: f64 = 0.0;
                for (0..x.cols) |c| {
                    const g = self.rng.floatNorm(f64);
                    freqs.data[c * n_freqs + f] = @floatCast(g);
                    n2 += g * g;
                }
                const sc: f32 = @floatCast(rad / (@sqrt(n2) + 1e-8));
                for (0..x.cols) |c| freqs.data[c * n_freqs + f] *= sc;
            }
        } else {
            for (freqs.data) |*v| {
                const u = std.math.clamp(self.rng.float(f64), 1e-6, 1.0 - 1e-6);
                v.* = @floatCast(std.math.pow(f64, u, 1.0 / (1.0 - a)) - 1.0);
            }
        }
        const bias = try self.allocator.alloc(f32, n_freqs);
        defer self.allocator.free(bias);
        for (bias) |*b| b.* = @floatCast(2.0 * std.math.pi * self.rng.float(f64));
        const w = try self.allocator.alloc(f32, n_freqs * d_out);
        defer self.allocator.free(w);
        const wsc: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(n_freqs))));
        for (w) |*e| e.* = self.randNormal() * wsc;

        const out = try Matrix.init(self.allocator, x.rows, d_out);
        for (0..x.rows) |r| {
            for (0..n_freqs) |f| {
                var z: f32 = bias[f];
                for (0..x.cols) |c| z += x.data[r * x.cols + c] * freqs.data[c * n_freqs + f];
                const cz = @cos(z);
                for (0..d_out) |o| out.data[r * d_out + o] += cz * w[f * d_out + o];
            }
        }
        return out;
    }

    fn randEmFunc(self: *Gen, x: Matrix, d_out: usize) !Matrix {
        const n_ind = self.randLogInt(2, @max(@as(usize, 16), 2 * d_out) + 1);
        const centers = try Matrix.init(self.allocator, n_ind, x.cols);
        defer centers.deinit(self.allocator);
        for (0..n_ind) |k| {
            const pick = self.rng.intRangeLessThan(usize, 0, x.rows);
            for (0..x.cols) |c| centers.data[k * x.cols + c] = x.data[pick * x.cols + c] + self.randNormal();
        }
        const stds = try self.allocator.alloc(f64, n_ind);
        defer self.allocator.free(stds);
        const st_sc = self.rng.float(f64);
        for (stds) |*s| s.* = @exp(st_sc * self.rng.floatNorm(f64));
        const p_dist = self.randLogNum(1.0, 4.0);
        const p_exp = 1.0 + self.rng.float(f64);
        const probs = try Matrix.init(self.allocator, x.rows, n_ind);
        defer probs.deinit(self.allocator);
        for (0..x.rows) |r| {
            var mx: f64 = -std.math.inf(f64);
            for (0..n_ind) |k| {
                var d: f64 = 0.0;
                for (0..x.cols) |c| d += std.math.pow(f64, @abs(@as(f64, x.data[r * x.cols + c] - centers.data[k * x.cols + c])), p_dist);
                const cnst = -@log(2.0 * std.math.pi * stds[k] * stds[k]) * (@as(f64, @floatFromInt(x.cols)) * 0.5);
                const lg = cnst - std.math.pow(f64, @max(d / stds[k], 0.0), p_exp);
                probs.data[r * n_ind + k] = @floatCast(std.math.clamp(lg, -50.0, 50.0));
                if (lg > mx) mx = lg;
            }
            var s: f64 = 0.0;
            for (0..n_ind) |k| {
                const ev = @exp(@as(f64, probs.data[r * n_ind + k]) - std.math.clamp(mx, -50.0, 50.0));
                probs.data[r * n_ind + k] = @floatCast(ev);
                s += ev;
            }
            const inv: f32 = if (s > 0) @floatCast(1.0 / s) else 0.0;
            for (0..n_ind) |k| probs.data[r * n_ind + k] *= inv;
        }
        return self.randLinFunc(probs, d_out);
    }

    fn randFunc(self: *Gen, x: Matrix, d_out: usize, only_cheap: bool) anyerror!Matrix {
        const n_opt: usize = if (only_cheap) 5 else 8;
        return switch (self.rng.intRangeLessThan(usize, 0, n_opt)) {
            0 => self.randLinFunc(x, d_out),
            1 => self.randQuadFunc(x, d_out),
            2 => self.randGpFunc(x, d_out),
            3 => self.randTreeFunc(x, d_out),
            4 => self.randDiscretizationFunc(x, d_out),
            5 => self.randMlpFunc(x, d_out),
            6 => self.randEmFunc(x, d_out),
            else => blk: {
                const a = try self.randFunc(x, d_out, true);
                defer a.deinit(self.allocator);
                const b = try self.randFunc(x, d_out, true);
                for (0..b.data.len) |i| b.data[i] *= a.data[i];
                break :blk b;
            },
        };
    }

    fn randMultiFunc(self: *Gen, parents: []const Matrix, n_rows: usize, d_out: usize) !Matrix {
        if (self.randBool() or parents.len == 1) {
            var total_c: usize = 0;
            for (parents) |p| total_c += p.cols;
            const cat = try Matrix.init(self.allocator, n_rows, total_c);
            defer cat.deinit(self.allocator);
            var off: usize = 0;
            for (parents) |p| {
                for (0..n_rows) |r| {
                    @memcpy(cat.data[r * total_c + off .. r * total_c + off + p.cols], p.data[r * p.cols .. (r + 1) * p.cols]);
                }
                off += p.cols;
            }
            return self.randFunc(cat, d_out, false);
        }
        const agg_mode = self.rng.intRangeLessThan(usize, 0, 4);
        const acc = try self.randFunc(parents[0], d_out, false);
        if (agg_mode == 3) {
            for (acc.data) |*v| v.* = @exp(std.math.clamp(v.*, -20.0, 20.0));
        }
        for (parents[1..]) |p| {
            const cur = try self.randFunc(p, d_out, false);
            defer cur.deinit(self.allocator);
            for (0..acc.data.len) |i| {
                acc.data[i] = switch (agg_mode) {
                    0 => acc.data[i] + cur.data[i],
                    1 => acc.data[i] * cur.data[i],
                    2 => @max(acc.data[i], cur.data[i]),
                    else => acc.data[i] + @exp(std.math.clamp(cur.data[i], -20.0, 20.0)),
                };
            }
        }
        if (agg_mode == 3) {
            for (acc.data) |*v| v.* = @log(@max(v.*, 1e-12));
        }
        return acc;
    }

    fn convertToColumn(self: *Gen, slice: Matrix, start_c: usize, cat_size: usize, out_col: []f32) !void {
        if (cat_size == 0) {
            // Numerical: identity or Kumaraswamy CDF transform
            const do_kuma = self.randBool();
            if (!do_kuma) {
                for (0..slice.rows) |r| out_col[r] = slice.data[r * slice.cols + start_c];
            } else {
                const a = self.randLogNum(0.2, 5.0);
                const b = self.randLogNum(0.2, 5.0);
                var mn: f32 = slice.data[start_c];
                var mx: f32 = mn;
                for (1..slice.rows) |r| {
                    const v = slice.data[r * slice.cols + start_c];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                const rng_v = mx - mn + 1e-30;
                for (0..slice.rows) |r| {
                    const u = std.math.clamp(@as(f64, (slice.data[r * slice.cols + start_c] - mn) / rng_v), 0.0, 1.0);
                    out_col[r] = @floatCast(1.0 - std.math.pow(f64, 1.0 - std.math.pow(f64, u, a), b));
                }
            }
            return;
        }
        // Categorical: nearest-center or softmax sampling
        const use_softmax = self.randBool();
        if (use_softmax) {
            const temp = self.randLogNum(0.1, 10.0);
            const w = try self.allocator.alloc(f32, cat_size);
            defer self.allocator.free(w);
            self.randWeights(cat_size, w);
            for (0..slice.rows) |r| {
                var mx: f64 = -std.math.inf(f64);
                var probs_buf: [128]f64 = undefined;
                const probs = if (cat_size <= 128) probs_buf[0..cat_size] else try self.allocator.alloc(f64, cat_size);
                defer if (cat_size > 128) self.allocator.free(probs);
                for (0..cat_size) |k| {
                    const v = slice.data[r * slice.cols + start_c + k];
                    const lg = temp * (if (std.math.isFinite(v)) @as(f64, v) else 0.0) + @log(@as(f64, w[k]) + 1e-4);
                    probs[k] = lg;
                    if (lg > mx) mx = lg;
                }
                var sum: f64 = 0.0;
                for (0..cat_size) |k| {
                    probs[k] = @exp(std.math.clamp(probs[k] - mx, -50.0, 0.0));
                    sum += probs[k];
                }
                var u = self.rng.float(f64) * sum;
                var picked: usize = cat_size - 1;
                for (0..cat_size) |k| {
                    u -= probs[k];
                    if (u <= 0.0) {
                        picked = k;
                        break;
                    }
                }
                out_col[r] = @floatFromInt(picked);
            }
        } else {
            const centers = try self.allocator.alloc(f32, cat_size * cat_size);
            defer self.allocator.free(centers);
            for (0..cat_size) |k| {
                const pick = self.rng.intRangeLessThan(usize, 0, slice.rows);
                for (0..cat_size) |d| centers[k * cat_size + d] = slice.data[pick * slice.cols + start_c + d];
            }
            const p = self.randLogNum(0.5, 4.0);
            for (0..slice.rows) |r| {
                var best_k: usize = 0;
                var best_d: f64 = std.math.inf(f64);
                for (0..cat_size) |k| {
                    var d: f64 = 0.0;
                    for (0..cat_size) |dim| {
                        const diff = @abs(@as(f64, slice.data[r * slice.cols + start_c + dim] - centers[k * cat_size + dim]));
                        d += std.math.pow(f64, diff, p);
                    }
                    if (d < best_d) {
                        best_d = d;
                        best_k = k;
                    }
                }
                out_col[r] = @floatFromInt(best_k);
            }
        }
    }

    fn generatePlain(self: *Gen, opts: Options) !Dataset {
        const n_nodes = self.randLogInt(2, 33);
        const n_rows = opts.n_rows;
        const n_feat = opts.n_features;

        // Build random Cauchy DAG: parent[i] < i
        const out_imp = try self.allocator.alloc(f64, n_nodes);
        defer self.allocator.free(out_imp);
        const in_imp = try self.allocator.alloc(f64, n_nodes);
        defer self.allocator.free(in_imp);
        for (0..n_nodes) |i| {
            out_imp[i] = self.randCauchy();
            in_imp[i] = self.randCauchy();
        }
        const bias = self.randCauchy();

        const node_vals = try self.allocator.alloc(Matrix, n_nodes);
        var built_nodes: usize = 0;
        defer {
            for (node_vals[0..built_nodes]) |nv| nv.deinit(self.allocator);
            self.allocator.free(node_vals);
        }

        // Assign each feature and target to a random node
        const feat_node = try self.allocator.alloc(usize, n_feat);
        defer self.allocator.free(feat_node);
        for (0..n_feat) |f| feat_node[f] = self.rng.intRangeLessThan(usize, 0, n_nodes);
        const y_node = self.rng.intRangeLessThan(usize, 0, n_nodes);

        // Determine categorical features (~20% chance when n_features > 2)
        const is_cat = try self.allocator.alloc(bool, n_feat);
        errdefer self.allocator.free(is_cat);
        const cat_sizes = try self.allocator.alloc(usize, n_feat);
        defer self.allocator.free(cat_sizes);
        const cat_frac = std.math.clamp(self.rng.float(f64) * 1.7 - 0.5, 0.0, 1.0);
        const n_cat: usize = @intFromFloat(@round(@as(f64, @floatFromInt(n_feat)) * cat_frac));
        const cat_lim = self.randLogInt(2, 16);
        for (0..n_feat) |f| {
            if (f >= n_feat - n_cat) {
                is_cat[f] = true;
                cat_sizes[f] = self.randLogInt(2, cat_lim + 1);
            } else {
                is_cat[f] = false;
                cat_sizes[f] = 0;
            }
        }
        const y_cat_size: usize = if (opts.task == .classification) @max(@as(usize, 2), opts.n_classes) else 0;

        const x_out = try self.allocator.alloc(f32, n_rows * n_feat);
        errdefer self.allocator.free(x_out);
        const y_out = try self.allocator.alloc(f32, n_rows);
        errdefer self.allocator.free(y_out);
        const col_tmp = try self.allocator.alloc(f32, n_rows);
        defer self.allocator.free(col_tmp);

        var parents: std.ArrayList(Matrix) = .empty;
        defer parents.deinit(self.allocator);

        for (0..n_nodes) |ni| {
            parents.clearRetainingCapacity();
            for (0..ni) |pi| {
                const lg = bias + out_imp[ni] + in_imp[pi];
                const prob = 1.0 / (1.0 + @exp(-std.math.clamp(lg, -40.0, 40.0)));
                if (self.rng.float(f64) <= prob) try parents.append(self.allocator, node_vals[pi]);
            }

            var req_cols: usize = 0;
            for (0..n_feat) |f| if (feat_node[f] == ni) {
                req_cols += @max(cat_sizes[f], 1);
            };
            if (y_node == ni) req_cols += @max(y_cat_size, 1);
            const total_cols = req_cols + self.randLogInt(1, 16);

            const m = if (parents.items.len == 0)
                try self.randPoints(n_rows, total_cols)
            else
                try self.randMultiFunc(parents.items, n_rows, total_cols);

            self.standardizeCols(m);
            const w = try self.allocator.alloc(f32, m.cols);
            defer self.allocator.free(w);
            self.randWeights(m.cols, w);
            for (0..m.rows) |r| {
                for (0..m.cols) |c| m.data[r * m.cols + c] *= w[c];
            }
            self.l2Normalize(m);

            var cur_c: usize = 0;
            for (0..n_feat) |f| {
                if (feat_node[f] != ni) continue;
                try self.convertToColumn(m, cur_c, cat_sizes[f], col_tmp);
                for (0..n_rows) |r| x_out[r * n_feat + f] = if (std.math.isFinite(col_tmp[r])) col_tmp[r] else 0.0;
                cur_c += @max(cat_sizes[f], 1);
            }
            if (y_node == ni) {
                try self.convertToColumn(m, cur_c, y_cat_size, col_tmp);
                for (0..n_rows) |r| y_out[r] = if (std.math.isFinite(col_tmp[r])) col_tmp[r] else 0.0;
                cur_c += @max(y_cat_size, 1);
            }

            const gain: f32 = @floatCast(self.randLogNum(0.1, 10.0));
            for (m.data) |*v| v.* *= gain;
            node_vals[ni] = m;
            built_nodes += 1;
        }

        // Standardize regression target for clean scaling
        if (opts.task == .regression) {
            var s: f64 = 0.0;
            for (y_out) |v| s += v;
            const mean = s / @as(f64, @floatFromInt(n_rows));
            var vs: f64 = 0.0;
            for (y_out) |v| {
                const d = @as(f64, v) - mean;
                vs += d * d;
            }
            const sd = @sqrt(vs / @as(f64, @floatFromInt(n_rows)));
            if (sd > 1e-8) {
                for (y_out) |*v| v.* = @floatCast((@as(f64, v.*) - mean) / sd);
            }
        }

        return .{
            .allocator = self.allocator,
            .n_rows = n_rows,
            .n_features = n_feat,
            .task = opts.task,
            .n_classes = if (opts.task == .classification) @max(@as(usize, 2), opts.n_classes) else 0,
            .x = x_out,
            .y = y_out,
            .is_cat = is_cat,
        };
    }
};

pub fn generateDataset(allocator: Allocator, opts: Options) !Dataset {
    var prng = std.Random.DefaultPrng.init(opts.seed);
    var gen: Gen = .{ .allocator = allocator, .rng = prng.random() };

    const attempts = if (opts.filter) @max(@as(usize, 1), opts.max_retries) else 1;
    var last: ?Dataset = null;
    for (0..attempts) |attempt| {
        if (last) |*d| d.deinit();
        const ds = try gen.generatePlain(opts);
        if (!opts.filter) return ds;

        const y_dim: usize = if (opts.task == .classification and opts.n_classes > 2) opts.n_classes else 1;
        const y_mat = try allocator.alloc(f64, ds.n_rows * y_dim);
        defer allocator.free(y_mat);
        @memset(y_mat, 0.0);
        if (opts.task == .classification and opts.n_classes > 2) {
            for (0..ds.n_rows) |r| {
                const c = @min(@as(usize, @intFromFloat(@round(ds.y[r]))), y_dim - 1);
                y_mat[r * y_dim + c] = 1.0;
            }
        } else {
            for (0..ds.n_rows) |r| y_mat[r] = ds.y[r];
        }
        const pval = try forest.extraTreesOobPval(allocator, ds.x, y_mat, ds.n_rows, ds.n_features, y_dim, opts.seed +% attempt +% 1);
        if (pval < 0.05) return ds;
        last = ds;
    }
    return last.?;
}

test "nanotabicl prior generates finite classification and regression datasets" {
    const allocator = std.testing.allocator;
    var clf = try generateDataset(allocator, .{ .n_rows = 80, .n_features = 5, .task = .classification, .n_classes = 3, .filter = false, .seed = 11 });
    defer clf.deinit();
    for (clf.x) |v| try std.testing.expect(std.math.isFinite(v));
    for (clf.y) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(v >= 0.0 and v < 3.0);
    }

    var reg = try generateDataset(allocator, .{ .n_rows = 80, .n_features = 4, .task = .regression, .filter = true, .seed = 22, .max_retries = 10 });
    defer reg.deinit();
    for (reg.x) |v| try std.testing.expect(std.math.isFinite(v));
    for (reg.y) |v| try std.testing.expect(std.math.isFinite(v));
}
