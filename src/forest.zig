//! Pure-Zig Random Forest & ExtraTrees (Classification & Regression) with native NaN routing
//! and ExtraTrees OOB p-value filtering for NanoTabICL synthetic prior generation.

const std = @import("std");
const Allocator = std.mem.Allocator;
const compute = @import("compute.zig");

pub const Mode = enum { rf, et };
pub const Task = enum { classification, regression };

pub const TrainParams = struct {
    mode: Mode = .rf,
    task: Task = .classification,
    n_trees: usize = 100,
    max_depth: usize = 16,
    min_samples_leaf: usize = 1,
    num_class: usize = 1,
    max_features: usize = 0, // 0 = auto (sqrt(F) for clf, max(1, F/3) for reg)
    bootstrap: bool = true,
    seed: u64 = 42,
};

const Node = struct {
    feature: u32 = 0,
    threshold: f32 = 0.0,
    nan_left: bool = true,
    left: i32 = -1,
    right: i32 = -1,
    leaf_offset: u32 = 0,
};

pub const Tree = struct {
    nodes: []Node,
    leaf_vals: []f64, // flattened [n_leaves, out_dim]
    out_dim: usize,

    pub fn deinit(self: Tree, allocator: Allocator) void {
        allocator.free(self.nodes);
        allocator.free(self.leaf_vals);
    }

    pub inline fn predictRow(self: *const Tree, row: []const f32) []const f64 {
        var ni: usize = 0;
        while (true) {
            const nd = self.nodes[ni];
            if (nd.left < 0) return self.leaf_vals[nd.leaf_offset .. nd.leaf_offset + self.out_dim];
            const v = row[nd.feature];
            const go_l = if (std.math.isNan(v)) nd.nan_left else (v <= nd.threshold);
            ni = @intCast(if (go_l) nd.left else nd.right);
        }
    }
};

pub const Model = struct {
    allocator: Allocator,
    task: Task,
    num_features: usize,
    out_dim: usize,
    trees: []Tree,

    pub fn deinit(self: *Model) void {
        for (self.trees) |t| t.deinit(self.allocator);
        self.allocator.free(self.trees);
        self.* = undefined;
    }

    pub fn predict(self: *const Model, x: []const f32, n_rows: usize, out: []f64) void {
        self.predictPool(null, x, n_rows, out);
    }

    pub fn predictPool(self: *const Model, pool: ?*compute.Pool, x: []const f32, n_rows: usize, out: []f64) void {
        const inv: f64 = if (self.trees.len > 0) 1.0 / @as(f64, @floatFromInt(self.trees.len)) else 0.0;
        const Ctx = struct {
            m: *const Model,
            x: []const f32,
            out: []f64,
            inv: f64,

            fn body(ctx: *@This(), start: usize, end: usize) void {
                const od = ctx.m.out_dim;
                const nf = ctx.m.num_features;
                for (start..end) |r| {
                    const dst = ctx.out[r * od .. (r + 1) * od];
                    @memset(dst, 0.0);
                    const row = ctx.x[r * nf .. (r + 1) * nf];
                    for (ctx.m.trees) |*t| {
                        const lv = t.predictRow(row);
                        for (0..od) |k| dst[k] += lv[k];
                    }
                    for (0..od) |k| dst[k] *= ctx.inv;
                }
            }
        };
        var ctx: Ctx = .{ .m = self, .x = x, .out = out, .inv = inv };
        if (pool) |p| {
            if (p.n_workers > 0 and n_rows >= 128) {
                p.parallelFor(n_rows, 32, &ctx, Ctx.body);
                return;
            }
        }
        Ctx.body(&ctx, 0, n_rows);
    }
};

fn buildTree(
    allocator: Allocator,
    x: []const f32,
    y_mat: []const f64, // [n_rows, out_dim] (one-hot for clf, target vector for reg)
    n_rows: usize,
    n_features: usize,
    out_dim: usize,
    params: TrainParams,
    rng: std.Random,
    oob_mask: ?[]bool,
) !Tree {
    const indices = try allocator.alloc(usize, n_rows);
    defer allocator.free(indices);
    const tmp_idx = try allocator.alloc(usize, n_rows);
    defer allocator.free(tmp_idx);
    const feat_perm = try allocator.alloc(usize, n_features);
    defer allocator.free(feat_perm);
    for (0..n_features) |f| feat_perm[f] = f;

    if (oob_mask) |om| @memset(om, true);
    if (params.bootstrap) {
        for (0..n_rows) |i| {
            const pick = rng.intRangeLessThan(usize, 0, n_rows);
            indices[i] = pick;
            if (oob_mask) |om| om[pick] = false;
        }
    } else {
        for (0..n_rows) |i| indices[i] = i;
    }

    const max_feat: usize = if (params.max_features > 0)
        @min(params.max_features, n_features)
    else if (params.task == .classification)
        @max(@as(usize, 1), @as(usize, @intFromFloat(@sqrt(@as(f64, @floatFromInt(n_features))))))
    else
        @max(@as(usize, 1), n_features / 3);

    var nodes: std.ArrayList(Node) = .empty;
    defer nodes.deinit(allocator);
    var leaf_vals: std.ArrayList(f64) = .empty;
    defer leaf_vals.deinit(allocator);

    const StackItem = struct {
        node_idx: usize,
        start: usize,
        end: usize,
        depth: usize,
    };
    var stack: std.ArrayList(StackItem) = .empty;
    defer stack.deinit(allocator);

    const sum_all = try allocator.alloc(f64, out_dim);
    defer allocator.free(sum_all);
    const sum_l = try allocator.alloc(f64, out_dim);
    defer allocator.free(sum_l);
    const sum_r = try allocator.alloc(f64, out_dim);
    defer allocator.free(sum_r);
    const nan_sum = try allocator.alloc(f64, out_dim);
    defer allocator.free(nan_sum);

    const pair_vals = try allocator.alloc(f32, n_rows);
    defer allocator.free(pair_vals);

    try nodes.append(allocator, .{});
    try stack.append(allocator, .{ .node_idx = 0, .start = 0, .end = n_rows, .depth = 0 });

    const is_clf = (params.task == .classification);
    const min_leaf = @max(@as(usize, 1), params.min_samples_leaf);

    while (stack.items.len > 0) {
        const item = stack.pop().?;
        const count = item.end - item.start;

        // Compute node target sum
        @memset(sum_all, 0.0);
        for (indices[item.start..item.end]) |r| {
            for (0..out_dim) |k| sum_all[k] += y_mat[r * out_dim + k];
        }

        // Check pure node / depth / min samples
        var pure = true;
        if (is_clf) {
            const inv_c = 1.0 / @as(f64, @floatFromInt(count));
            var non_zero: usize = 0;
            for (0..out_dim) |k| if (sum_all[k] * inv_c > 1e-12) {
                non_zero += 1;
            };
            pure = (non_zero <= 1);
        } else {
            var ss: f64 = 0;
            const inv_c = 1.0 / @as(f64, @floatFromInt(count));
            for (0..out_dim) |k| {
                const mean = sum_all[k] * inv_c;
                for (indices[item.start..item.end]) |r| {
                    const d = y_mat[r * out_dim + k] - mean;
                    ss += d * d;
                }
            }
            pure = (ss < 1e-12);
        }

        const makeLeaf = item.depth >= params.max_depth or count < 2 * min_leaf or pure;
        if (!makeLeaf) {
            // Shuffle features to inspect max_feat candidates
            rng.shuffle(usize, feat_perm);

            // Parent score (higher is better): sum_k (sum_k^2 / count)
            // Notice maximizing (score_L + score_R) simultaneously minimizes Gini AND minimizes MSE!
            var best_score: f64 = 0.0;
            for (0..out_dim) |k| best_score += (sum_all[k] * sum_all[k]) / @as(f64, @floatFromInt(count));
            const parent_score = best_score;

            var best_feat: usize = 0;
            var best_thr: f32 = 0.0;
            var best_nan_l: bool = true;
            var found = false;

            for (feat_perm[0..max_feat]) |f| {
                var f_min: f32 = std.math.inf(f32);
                var f_max: f32 = -std.math.inf(f32);
                var n_fin: usize = 0;
                for (indices[item.start..item.end]) |r| {
                    const v = x[r * n_features + f];
                    if (!std.math.isNan(v)) {
                        if (v < f_min) f_min = v;
                        if (v > f_max) f_max = v;
                        pair_vals[n_fin] = v;
                        n_fin += 1;
                    }
                }
                if (n_fin == 0 or !(f_max > f_min)) continue;

                // Candidate thresholds
                var cand_thrs: [16]f32 = undefined;
                var n_cand: usize = 0;
                if (params.mode == .et) {
                    cand_thrs[0] = f_min + rng.float(f32) * (f_max - f_min);
                    n_cand = 1;
                } else {
                    std.sort.pdq(f32, pair_vals[0..n_fin], {}, std.sort.asc(f32));
                    const steps = @min(n_fin - 1, @as(usize, 16));
                    for (0..steps) |si| {
                        const idx = ((si + 1) * n_fin) / (steps + 1);
                        const a = pair_vals[if (idx > 0) idx - 1 else 0];
                        const b = pair_vals[@min(idx, n_fin - 1)];
                        if (b > a) {
                            const mid: f32 = 0.5 * (a + b);
                            if (n_cand == 0 or mid > cand_thrs[n_cand - 1]) {
                                cand_thrs[n_cand] = mid;
                                n_cand += 1;
                            }
                        }
                    }
                    if (n_cand == 0) {
                        cand_thrs[0] = 0.5 * (f_min + f_max);
                        n_cand = 1;
                    }
                }

                for (cand_thrs[0..n_cand]) |thr| {
                    @memset(sum_l, 0.0);
                    @memset(sum_r, 0.0);
                    @memset(nan_sum, 0.0);
                    var nl: usize = 0;
                    var nr: usize = 0;
                    var nn: usize = 0;
                    for (indices[item.start..item.end]) |r| {
                        const v = x[r * n_features + f];
                        if (std.math.isNan(v)) {
                            nn += 1;
                            for (0..out_dim) |k| nan_sum[k] += y_mat[r * out_dim + k];
                        } else if (v <= thr) {
                            nl += 1;
                            for (0..out_dim) |k| sum_l[k] += y_mat[r * out_dim + k];
                        } else {
                            nr += 1;
                            for (0..out_dim) |k| sum_r[k] += y_mat[r * out_dim + k];
                        }
                    }

                    // NaN -> left
                    if (nl + nn >= min_leaf and nr >= min_leaf) {
                        var sc: f64 = 0.0;
                        const dl_f: f64 = @floatFromInt(nl + nn);
                        const dr_f: f64 = @floatFromInt(nr);
                        for (0..out_dim) |k| {
                            const lv = sum_l[k] + nan_sum[k];
                            const rv = sum_r[k];
                            sc += (lv * lv) / dl_f + (rv * rv) / dr_f;
                        }
                        if (sc > best_score) {
                            best_score = sc;
                            best_feat = f;
                            best_thr = thr;
                            best_nan_l = true;
                            found = true;
                        }
                    }
                    // NaN -> right
                    if (nl >= min_leaf and nr + nn >= min_leaf and nn > 0) {
                        var sc: f64 = 0.0;
                        const dl_f: f64 = @floatFromInt(nl);
                        const dr_f: f64 = @floatFromInt(nr + nn);
                        for (0..out_dim) |k| {
                            const lv = sum_l[k];
                            const rv = sum_r[k] + nan_sum[k];
                            sc += (lv * lv) / dl_f + (rv * rv) / dr_f;
                        }
                        if (sc > best_score) {
                            best_score = sc;
                            best_feat = f;
                            best_thr = thr;
                            best_nan_l = false;
                            found = true;
                        }
                    }
                }
            }

            if (found and best_score > parent_score + 1e-12) {
                var lc: usize = 0;
                var rc: usize = 0;
                for (indices[item.start..item.end]) |r| {
                    const v = x[r * n_features + best_feat];
                    const go_l = if (std.math.isNan(v)) best_nan_l else (v <= best_thr);
                    if (go_l) {
                        tmp_idx[lc] = r;
                        lc += 1;
                    } else {
                        tmp_idx[count - 1 - rc] = r;
                        rc += 1;
                    }
                }
                if (lc >= min_leaf and rc >= min_leaf) {
                    @memcpy(indices[item.start..item.end], tmp_idx[0..count]);
                    const li = nodes.items.len;
                    const ri = li + 1;
                    nodes.items[item.node_idx] = .{
                        .feature = @intCast(best_feat),
                        .threshold = best_thr,
                        .nan_left = best_nan_l,
                        .left = @intCast(li),
                        .right = @intCast(ri),
                    };
                    try nodes.append(allocator, .{});
                    try nodes.append(allocator, .{});
                    try stack.append(allocator, .{ .node_idx = ri, .start = item.start + lc, .end = item.end, .depth = item.depth + 1 });
                    try stack.append(allocator, .{ .node_idx = li, .start = item.start, .end = item.start + lc, .depth = item.depth + 1 });
                    continue;
                }
            }
        }

        // Emit leaf
        const off: u32 = @intCast(leaf_vals.items.len);
        const inv_c = 1.0 / @as(f64, @floatFromInt(count));
        for (0..out_dim) |k| try leaf_vals.append(allocator, sum_all[k] * inv_c);
        nodes.items[item.node_idx] = .{ .left = -1, .right = -1, .leaf_offset = off };
    }

    return .{
        .nodes = try nodes.toOwnedSlice(allocator),
        .leaf_vals = try leaf_vals.toOwnedSlice(allocator),
        .out_dim = out_dim,
    };
}

pub fn train(
    allocator: Allocator,
    x: []const f32,
    y: []const f64,
    n_rows: usize,
    n_features: usize,
    params: TrainParams,
    pool: ?*compute.Pool,
) !Model {
    const out_dim: usize = if (params.task == .classification) @max(@as(usize, 2), params.num_class) else 1;
    const y_mat = try allocator.alloc(f64, n_rows * out_dim);
    defer allocator.free(y_mat);
    @memset(y_mat, 0.0);
    if (params.task == .classification) {
        for (0..n_rows) |r| {
            const c = @min(@as(usize, @intFromFloat(@round(y[r]))), out_dim - 1);
            y_mat[r * out_dim + c] = 1.0;
        }
    } else {
        for (0..n_rows) |r| y_mat[r] = y[r];
    }

    const trees = try allocator.alloc(Tree, params.n_trees);
    errdefer allocator.free(trees);
    var built: usize = 0;
    errdefer for (trees[0..built]) |t| t.deinit(allocator);

    const use_par = if (pool) |p| (p.n_workers > 0 and params.n_trees >= 4) else false;
    if (use_par) {
        const tmp_trees = try allocator.alloc(Tree, params.n_trees);
        defer allocator.free(tmp_trees);
        const Ctx = struct {
            x: []const f32,
            y_mat: []const f64,
            n_rows: usize,
            n_features: usize,
            out_dim: usize,
            params: TrainParams,
            tmp_trees: []Tree,
            err_flag: std.atomic.Value(u8) = .init(0),

            fn body(ctx: *@This(), start: usize, end: usize) void {
                for (start..end) |ti| {
                    var prng = std.Random.DefaultPrng.init(ctx.params.seed +% @as(u64, ti) *% 0x9E3779B97F4A7C15);
                    ctx.tmp_trees[ti] = buildTree(
                        std.heap.smp_allocator,
                        ctx.x,
                        ctx.y_mat,
                        ctx.n_rows,
                        ctx.n_features,
                        ctx.out_dim,
                        ctx.params,
                        prng.random(),
                        null,
                    ) catch {
                        ctx.err_flag.store(1, .release);
                        return;
                    };
                }
            }
        };
        var ctx: Ctx = .{
            .x = x,
            .y_mat = y_mat,
            .n_rows = n_rows,
            .n_features = n_features,
            .out_dim = out_dim,
            .params = params,
            .tmp_trees = tmp_trees,
        };
        pool.?.parallelFor(params.n_trees, 1, &ctx, Ctx.body);
        if (ctx.err_flag.load(.acquire) != 0) {
            for (tmp_trees) |t| t.deinit(std.heap.smp_allocator);
            return error.OutOfMemory;
        }
        for (0..params.n_trees) |ti| {
            const tt = tmp_trees[ti];
            defer tt.deinit(std.heap.smp_allocator);
            const nodes = try allocator.dupe(Node, tt.nodes);
            errdefer allocator.free(nodes);
            const lvs = try allocator.dupe(f64, tt.leaf_vals);
            trees[ti] = .{ .nodes = nodes, .leaf_vals = lvs, .out_dim = tt.out_dim };
            built += 1;
        }
    } else {
        var prng = std.Random.DefaultPrng.init(params.seed);
        const rng = prng.random();
        for (0..params.n_trees) |ti| {
            trees[ti] = try buildTree(allocator, x, y_mat, n_rows, n_features, out_dim, params, rng, null);
            built += 1;
        }
    }

    return .{
        .allocator = allocator,
        .task = params.task,
        .num_features = n_features,
        .out_dim = out_dim,
        .trees = trees,
    };
}

/// ExtraTrees OOB bootstrap p-value check matching NanoTabICL's `prior.py`:
/// 25 trees, bootstrap=true, max_depth=6, 200 bootstrap resamples of MSE improvement over mean baseline.
pub fn extraTreesOobPval(
    allocator: Allocator,
    x: []const f32,
    y_mat: []const f64, // [n_rows, y_dim]
    n_rows: usize,
    n_features: usize,
    y_dim: usize,
    seed: u64,
) !f64 {
    if (n_rows < 8) return 1.0;
    const params: TrainParams = .{
        .mode = .et,
        .task = .regression,
        .n_trees = 25,
        .max_depth = 6,
        .min_samples_leaf = 1,
        .max_features = n_features,
        .bootstrap = true,
        .seed = seed,
    };

    const oob_sum = try allocator.alloc(f64, n_rows * y_dim);
    defer allocator.free(oob_sum);
    @memset(oob_sum, 0.0);
    const oob_cnt = try allocator.alloc(usize, n_rows);
    defer allocator.free(oob_cnt);
    @memset(oob_cnt, 0);
    const oob_mask = try allocator.alloc(bool, n_rows);
    defer allocator.free(oob_mask);

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (0..params.n_trees) |_| {
        var tree = try buildTree(allocator, x, y_mat, n_rows, n_features, y_dim, params, rng, oob_mask);
        defer tree.deinit(allocator);
        for (0..n_rows) |r| {
            if (!oob_mask[r]) continue;
            const lv = tree.predictRow(x[r * n_features .. (r + 1) * n_features]);
            for (0..y_dim) |k| oob_sum[r * y_dim + k] += lv[k];
            oob_cnt[r] += 1;
        }
    }

    const y_mean = try allocator.alloc(f64, y_dim);
    defer allocator.free(y_mean);
    @memset(y_mean, 0.0);
    for (0..n_rows) |r| {
        for (0..y_dim) |k| y_mean[k] += y_mat[r * y_dim + k];
    }
    for (0..y_dim) |k| y_mean[k] /= @as(f64, @floatFromInt(n_rows));

    var imps: std.ArrayList(f64) = .empty;
    defer imps.deinit(allocator);
    for (0..n_rows) |r| {
        if (oob_cnt[r] == 0) continue;
        const inv = 1.0 / @as(f64, @floatFromInt(oob_cnt[r]));
        var imp: f64 = 0.0;
        for (0..y_dim) |k| {
            const yt = y_mat[r * y_dim + k];
            const base_e = yt - y_mean[k];
            const pred_e = yt - oob_sum[r * y_dim + k] * inv;
            imp += base_e * base_e - pred_e * pred_e;
        }
        try imps.append(allocator, imp);
    }
    if (imps.items.len < 4) return 1.0;

    var boot_rng = std.Random.DefaultPrng.init(0);
    const br = boot_rng.random();
    const n_boot: usize = 200;
    var non_pos: usize = 0;
    for (0..n_boot) |_| {
        var s: f64 = 0.0;
        for (0..imps.items.len) |_| {
            const idx = br.intRangeLessThan(usize, 0, imps.items.len);
            s += imps.items[idx];
        }
        if (s <= 0.0) non_pos += 1;
    }
    return @as(f64, @floatFromInt(non_pos)) / @as(f64, @floatFromInt(n_boot));
}

test "random forest, extra trees, and OOB p-value filter" {
    const allocator = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(7);
    const rand = rng.random();

    const n: usize = 120;
    const f: usize = 4;
    const x = try allocator.alloc(f32, n * f);
    defer allocator.free(x);
    const y_clf = try allocator.alloc(f64, n);
    defer allocator.free(y_clf);
    const y_reg = try allocator.alloc(f64, n);
    defer allocator.free(y_reg);
    const y_noise = try allocator.alloc(f64, n);
    defer allocator.free(y_noise);

    for (0..n) |r| {
        const a = (rand.float(f32) - 0.5) * 4.0;
        const b = (rand.float(f32) - 0.5) * 4.0;
        x[r * f + 0] = a;
        x[r * f + 1] = if (r % 17 == 0) std.math.nan(f32) else b;
        x[r * f + 2] = (rand.float(f32) - 0.5) * 4.0;
        x[r * f + 3] = (rand.float(f32) - 0.5) * 4.0;
        y_clf[r] = if (a * b > 0.0) 1.0 else 0.0;
        y_reg[r] = 2.0 * a - b;
        y_noise[r] = rand.floatNorm(f64);
    }

    var rf = try train(allocator, x, y_clf, n, f, .{ .mode = .rf, .task = .classification, .n_trees = 40, .num_class = 2 }, null);
    defer rf.deinit();
    const p = try allocator.alloc(f64, n * 2);
    defer allocator.free(p);
    rf.predict(x, n, p);
    var ok: usize = 0;
    for (0..n) |r| {
        const pred: f64 = if (p[r * 2 + 1] >= p[r * 2 + 0]) 1.0 else 0.0;
        if (pred == y_clf[r]) ok += 1;
    }
    try std.testing.expect(ok > 105);

    const pval_sig = try extraTreesOobPval(allocator, x, y_reg, n, f, 1, 1);
    const pval_noise = try extraTreesOobPval(allocator, x, y_noise, n, f, 1, 1);
    try std.testing.expect(pval_sig < 0.05);
    try std.testing.expect(pval_noise > 0.05);
}
