//! Pure-Zig CatBoost-style Oblivious (Symmetric) Decision Trees GBDT.
//!
//! Every node at depth `d` shares the same `(feature, threshold, nan_right)` split,
//! yielding branchless bitmask inference over `2^depth` leaves and strong regularization.

const std = @import("std");
const Allocator = std.mem.Allocator;
const compute = @import("compute.zig");

pub const Objective = enum {
    regression,
    binary,
    multiclass,
};

pub const TrainParams = struct {
    objective: Objective = .regression,
    num_class: usize = 1,
    n_estimators: usize = 200,
    learning_rate: f64 = 0.06,
    depth: usize = 6,
    l2_leaf_reg: f64 = 3.0,
    max_bin: usize = 128,
    seed: u64 = 42,
};

pub const Split = struct {
    feature: u32,
    threshold: f32,
    nan_right: bool,
};

pub const Tree = struct {
    splits: []Split, // length = depth (level 0 = MSB of leaf index)
    leaf_values: []f64, // length = (1 << depth) * n_out
    n_out: usize,

    pub fn deinit(self: Tree, allocator: Allocator) void {
        allocator.free(self.splits);
        allocator.free(self.leaf_values);
    }

    pub inline fn leafIndex(self: *const Tree, row: []const f32) usize {
        var idx: usize = 0;
        for (self.splits) |sp| {
            const v = row[sp.feature];
            const go_right = if (std.math.isNan(v)) sp.nan_right else (v > sp.threshold);
            idx = (idx << 1) | @intFromBool(go_right);
        }
        return idx;
    }
};

pub const Model = struct {
    allocator: Allocator,
    objective: Objective,
    num_class: usize,
    num_features: usize,
    base_scores: []f64,
    trees: []Tree,

    pub fn deinit(self: *Model) void {
        for (self.trees) |t| t.deinit(self.allocator);
        self.allocator.free(self.trees);
        self.allocator.free(self.base_scores);
        self.* = undefined;
    }

    pub fn numOutputs(self: *const Model) usize {
        return if (self.objective == .multiclass) self.num_class else 1;
    }

    pub fn predictRaw(self: *const Model, x: []const f32, n_rows: usize, out: []f64) void {
        const n_out = self.numOutputs();
        for (0..n_rows) |r| {
            const row = x[r * self.num_features .. (r + 1) * self.num_features];
            for (0..n_out) |c| out[r * n_out + c] = self.base_scores[c];
            for (self.trees) |*t| {
                const li = t.leafIndex(row);
                for (0..n_out) |c| out[r * n_out + c] += t.leaf_values[li * n_out + c];
            }
        }
    }

    pub fn predict(self: *const Model, x: []const f32, n_rows: usize, out: []f64) void {
        self.predictRaw(x, n_rows, out);
        const n_out = self.numOutputs();
        switch (self.objective) {
            .regression => {},
            .binary => {
                for (0..n_rows) |r| out[r] = sigmoid(out[r]);
            },
            .multiclass => {
                for (0..n_rows) |r| {
                    const row = out[r * n_out .. (r + 1) * n_out];
                    var m: f64 = row[0];
                    for (row[1..]) |v| m = @max(m, v);
                    var s: f64 = 0;
                    for (row) |*v| {
                        v.* = @exp(v.* - m);
                        s += v.*;
                    }
                    const inv = if (s > 0) 1.0 / s else 0.0;
                    for (row) |*v| v.* *= inv;
                }
            },
        }
    }

    /// Save in CatBoost-style oblivious-tree JSON format.
    pub fn saveJson(self: *const Model, allocator: Allocator, path: []const u8) !void {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(allocator);

        const n_out = self.numOutputs();
        const obj_name: []const u8 = switch (self.objective) {
            .regression => "RMSE",
            .binary => "Logloss",
            .multiclass => "MultiClass",
        };
        try out.print(allocator, "{{\"model_info\":{{\"loss_function\":\"{s}\",\"num_features\":{d},\"num_class\":{d}}},\"scale_and_bias\":[1.0,[", .{ obj_name, self.num_features, self.num_class });
        for (0..n_out) |c| {
            if (c > 0) try out.append(allocator, ',');
            try out.print(allocator, "{d:.9}", .{self.base_scores[c]});
        }
        try out.appendSlice(allocator, "]],\"oblivious_trees\":[");
        for (self.trees, 0..) |t, ti| {
            if (ti > 0) try out.append(allocator, ',');
            try out.appendSlice(allocator, "{\"splits\":[");
            for (t.splits, 0..) |sp, si| {
                if (si > 0) try out.append(allocator, ',');
                try out.print(allocator, "{{\"float_feature_index\":{d},\"border\":{d:.9},\"nan_mode\":\"{s}\"}}", .{ sp.feature, @as(f64, sp.threshold), if (sp.nan_right) "Max" else "Min" });
            }
            try out.appendSlice(allocator, "],\"leaf_values\":[");
            for (t.leaf_values, 0..) |lv, li| {
                if (li > 0) try out.append(allocator, ',');
                try out.print(allocator, "{d:.9}", .{lv});
            }
            try out.appendSlice(allocator, "]}");
        }
        try out.appendSlice(allocator, "]}");

        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer file.close(io);
        try file.writePositionalAll(io, out.items, 0);
    }

    /// Load CatBoost-style oblivious-tree JSON (supports both ztab and CatBoost `save_model(format="json")`).
    pub fn loadJson(allocator: Allocator, path: []const u8) !Model {
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        const raw = try allocator.alloc(u8, @intCast(stat.size));
        defer allocator.free(raw);
        var read_total: usize = 0;
        while (read_total < raw.len) {
            const n = try file.readPositionalAll(io, raw[read_total..], read_total);
            if (n == 0) break;
            read_total += n;
        }

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw[0..read_total], .{});
        defer parsed.deinit();
        const root = parsed.value.object;

        var objective: Objective = .regression;
        var num_class: usize = 1;
        var num_features: usize = 0;
        if (root.get("model_info")) |mi_v| {
            const mi = mi_v.object;
            if (mi.get("loss_function")) |lf| {
                const s = lf.string;
                if (std.mem.indexOf(u8, s, "Logloss") != null or std.mem.indexOf(u8, s, "CrossEntropy") != null) {
                    objective = .binary;
                } else if (std.mem.indexOf(u8, s, "MultiClass") != null) {
                    objective = .multiclass;
                }
            }
            if (mi.get("num_class")) |nc| num_class = @intCast(nc.integer);
            if (mi.get("num_features")) |nf| num_features = @intCast(nf.integer);
        }

        var n_out: usize = if (objective == .multiclass) @max(@as(usize, 2), num_class) else 1;
        var scale: f64 = 1.0;
        var base_list: []const std.json.Value = &.{};
        if (root.get("scale_and_bias")) |sb_v| {
            const sb = sb_v.array.items;
            if (sb.len >= 2) {
                scale = jsonToF64(sb[0]);
                if (sb[1] == .array) {
                    base_list = sb[1].array.items;
                    if (base_list.len > 1) {
                        objective = .multiclass;
                        num_class = base_list.len;
                        n_out = base_list.len;
                    }
                }
            }
        }
        const base_scores = try allocator.alloc(f64, n_out);
        errdefer allocator.free(base_scores);
        @memset(base_scores, 0.0);
        for (0..@min(n_out, base_list.len)) |c| base_scores[c] = jsonToF64(base_list[c]);

        // Optional CatBoost `features_info.float_features` border table for official CatBoost JSON
        const float_feats = if (root.get("features_info")) |fi|
            if (fi.object.get("float_features")) |ff| ff.array.items else &[_]std.json.Value{}
        else
            &[_]std.json.Value{};
        if (num_features == 0 and float_feats.len > 0) num_features = float_feats.len;

        const trees_arr = root.get("oblivious_trees").?.array.items;
        const trees = try allocator.alloc(Tree, trees_arr.len);
        errdefer allocator.free(trees);
        var built: usize = 0;
        errdefer for (trees[0..built]) |t| t.deinit(allocator);

        for (trees_arr, 0..) |tv, ti| {
            const tobj = tv.object;
            const sp_arr = if (tobj.get("splits")) |sv| sv.array.items else &[_]std.json.Value{};
            const lv_arr = tobj.get("leaf_values").?.array.items;
            const depth = sp_arr.len;

            const splits = try allocator.alloc(Split, depth);
            errdefer allocator.free(splits);
            for (0..depth) |d| {
                const so = sp_arr[d].object;
                const fi: usize = if (so.get("float_feature_index")) |fv| @intCast(fv.integer) else 0;
                if (fi + 1 > num_features) num_features = fi + 1;
                var border: f32 = 0.0;
                if (so.get("border")) |bv| {
                    border = @floatCast(jsonToF64(bv));
                } else if (so.get("border_index")) |bi_v| {
                    const bi: usize = @intCast(bi_v.integer);
                    if (fi < float_feats.len) {
                        const ff = float_feats[fi].object;
                        if (ff.get("borders")) |bs| {
                            if (bi < bs.array.items.len) border = @floatCast(jsonToF64(bs.array.items[bi]));
                        }
                    }
                }
                const nan_right = if (so.get("nan_mode")) |nm|
                    std.mem.eql(u8, nm.string, "Max")
                else if (fi < float_feats.len)
                    if (float_feats[fi].object.get("nan_value_treatment")) |nt|
                        std.mem.eql(u8, nt.string, "AsTrue")
                    else
                        false
                else
                    false;
                // CatBoost JSON stores splits in LSB-first order (bit 0 = split[0]); ztab stores MSB-first.
                const dst_idx = if (root.get("model_info") != null) d else (depth - 1 - d);
                splits[dst_idx] = .{ .feature = @intCast(fi), .threshold = border, .nan_right = nan_right };
            }

            const leaf_values = try allocator.alloc(f64, lv_arr.len);
            errdefer allocator.free(leaf_values);
            for (0..lv_arr.len) |i| leaf_values[i] = jsonToF64(lv_arr[i]) * scale;

            trees[ti] = .{ .splits = splits, .leaf_values = leaf_values, .n_out = n_out };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .objective = objective,
            .num_class = num_class,
            .num_features = num_features,
            .base_scores = base_scores,
            .trees = trees,
        };
    }
};

fn jsonToF64(v: std.json.Value) f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => 0.0,
    };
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

const FeatureBins = struct {
    thresholds: []f32, // bin b means val <= thresholds[b]
    n_bins: usize,
    const NAN_BIN: u16 = 0xFFFF;
};

const LevelScratch = struct {
    nan_g: []f64,
    nan_h: []f64,
    hist_g: []f64,
    hist_h: []f64,
    run_g: []f64,
    run_h: []f64,

    fn init(allocator: Allocator, max_leaves: usize, max_bin: usize, n_out: usize) !LevelScratch {
        const nan_g = try allocator.alloc(f64, max_leaves * n_out);
        errdefer allocator.free(nan_g);
        const nan_h = try allocator.alloc(f64, max_leaves * n_out);
        errdefer allocator.free(nan_h);
        const hist_g = try allocator.alloc(f64, max_leaves * max_bin * n_out);
        errdefer allocator.free(hist_g);
        const hist_h = try allocator.alloc(f64, max_leaves * max_bin * n_out);
        errdefer allocator.free(hist_h);
        const run_g = try allocator.alloc(f64, max_leaves * n_out);
        errdefer allocator.free(run_g);
        const run_h = try allocator.alloc(f64, max_leaves * n_out);
        return .{
            .nan_g = nan_g,
            .nan_h = nan_h,
            .hist_g = hist_g,
            .hist_h = hist_h,
            .run_g = run_g,
            .run_h = run_h,
        };
    }

    fn deinit(self: LevelScratch, allocator: Allocator) void {
        allocator.free(self.nan_g);
        allocator.free(self.nan_h);
        allocator.free(self.hist_g);
        allocator.free(self.hist_h);
        allocator.free(self.run_g);
        allocator.free(self.run_h);
    }
};

const LevelCand = struct {
    found: bool = false,
    score: f64 = -std.math.inf(f64),
    feat: usize = 0,
    bin: usize = 0,
    nan_right: bool = false,
};

fn evalFeatureRange(
    f0: usize,
    f1: usize,
    bins: []const FeatureBins,
    qdata: []const u16,
    row_leaf: []const usize,
    grads: []const f64,
    hess: []const f64,
    bucket_g_tot: []const f64,
    bucket_h_tot: []const f64,
    n_rows: usize,
    n_buckets: usize,
    n_out: usize,
    reg: f64,
    base_best: f64,
    sc: LevelScratch,
) LevelCand {
    var best: LevelCand = .{ .score = base_best };
    for (f0..f1) |f| {
        const nb = bins[f].n_bins;
        if (nb <= 1) continue;
        const col_q = qdata[f * n_rows .. (f + 1) * n_rows];

        @memset(sc.hist_g[0 .. n_buckets * nb * n_out], 0.0);
        @memset(sc.hist_h[0 .. n_buckets * nb * n_out], 0.0);
        @memset(sc.nan_g[0 .. n_buckets * n_out], 0.0);
        @memset(sc.nan_h[0 .. n_buckets * n_out], 0.0);

        for (0..n_rows) |r| {
            const bk = row_leaf[r];
            const q = col_q[r];
            if (q == FeatureBins.NAN_BIN) {
                for (0..n_out) |c| {
                    sc.nan_g[bk * n_out + c] += grads[r * n_out + c];
                    sc.nan_h[bk * n_out + c] += hess[r * n_out + c];
                }
            } else {
                const off = (bk * nb + q) * n_out;
                for (0..n_out) |c| {
                    sc.hist_g[off + c] += grads[r * n_out + c];
                    sc.hist_h[off + c] += hess[r * n_out + c];
                }
            }
        }

        @memset(sc.run_g[0 .. n_buckets * n_out], 0.0);
        @memset(sc.run_h[0 .. n_buckets * n_out], 0.0);
        for (0..nb - 1) |bi| {
            var score_nr: f64 = 0.0;
            var score_nl: f64 = 0.0;
            for (0..n_buckets) |bk| {
                const hoff = (bk * nb + bi) * n_out;
                const boff = bk * n_out;
                for (0..n_out) |c| {
                    sc.run_g[boff + c] += sc.hist_g[hoff + c];
                    sc.run_h[boff + c] += sc.hist_h[hoff + c];
                    const gl = sc.run_g[boff + c];
                    const hl = sc.run_h[boff + c];
                    const ng = sc.nan_g[boff + c];
                    const nh = sc.nan_h[boff + c];
                    const gr = bucket_g_tot[boff + c] - gl - ng;
                    const hr = bucket_h_tot[boff + c] - hl - nh;
                    score_nr += (gl * gl) / (hl + reg) + ((gr + ng) * (gr + ng)) / (hr + nh + reg);
                    score_nl += ((gl + ng) * (gl + ng)) / (hl + nh + reg) + (gr * gr) / (hr + reg);
                }
            }
            if (score_nr > best.score) {
                best = .{ .found = true, .score = score_nr, .feat = f, .bin = bi, .nan_right = true };
            }
            if (score_nl > best.score) {
                best = .{ .found = true, .score = score_nl, .feat = f, .bin = bi, .nan_right = false };
            }
        }
    }
    return best;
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
    const n_out: usize = if (params.objective == .multiclass) @max(@as(usize, 2), params.num_class) else 1;
    const base_scores = try allocator.alloc(f64, n_out);
    errdefer allocator.free(base_scores);

    if (params.objective == .regression) {
        var s: f64 = 0;
        for (y[0..n_rows]) |v| s += v;
        base_scores[0] = if (n_rows > 0) s / @as(f64, @floatFromInt(n_rows)) else 0.0;
    } else if (params.objective == .binary) {
        var pos: f64 = 0;
        for (y[0..n_rows]) |v| if (v > 0.5) {
            pos += 1.0;
        };
        const p = std.math.clamp(if (n_rows > 0) pos / @as(f64, @floatFromInt(n_rows)) else 0.5, 1e-6, 1.0 - 1e-6);
        base_scores[0] = @log(p / (1.0 - p));
    } else {
        @memset(base_scores, 0.0);
    }

    // Build quantile borders once
    const max_bin = @max(@as(usize, 2), params.max_bin);
    var bins = try allocator.alloc(FeatureBins, n_features);
    defer {
        for (bins) |b| allocator.free(b.thresholds);
        allocator.free(bins);
    }
    const qdata = try allocator.alloc(u16, n_features * n_rows);
    defer allocator.free(qdata);
    const tmp_vals = try allocator.alloc(f32, n_rows);
    defer allocator.free(tmp_vals);

    for (0..n_features) |f| {
        var cnt: usize = 0;
        for (0..n_rows) |r| {
            const v = x[r * n_features + f];
            if (!std.math.isNan(v) and std.math.isFinite(v)) {
                tmp_vals[cnt] = v;
                cnt += 1;
            }
        }
        std.sort.pdq(f32, tmp_vals[0..cnt], {}, std.sort.asc(f32));
        var thr_list: std.ArrayList(f32) = .empty;
        errdefer thr_list.deinit(allocator);
        if (cnt > 1) {
            const step = @max(@as(usize, 1), (cnt + max_bin - 1) / max_bin);
            var last_v = tmp_vals[0];
            var i: usize = step;
            while (i < cnt and thr_list.items.len < max_bin - 1) : (i += step) {
                const v = tmp_vals[i];
                if (v > last_v) {
                    const mid: f32 = 0.5 * (last_v + v);
                    if (thr_list.items.len == 0 or mid > thr_list.items[thr_list.items.len - 1]) {
                        try thr_list.append(allocator, mid);
                    }
                    last_v = v;
                }
            }
        }
        const thrs = try thr_list.toOwnedSlice(allocator);
        bins[f] = .{ .thresholds = thrs, .n_bins = thrs.len + 1 };

        const col_q = qdata[f * n_rows .. (f + 1) * n_rows];
        for (0..n_rows) |r| {
            const v = x[r * n_features + f];
            if (std.math.isNan(v)) {
                col_q[r] = FeatureBins.NAN_BIN;
            } else {
                // bin b satisfies v <= thresholds[b] (matches go_right = v > threshold)
                var lo: usize = 0;
                var hi: usize = thrs.len;
                while (lo < hi) {
                    const mid = lo + ((hi - lo) >> 1);
                    if (v <= thrs[mid]) hi = mid else lo = mid + 1;
                }
                col_q[r] = @intCast(lo);
            }
        }
    }

    const depth = @min(params.depth, @as(usize, 10));
    const max_leaves: usize = @as(usize, 1) << @intCast(depth);

    const preds = try allocator.alloc(f64, n_rows * n_out);
    defer allocator.free(preds);
    for (0..n_rows) |r| {
        for (0..n_out) |c| preds[r * n_out + c] = base_scores[c];
    }

    const grads = try allocator.alloc(f64, n_rows * n_out);
    defer allocator.free(grads);
    const hess = try allocator.alloc(f64, n_rows * n_out);
    defer allocator.free(hess);
    const probs = try allocator.alloc(f64, n_out);
    defer allocator.free(probs);
    const row_leaf = try allocator.alloc(usize, n_rows);
    defer allocator.free(row_leaf);

    const bucket_g_tot = try allocator.alloc(f64, max_leaves * n_out);
    defer allocator.free(bucket_g_tot);
    const bucket_h_tot = try allocator.alloc(f64, max_leaves * n_out);
    defer allocator.free(bucket_h_tot);

    const use_par = if (pool) |p| (p.n_workers > 0 and n_features >= 4) else false;
    const n_chunks: usize = if (use_par) @min(n_features, pool.?.n_threads) else 1;
    const scratches = try allocator.alloc(LevelScratch, n_chunks);
    var sc_init: usize = 0;
    defer {
        for (scratches[0..sc_init]) |sc| sc.deinit(allocator);
        allocator.free(scratches);
    }
    while (sc_init < n_chunks) : (sc_init += 1) {
        scratches[sc_init] = try LevelScratch.init(allocator, max_leaves, max_bin, n_out);
    }
    const chunk_cands = try allocator.alloc(LevelCand, n_chunks);
    defer allocator.free(chunk_cands);

    const trees = try allocator.alloc(Tree, params.n_estimators);
    errdefer allocator.free(trees);
    var built: usize = 0;
    errdefer for (trees[0..built]) |t| t.deinit(allocator);

    const reg = params.l2_leaf_reg;

    for (0..params.n_estimators) |_| {
        // Gradients and Hessians for all outputs
        switch (params.objective) {
            .regression => {
                for (0..n_rows) |r| {
                    grads[r] = preds[r] - y[r];
                    hess[r] = 1.0;
                }
            },
            .binary => {
                for (0..n_rows) |r| {
                    const p = sigmoid(preds[r]);
                    grads[r] = p - y[r];
                    hess[r] = @max(p * (1.0 - p), 1e-12);
                }
            },
            .multiclass => {
                for (0..n_rows) |r| {
                    const rp = preds[r * n_out .. (r + 1) * n_out];
                    var m: f64 = rp[0];
                    for (rp[1..]) |v| m = @max(m, v);
                    var s: f64 = 0;
                    for (0..n_out) |c| {
                        const ev = @exp(rp[c] - m);
                        probs[c] = ev;
                        s += ev;
                    }
                    const target_c: usize = @intFromFloat(@round(y[r]));
                    for (0..n_out) |c| {
                        const p = probs[c] / s;
                        const t: f64 = if (c == target_c) 1.0 else 0.0;
                        grads[r * n_out + c] = p - t;
                        hess[r * n_out + c] = @max(p * (1.0 - p), 1e-12);
                    }
                }
            },
        }

        @memset(row_leaf, 0);
        const splits = try allocator.alloc(Split, depth);
        errdefer allocator.free(splits);
        var actual_depth: usize = 0;

        for (0..depth) |d| {
            const n_buckets: usize = @as(usize, 1) << @intCast(d);
            @memset(bucket_g_tot[0 .. n_buckets * n_out], 0.0);
            @memset(bucket_h_tot[0 .. n_buckets * n_out], 0.0);
            for (0..n_rows) |r| {
                const b = row_leaf[r];
                for (0..n_out) |c| {
                    bucket_g_tot[b * n_out + c] += grads[r * n_out + c];
                    bucket_h_tot[b * n_out + c] += hess[r * n_out + c];
                }
            }

            var best_score: f64 = -1.0;
            for (0..n_buckets * n_out) |i| {
                const g = bucket_g_tot[i];
                const h = bucket_h_tot[i];
                best_score = if (best_score < 0) (g * g) / (h + reg) else best_score + (g * g) / (h + reg);
            }
            const base_score_level = best_score;
            var best: LevelCand = .{ .score = base_score_level };
            if (use_par) {
                const Ctx = struct {
                    bins: []const FeatureBins,
                    qdata: []const u16,
                    row_leaf: []const usize,
                    grads: []const f64,
                    hess: []const f64,
                    bucket_g_tot: []const f64,
                    bucket_h_tot: []const f64,
                    n_rows: usize,
                    n_features: usize,
                    n_buckets: usize,
                    n_out: usize,
                    n_chunks: usize,
                    reg: f64,
                    base_score_level: f64,
                    scratches: []const LevelScratch,
                    chunk_cands: []LevelCand,

                    fn body(ctx: *@This(), start: usize, end: usize) void {
                        for (start..end) |ci| {
                            const f0 = (ci * ctx.n_features) / ctx.n_chunks;
                            const f1 = ((ci + 1) * ctx.n_features) / ctx.n_chunks;
                            ctx.chunk_cands[ci] = evalFeatureRange(
                                f0,
                                f1,
                                ctx.bins,
                                ctx.qdata,
                                ctx.row_leaf,
                                ctx.grads,
                                ctx.hess,
                                ctx.bucket_g_tot,
                                ctx.bucket_h_tot,
                                ctx.n_rows,
                                ctx.n_buckets,
                                ctx.n_out,
                                ctx.reg,
                                ctx.base_score_level,
                                ctx.scratches[ci],
                            );
                        }
                    }
                };
                var ctx: Ctx = .{
                    .bins = bins,
                    .qdata = qdata,
                    .row_leaf = row_leaf,
                    .grads = grads,
                    .hess = hess,
                    .bucket_g_tot = bucket_g_tot,
                    .bucket_h_tot = bucket_h_tot,
                    .n_rows = n_rows,
                    .n_features = n_features,
                    .n_buckets = n_buckets,
                    .n_out = n_out,
                    .n_chunks = n_chunks,
                    .reg = reg,
                    .base_score_level = base_score_level,
                    .scratches = scratches,
                    .chunk_cands = chunk_cands,
                };
                pool.?.parallelFor(n_chunks, 1, &ctx, Ctx.body);
                for (chunk_cands) |cand| {
                    if (cand.found and cand.score > best.score) best = cand;
                }
            } else {
                best = evalFeatureRange(
                    0,
                    n_features,
                    bins,
                    qdata,
                    row_leaf,
                    grads,
                    hess,
                    bucket_g_tot,
                    bucket_h_tot,
                    n_rows,
                    n_buckets,
                    n_out,
                    reg,
                    base_score_level,
                    scratches[0],
                );
            }

            if (!best.found or best.score <= base_score_level + 1e-12) break;

            const thr = bins[best.feat].thresholds[best.bin];
            splits[d] = .{ .feature = @intCast(best.feat), .threshold = thr, .nan_right = best.nan_right };
            actual_depth = d + 1;

            for (0..n_rows) |r| {
                const v = x[r * n_features + best.feat];
                const go_right = if (std.math.isNan(v)) best.nan_right else (v > thr);
                row_leaf[r] = (row_leaf[r] << 1) | @intFromBool(go_right);
            }
        }

        const n_leaves: usize = @as(usize, 1) << @intCast(actual_depth);
        const leaf_values = try allocator.alloc(f64, n_leaves * n_out);
        errdefer allocator.free(leaf_values);
        @memset(bucket_g_tot[0 .. n_leaves * n_out], 0.0);
        @memset(bucket_h_tot[0 .. n_leaves * n_out], 0.0);
        for (0..n_rows) |r| {
            const li = row_leaf[r];
            for (0..n_out) |c| {
                bucket_g_tot[li * n_out + c] += grads[r * n_out + c];
                bucket_h_tot[li * n_out + c] += hess[r * n_out + c];
            }
        }
        for (0..n_leaves * n_out) |i| {
            leaf_values[i] = -params.learning_rate * bucket_g_tot[i] / (bucket_h_tot[i] + reg);
        }

        // Update predictions
        for (0..n_rows) |r| {
            const li = row_leaf[r];
            for (0..n_out) |c| preds[r * n_out + c] += leaf_values[li * n_out + c];
        }

        const final_splits = if (actual_depth == depth) splits else blk: {
            const s2 = try allocator.dupe(Split, splits[0..actual_depth]);
            allocator.free(splits);
            break :blk s2;
        };
        trees[built] = .{ .splits = final_splits, .leaf_values = leaf_values, .n_out = n_out };
        built += 1;
    }

    return .{
        .allocator = allocator,
        .objective = params.objective,
        .num_class = n_out,
        .num_features = n_features,
        .base_scores = base_scores,
        .trees = trees,
    };
}

test "catboost oblivious trees regression, binary, multiclass with NaNs" {
    const allocator = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(321);
    const rand = rng.random();

    const n: usize = 160;
    const f: usize = 4;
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
        const d = (rand.float(f32) - 0.5) * 4.0;
        x[r * f + 0] = a;
        x[r * f + 1] = if (r % 11 == 0) std.math.nan(f32) else b;
        x[r * f + 2] = c;
        x[r * f + 3] = d;
        y_reg[r] = 2.0 * a - b + 0.5 * c * c;
        y_bin[r] = if (a + b > 0.0) 1.0 else 0.0;
        y_mc[r] = if (a < -0.6) 0.0 else if (a > 0.6) 2.0 else 1.0;
    }

    var m_reg = try train(allocator, x, y_reg, n, f, .{ .objective = .regression, .n_estimators = 80, .learning_rate = 0.1, .depth = 4 }, null);
    defer m_reg.deinit();
    const p = try allocator.alloc(f64, n);
    defer allocator.free(p);
    m_reg.predict(x, n, p);
    var mse: f64 = 0;
    for (0..n) |r| mse += (p[r] - y_reg[r]) * (p[r] - y_reg[r]);
    mse /= @as(f64, @floatFromInt(n));
    try std.testing.expect(mse < 1.5);

    var m_bin = try train(allocator, x, y_bin, n, f, .{ .objective = .binary, .n_estimators = 60, .learning_rate = 0.12, .depth = 4 }, null);
    defer m_bin.deinit();
    m_bin.predict(x, n, p);
    var ok: usize = 0;
    for (0..n) |r| {
        const pred: f64 = if (p[r] >= 0.5) 1.0 else 0.0;
        if (pred == y_bin[r]) ok += 1;
    }
    try std.testing.expect(ok > 140);

    var m_mc = try train(allocator, x, y_mc, n, f, .{ .objective = .multiclass, .num_class = 3, .n_estimators = 60, .learning_rate = 0.12, .depth = 4 }, null);
    defer m_mc.deinit();
    const p_mc = try allocator.alloc(f64, n * 3);
    defer allocator.free(p_mc);
    m_mc.predict(x, n, p_mc);
    ok = 0;
    for (0..n) |r| {
        var best: usize = 0;
        for (1..3) |k| if (p_mc[r * 3 + k] > p_mc[r * 3 + best]) {
            best = k;
        };
        if (best == @as(usize, @intFromFloat(y_mc[r]))) ok += 1;
    }
    try std.testing.expect(ok > 145);
}
