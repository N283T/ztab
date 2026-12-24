//! Pure-Zig XGBoost-compatible depth-wise histogram GBDT trainer, inference engine,
//! and bidirectional official XGBoost JSON (`save_model` / `load_model`) serializer.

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
    n_estimators: usize = 100,
    learning_rate: f64 = 0.1,
    max_depth: usize = 6,
    min_child_weight: f64 = 1.0,
    reg_lambda: f64 = 1.0,
    reg_alpha: f64 = 0.0,
    gamma: f64 = 0.0,
    max_bin: usize = 256,
    subsample: f64 = 1.0,
    colsample_bytree: f64 = 1.0,
    seed: u64 = 42,
};

pub const Tree = struct {
    left_children: []i32,
    right_children: []i32,
    split_indices: []u32,
    split_conditions: []f32,
    default_left: []bool,
    class_idx: usize,

    pub fn deinit(self: Tree, allocator: Allocator) void {
        allocator.free(self.left_children);
        allocator.free(self.right_children);
        allocator.free(self.split_indices);
        allocator.free(self.split_conditions);
        allocator.free(self.default_left);
    }

    pub inline fn predictRow(self: *const Tree, row: []const f32) f64 {
        var node: usize = 0;
        while (true) {
            const left = self.left_children[node];
            if (left < 0) return @floatCast(self.split_conditions[node]);
            const f = self.split_indices[node];
            const val = row[f];
            const go_left = if (std.math.isNan(val))
                self.default_left[node]
            else
                val < self.split_conditions[node];
            node = @intCast(if (go_left) left else self.right_children[node]);
        }
    }
};

pub const Model = struct {
    allocator: Allocator,
    objective: Objective,
    num_class: usize,
    num_features: usize,
    base_scores: []f64, // raw margin per class (len = num_outputs)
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
        self.predictRawPool(null, x, n_rows, out);
    }

    pub fn predictRawPool(self: *const Model, pool: ?*compute.Pool, x: []const f32, n_rows: usize, out: []f64) void {
        const Ctx = struct {
            m: *const Model,
            x: []const f32,
            out: []f64,
            n_out: usize,

            fn body(ctx: *@This(), start: usize, end: usize) void {
                const nf = ctx.m.num_features;
                const no = ctx.n_out;
                for (start..end) |r| {
                    const row = ctx.x[r * nf .. (r + 1) * nf];
                    for (0..no) |c| ctx.out[r * no + c] = ctx.m.base_scores[c];
                    for (ctx.m.trees) |*t| {
                        ctx.out[r * no + t.class_idx] += t.predictRow(row);
                    }
                }
            }
        };
        var ctx: Ctx = .{ .m = self, .x = x, .out = out, .n_out = self.numOutputs() };
        if (pool) |p| {
            if (p.n_workers > 0 and n_rows >= 256) {
                p.parallelFor(n_rows, 32, &ctx, Ctx.body);
                return;
            }
        }
        Ctx.body(&ctx, 0, n_rows);
    }

    pub fn predict(self: *const Model, x: []const f32, n_rows: usize, out: []f64) void {
        self.predictPool(null, x, n_rows, out);
    }

    pub fn predictPool(self: *const Model, pool: ?*compute.Pool, x: []const f32, n_rows: usize, out: []f64) void {
        self.predictRawPool(pool, x, n_rows, out);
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

    /// Save in official XGBoost 3.x JSON format (`xgb.Booster().load_model`).
    pub fn saveJson(self: *const Model, allocator: Allocator, path: []const u8) !void {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(allocator);

        const n_out = self.numOutputs();
        const obj_name: []const u8 = switch (self.objective) {
            .regression => "reg:squarederror",
            .binary => "binary:logistic",
            .multiclass => "multi:softprob",
        };

        try out.appendSlice(allocator, "{\"learner\":{\"attributes\":{},\"feature_names\":[],\"feature_types\":[],\"gradient_booster\":{\"model\":{\"cats\":{\"enc\":[],\"feature_segments\":[],\"sorted_idx\":[]},\"gbtree_model_param\":{\"num_parallel_tree\":\"1\",\"num_trees\":\"");
        try out.print(allocator, "{d}\"}},\"iteration_indptr\":[", .{self.trees.len});

        // iteration_indptr: 0, n_out, 2*n_out, ...
        const n_iters = if (n_out > 0) self.trees.len / n_out else 0;
        for (0..n_iters + 1) |it| {
            if (it > 0) try out.append(allocator, ',');
            try out.print(allocator, "{d}", .{it * n_out});
        }
        try out.appendSlice(allocator, "],\"tree_info\":[");
        for (self.trees, 0..) |t, ti| {
            if (ti > 0) try out.append(allocator, ',');
            try out.print(allocator, "{d}", .{t.class_idx});
        }
        try out.appendSlice(allocator, "],\"trees\":[");
        for (self.trees, 0..) |t, ti| {
            if (ti > 0) try out.append(allocator, ',');
            const nn = t.left_children.len;
            try out.appendSlice(allocator, "{\"base_weights\":[");
            for (0..nn) |i| {
                if (i > 0) try out.append(allocator, ',');
                const v: f64 = if (t.left_children[i] < 0) t.split_conditions[i] else 0.0;
                try out.print(allocator, "{d:.9}", .{v});
            }
            try out.appendSlice(allocator, "],\"categories\":[],\"categories_nodes\":[],\"categories_segments\":[],\"categories_sizes\":[],\"default_left\":[");
            for (0..nn) |i| {
                if (i > 0) try out.append(allocator, ',');
                try out.append(allocator, if (t.default_left[i]) '1' else '0');
            }
            try out.print(allocator, "],\"id\":{d},\"left_children\":[", .{ti});
            for (0..nn) |i| {
                if (i > 0) try out.append(allocator, ',');
                try out.print(allocator, "{d}", .{t.left_children[i]});
            }
            try out.appendSlice(allocator, "],\"loss_changes\":[");
            for (0..nn) |i| {
                if (i > 0) try out.append(allocator, ',');
                try out.appendSlice(allocator, "0.0");
            }
            try out.appendSlice(allocator, "],\"parents\":[");
            const parents = try allocator.alloc(i32, nn);
            defer allocator.free(parents);
            @memset(parents, -1);
            if (nn > 0) parents[0] = 2147483647;
            for (0..nn) |i| {
                if (t.left_children[i] >= 0) parents[@intCast(t.left_children[i])] = @intCast(i);
                if (t.right_children[i] >= 0) parents[@intCast(t.right_children[i])] = @intCast(i);
            }
            for (0..nn) |i| {
                if (i > 0) try out.append(allocator, ',');
                try out.print(allocator, "{d}", .{parents[i]});
            }
            try out.appendSlice(allocator, "],\"right_children\":[");
            for (0..nn) |i| {
                if (i > 0) try out.append(allocator, ',');
                try out.print(allocator, "{d}", .{t.right_children[i]});
            }
            try out.appendSlice(allocator, "],\"split_conditions\":[");
            for (0..nn) |i| {
                if (i > 0) try out.append(allocator, ',');
                try out.print(allocator, "{d:.9}", .{@as(f64, t.split_conditions[i])});
            }
            try out.appendSlice(allocator, "],\"split_indices\":[");
            for (0..nn) |i| {
                if (i > 0) try out.append(allocator, ',');
                try out.print(allocator, "{d}", .{t.split_indices[i]});
            }
            try out.appendSlice(allocator, "],\"split_type\":[");
            for (0..nn) |i| {
                if (i > 0) try out.append(allocator, ',');
                try out.append(allocator, '0');
            }
            try out.appendSlice(allocator, "],\"sum_hessian\":[");
            for (0..nn) |i| {
                if (i > 0) try out.append(allocator, ',');
                try out.appendSlice(allocator, "1.0");
            }
            try out.print(allocator, "],\"tree_param\":{{\"num_deleted\":\"0\",\"num_feature\":\"{d}\",\"num_nodes\":\"{d}\",\"size_leaf_vector\":\"1\"}}}}", .{ self.num_features, nn });
        }

        // Write base_score in XGBoost 3.x stringified bracketed list format.
        // For binary:logistic XGBoost stores probability p = sigmoid(margin).
        try out.appendSlice(allocator, "]},\"name\":\"gbtree\"},\"learner_model_param\":{\"base_score\":\"[");
        for (0..n_out) |c| {
            if (c > 0) try out.append(allocator, ',');
            const bs = if (self.objective == .binary) sigmoid(self.base_scores[c]) else self.base_scores[c];
            try out.print(allocator, "{d:.9}", .{bs});
        }
        const nc_str = if (self.objective == .multiclass) self.num_class else 0;
        try out.print(allocator, "]\",\"boost_from_average\":\"1\",\"num_class\":\"{d}\",\"num_feature\":\"{d}\",\"num_target\":\"1\"}},\"objective\":{{\"name\":\"{s}\"", .{ nc_str, self.num_features, obj_name });
        if (self.objective == .binary) {
            try out.appendSlice(allocator, ",\"reg_loss_param\":{\"scale_pos_weight\":\"1\"}");
        } else if (self.objective == .multiclass) {
            try out.print(allocator, ",\"softmax_multiclass_param\":{{\"num_class\":\"{d}\"}}", .{self.num_class});
        }
        try out.appendSlice(allocator, "}},\"version\":[3,5,0]}");

        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer file.close(io);
        try file.writePositionalAll(io, out.items, 0);
    }

    /// Load official XGBoost 2.x/3.x JSON model (`xgb.Booster.save_model("*.json")`).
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
        const learner = root.get("learner").?.object;
        const obj_name = learner.get("objective").?.object.get("name").?.string;
        const objective: Objective = if (std.mem.startsWith(u8, obj_name, "binary:"))
            .binary
        else if (std.mem.startsWith(u8, obj_name, "multi:"))
            .multiclass
        else
            .regression;

        const lmp = learner.get("learner_model_param").?.object;
        const num_features = try parseJsonInt(lmp.get("num_feature").?);
        const num_class_raw = try parseJsonInt(lmp.get("num_class").?);
        const num_class: usize = if (objective == .multiclass) @max(@as(usize, 2), num_class_raw) else 1;
        const n_out: usize = if (objective == .multiclass) num_class else 1;

        const base_scores = try allocator.alloc(f64, n_out);
        errdefer allocator.free(base_scores);
        @memset(base_scores, 0.0);

        if (lmp.get("base_score")) |bs_val| {
            var bs_str = switch (bs_val) {
                .string => |s| std.mem.trim(u8, s, " \t\r\n"),
                .float => |f| blk: {
                    base_scores[0] = f;
                    break :blk "";
                },
                .integer => |i| blk: {
                    base_scores[0] = @floatFromInt(i);
                    break :blk "";
                },
                else => "",
            };
            if (bs_str.len > 0) {
                if (bs_str[0] == '[' and bs_str[bs_str.len - 1] == ']') {
                    bs_str = bs_str[1 .. bs_str.len - 1];
                }
                var it = std.mem.splitScalar(u8, bs_str, ',');
                var idx: usize = 0;
                while (it.next()) |tok| : (idx += 1) {
                    const trimmed = std.mem.trim(u8, tok, " \t");
                    if (trimmed.len == 0) continue;
                    const v = try std.fmt.parseFloat(f64, trimmed);
                    if (idx < n_out) base_scores[idx] = v;
                }
                if (idx == 1 and n_out > 1) {
                    for (1..n_out) |c| base_scores[c] = base_scores[0];
                }
            }
        }
        // XGBoost stores binary:logistic base_score in probability space (0, 1).
        if (objective == .binary) {
            const p = std.math.clamp(base_scores[0], 1e-12, 1.0 - 1e-12);
            base_scores[0] = @log(p / (1.0 - p));
        }

        const gbm = learner.get("gradient_booster").?.object.get("model").?.object;
        const trees_arr = gbm.get("trees").?.array.items;
        const tree_info_arr = if (gbm.get("tree_info")) |ti| ti.array.items else &[_]std.json.Value{};

        const trees = try allocator.alloc(Tree, trees_arr.len);
        errdefer allocator.free(trees);
        var loaded: usize = 0;
        errdefer for (trees[0..loaded]) |t| t.deinit(allocator);

        for (trees_arr, 0..) |tv, ti| {
            const tobj = tv.object;
            const lc_arr = tobj.get("left_children").?.array.items;
            const rc_arr = tobj.get("right_children").?.array.items;
            const si_arr = tobj.get("split_indices").?.array.items;
            const sc_arr = tobj.get("split_conditions").?.array.items;
            const dl_arr = tobj.get("default_left").?.array.items;
            const nn = lc_arr.len;

            const lc = try allocator.alloc(i32, nn);
            errdefer allocator.free(lc);
            const rc = try allocator.alloc(i32, nn);
            errdefer allocator.free(rc);
            const si = try allocator.alloc(u32, nn);
            errdefer allocator.free(si);
            const sc = try allocator.alloc(f32, nn);
            errdefer allocator.free(sc);
            const dl = try allocator.alloc(bool, nn);
            errdefer allocator.free(dl);

            for (0..nn) |i| {
                lc[i] = @intCast(lc_arr[i].integer);
                rc[i] = @intCast(rc_arr[i].integer);
                si[i] = @intCast(si_arr[i].integer);
                sc[i] = @floatCast(jsonToF64(sc_arr[i]));
                dl[i] = (dl_arr[i].integer != 0);
            }
            const c_idx: usize = if (ti < tree_info_arr.len)
                @intCast(tree_info_arr[ti].integer)
            else if (objective == .multiclass)
                ti % n_out
            else
                0;
            trees[ti] = .{
                .left_children = lc,
                .right_children = rc,
                .split_indices = si,
                .split_conditions = sc,
                .default_left = dl,
                .class_idx = c_idx,
            };
            loaded += 1;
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

fn parseJsonInt(v: std.json.Value) !usize {
    return switch (v) {
        .integer => |i| @intCast(i),
        .string => |s| try std.fmt.parseInt(usize, s, 10),
        else => error.InvalidJsonType,
    };
}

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

inline fn thresholdL1(g: f64, alpha: f64) f64 {
    if (alpha <= 0.0) return g;
    if (g > alpha) return g - alpha;
    if (g < -alpha) return g + alpha;
    return 0.0;
}

inline fn calcWeight(g: f64, h: f64, lambda: f64, alpha: f64) f64 {
    const gt = thresholdL1(g, alpha);
    if (gt == 0.0) return 0.0;
    return -gt / (h + lambda);
}

inline fn calcScore(g: f64, h: f64, lambda: f64, alpha: f64) f64 {
    const gt = thresholdL1(g, alpha);
    if (gt == 0.0) return 0.0;
    return (gt * gt) / (h + lambda);
}

const FeatureBins = struct {
    thresholds: []f32, // sorted split points: bin b corresponds to val < thresholds[b]
    n_bins: usize,
    // quantized[r] in 0..n_bins-1, or NAN_BIN if missing
    const NAN_BIN: u16 = 0xFFFF;
};

const ActiveNode = struct {
    node_idx: usize,
    start: usize,
    end: usize,
    depth: usize,
    g_sum: f64,
    h_sum: f64,
};

const SplitCand = struct {
    found: bool = false,
    gain: f64 = 0.0,
    feat: usize = 0,
    bin: usize = 0,
    default_left: bool = true,
    gl: f64 = 0.0,
    hl: f64 = 0.0,
};

const TreeScratch = struct {
    hist_g: []f64,
    hist_h: []f64,
    row_idxs: []usize,
    tmp_idxs: []usize,
    feat_order: []usize,
    queue: std.ArrayList(ActiveNode) = .empty,
    lc_list: std.ArrayList(i32) = .empty,
    rc_list: std.ArrayList(i32) = .empty,
    si_list: std.ArrayList(u32) = .empty,
    sc_list: std.ArrayList(f32) = .empty,
    dl_list: std.ArrayList(bool) = .empty,
    cands: []SplitCand,

    fn init(allocator: Allocator, n_rows: usize, n_features: usize, max_bin: usize) !TreeScratch {
        const hist_g = try allocator.alloc(f64, max_bin + 1);
        errdefer allocator.free(hist_g);
        const hist_h = try allocator.alloc(f64, max_bin + 1);
        errdefer allocator.free(hist_h);
        const row_idxs = try allocator.alloc(usize, n_rows);
        errdefer allocator.free(row_idxs);
        const tmp_idxs = try allocator.alloc(usize, n_rows);
        errdefer allocator.free(tmp_idxs);
        const feat_order = try allocator.alloc(usize, n_features);
        errdefer allocator.free(feat_order);
        const cands = try allocator.alloc(SplitCand, n_features);
        errdefer allocator.free(cands);
        return .{
            .hist_g = hist_g,
            .hist_h = hist_h,
            .row_idxs = row_idxs,
            .tmp_idxs = tmp_idxs,
            .feat_order = feat_order,
            .cands = cands,
        };
    }

    fn deinit(self: *TreeScratch, allocator: Allocator) void {
        allocator.free(self.hist_g);
        allocator.free(self.hist_h);
        allocator.free(self.row_idxs);
        allocator.free(self.tmp_idxs);
        allocator.free(self.feat_order);
        allocator.free(self.cands);
        self.queue.deinit(allocator);
        self.lc_list.deinit(allocator);
        self.rc_list.deinit(allocator);
        self.si_list.deinit(allocator);
        self.sc_list.deinit(allocator);
        self.dl_list.deinit(allocator);
    }
};

fn evalFeatureBest(
    f: usize,
    bins: []const FeatureBins,
    qdata: []const u16,
    n_rows: usize,
    row_slice: []const usize,
    grads: []const f64,
    hess: []const f64,
    node_g: f64,
    node_h: f64,
    parent_score: f64,
    params: TrainParams,
    hist_g: []f64,
    hist_h: []f64,
) SplitCand {
    const nb = bins[f].n_bins;
    if (nb <= 1) return .{};
    const col_q = qdata[f * n_rows .. (f + 1) * n_rows];
    @memset(hist_g[0..nb], 0.0);
    @memset(hist_h[0..nb], 0.0);
    var nan_g: f64 = 0.0;
    var nan_h: f64 = 0.0;

    for (row_slice) |r| {
        const b = col_q[r];
        if (b == FeatureBins.NAN_BIN) {
            nan_g += grads[r];
            nan_h += hess[r];
        } else {
            hist_g[b] += grads[r];
            hist_h[b] += hess[r];
        }
    }

    var best: SplitCand = .{};
    var gl: f64 = 0.0;
    var hl: f64 = 0.0;
    for (0..nb - 1) |b| {
        gl += hist_g[b];
        hl += hist_h[b];
        const gr = node_g - gl - nan_g;
        const hr = node_h - hl - nan_h;

        if (hl >= params.min_child_weight and (hr + nan_h) >= params.min_child_weight) {
            const gain = 0.5 * (calcScore(gl, hl, params.reg_lambda, params.reg_alpha) +
                calcScore(gr + nan_g, hr + nan_h, params.reg_lambda, params.reg_alpha) - parent_score) - params.gamma;
            if (gain > best.gain) {
                best = .{ .found = true, .gain = gain, .feat = f, .bin = b, .default_left = false, .gl = gl, .hl = hl };
            }
        }
        if ((gl + nan_g) >= params.min_child_weight and hr >= params.min_child_weight) {
            const gain = 0.5 * (calcScore(gl + nan_g, hl + nan_h, params.reg_lambda, params.reg_alpha) +
                calcScore(gr, hr, params.reg_lambda, params.reg_alpha) - parent_score) - params.gamma;
            if (gain > best.gain) {
                best = .{ .found = true, .gain = gain, .feat = f, .bin = b, .default_left = true, .gl = gl + nan_g, .hl = hl + nan_h };
            }
        }
    }
    return best;
}

fn buildXgbTree(
    allocator: Allocator,
    bins: []const FeatureBins,
    qdata: []const u16,
    n_rows: usize,
    n_features: usize,
    max_bin: usize,
    grads: []const f64,
    hess: []const f64,
    class_idx: usize,
    params: TrainParams,
    seed: u64,
    sc: *TreeScratch,
    pool: ?*compute.Pool,
) !Tree {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    var n_sub: usize = 0;
    for (0..n_rows) |r| {
        if (params.subsample >= 1.0 or rng.float(f64) < params.subsample) {
            sc.row_idxs[n_sub] = r;
            n_sub += 1;
        }
    }
    if (n_sub == 0) {
        sc.row_idxs[0] = 0;
        n_sub = 1;
    }

    for (0..n_features) |f| sc.feat_order[f] = f;
    const n_col_sub: usize = if (params.colsample_bytree >= 1.0)
        n_features
    else blk: {
        rng.shuffle(usize, sc.feat_order);
        break :blk @max(@as(usize, 1), @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(n_features)) * params.colsample_bytree))));
    };

    var g_root: f64 = 0;
    var h_root: f64 = 0;
    for (sc.row_idxs[0..n_sub]) |r| {
        g_root += grads[r];
        h_root += hess[r];
    }

    sc.lc_list.clearRetainingCapacity();
    sc.rc_list.clearRetainingCapacity();
    sc.si_list.clearRetainingCapacity();
    sc.sc_list.clearRetainingCapacity();
    sc.dl_list.clearRetainingCapacity();
    sc.queue.clearRetainingCapacity();

    try sc.lc_list.append(allocator, -1);
    try sc.rc_list.append(allocator, -1);
    try sc.si_list.append(allocator, 0);
    try sc.sc_list.append(allocator, @floatCast(params.learning_rate * calcWeight(g_root, h_root, params.reg_lambda, params.reg_alpha)));
    try sc.dl_list.append(allocator, true);
    try sc.queue.append(allocator, .{ .node_idx = 0, .start = 0, .end = n_sub, .depth = 0, .g_sum = g_root, .h_sum = h_root });

    var qhead: usize = 0;
    while (qhead < sc.queue.items.len) : (qhead += 1) {
        const node = sc.queue.items[qhead];
        const total = node.end - node.start;
        if (node.depth >= params.max_depth or total < 2) continue;

        const parent_score = calcScore(node.g_sum, node.h_sum, params.reg_lambda, params.reg_alpha);
        var best: SplitCand = .{};
        const row_slice = sc.row_idxs[node.start..node.end];

        const use_par = if (pool) |p| (p.n_workers > 0 and n_col_sub >= 8 and total >= 64 and max_bin <= 257) else false;
        if (use_par) {
            const Ctx = struct {
                bins: []const FeatureBins,
                qdata: []const u16,
                n_rows: usize,
                feat_order: []const usize,
                row_slice: []const usize,
                grads: []const f64,
                hess: []const f64,
                node_g: f64,
                node_h: f64,
                parent_score: f64,
                params: TrainParams,
                cands: []SplitCand,

                fn body(ctx: *@This(), start: usize, end: usize) void {
                    var hg: [258]f64 = undefined;
                    var hh: [258]f64 = undefined;
                    for (start..end) |fi| {
                        const f = ctx.feat_order[fi];
                        ctx.cands[fi] = evalFeatureBest(
                            f,
                            ctx.bins,
                            ctx.qdata,
                            ctx.n_rows,
                            ctx.row_slice,
                            ctx.grads,
                            ctx.hess,
                            ctx.node_g,
                            ctx.node_h,
                            ctx.parent_score,
                            ctx.params,
                            &hg,
                            &hh,
                        );
                    }
                }
            };
            var ctx: Ctx = .{
                .bins = bins,
                .qdata = qdata,
                .n_rows = n_rows,
                .feat_order = sc.feat_order[0..n_col_sub],
                .row_slice = row_slice,
                .grads = grads,
                .hess = hess,
                .node_g = node.g_sum,
                .node_h = node.h_sum,
                .parent_score = parent_score,
                .params = params,
                .cands = sc.cands[0..n_col_sub],
            };
            pool.?.parallelFor(n_col_sub, 2, &ctx, Ctx.body);
            for (sc.cands[0..n_col_sub]) |cand| {
                if (cand.found and cand.gain > best.gain) best = cand;
            }
        } else {
            for (sc.feat_order[0..n_col_sub]) |f| {
                const cand = evalFeatureBest(
                    f,
                    bins,
                    qdata,
                    n_rows,
                    row_slice,
                    grads,
                    hess,
                    node.g_sum,
                    node.h_sum,
                    parent_score,
                    params,
                    sc.hist_g,
                    sc.hist_h,
                );
                if (cand.found and cand.gain > best.gain) best = cand;
            }
        }

        if (!best.found) continue;

        const col_q = qdata[best.feat * n_rows .. (best.feat + 1) * n_rows];
        var l_cnt: usize = 0;
        var r_cnt: usize = 0;
        for (row_slice) |r| {
            const b = col_q[r];
            const go_l = if (b == FeatureBins.NAN_BIN) best.default_left else (b <= best.bin);
            if (go_l) {
                sc.tmp_idxs[l_cnt] = r;
                l_cnt += 1;
            } else {
                sc.tmp_idxs[total - 1 - r_cnt] = r;
                r_cnt += 1;
            }
        }
        if (l_cnt == 0 or r_cnt == 0) continue;
        @memcpy(sc.row_idxs[node.start .. node.start + total], sc.tmp_idxs[0..total]);

        const left_idx: usize = sc.lc_list.items.len;
        const right_idx: usize = left_idx + 1;
        const best_gr = node.g_sum - best.gl;
        const best_hr = node.h_sum - best.hl;

        sc.lc_list.items[node.node_idx] = @intCast(left_idx);
        sc.rc_list.items[node.node_idx] = @intCast(right_idx);
        sc.si_list.items[node.node_idx] = @intCast(best.feat);
        sc.sc_list.items[node.node_idx] = bins[best.feat].thresholds[best.bin];
        sc.dl_list.items[node.node_idx] = best.default_left;

        try sc.lc_list.append(allocator, -1);
        try sc.rc_list.append(allocator, -1);
        try sc.si_list.append(allocator, 0);
        try sc.sc_list.append(allocator, @floatCast(params.learning_rate * calcWeight(best.gl, best.hl, params.reg_lambda, params.reg_alpha)));
        try sc.dl_list.append(allocator, true);

        try sc.lc_list.append(allocator, -1);
        try sc.rc_list.append(allocator, -1);
        try sc.si_list.append(allocator, 0);
        try sc.sc_list.append(allocator, @floatCast(params.learning_rate * calcWeight(best_gr, best_hr, params.reg_lambda, params.reg_alpha)));
        try sc.dl_list.append(allocator, true);

        try sc.queue.append(allocator, .{ .node_idx = left_idx, .start = node.start, .end = node.start + l_cnt, .depth = node.depth + 1, .g_sum = best.gl, .h_sum = best.hl });
        try sc.queue.append(allocator, .{ .node_idx = right_idx, .start = node.start + l_cnt, .end = node.end, .depth = node.depth + 1, .g_sum = best_gr, .h_sum = best_hr });
    }

    const lc = try allocator.dupe(i32, sc.lc_list.items);
    errdefer allocator.free(lc);
    const rc = try allocator.dupe(i32, sc.rc_list.items);
    errdefer allocator.free(rc);
    const si = try allocator.dupe(u32, sc.si_list.items);
    errdefer allocator.free(si);
    const scond = try allocator.dupe(f32, sc.sc_list.items);
    errdefer allocator.free(scond);
    const dl = try allocator.dupe(bool, sc.dl_list.items);
    return .{
        .left_children = lc,
        .right_children = rc,
        .split_indices = si,
        .split_conditions = scond,
        .default_left = dl,
        .class_idx = class_idx,
    };
}

fn dupeTree(allocator: Allocator, src: Tree) !Tree {
    const lc = try allocator.dupe(i32, src.left_children);
    errdefer allocator.free(lc);
    const rc = try allocator.dupe(i32, src.right_children);
    errdefer allocator.free(rc);
    const si = try allocator.dupe(u32, src.split_indices);
    errdefer allocator.free(si);
    const sc = try allocator.dupe(f32, src.split_conditions);
    errdefer allocator.free(sc);
    const dl = try allocator.dupe(bool, src.default_left);
    return .{
        .left_children = lc,
        .right_children = rc,
        .split_indices = si,
        .split_conditions = sc,
        .default_left = dl,
        .class_idx = src.class_idx,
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
    const n_out: usize = if (params.objective == .multiclass) @max(@as(usize, 2), params.num_class) else 1;
    const base_scores = try allocator.alloc(f64, n_out);
    errdefer allocator.free(base_scores);

    if (params.objective == .regression) {
        var sum: f64 = 0;
        for (y[0..n_rows]) |v| sum += v;
        base_scores[0] = if (n_rows > 0) sum / @as(f64, @floatFromInt(n_rows)) else 0.0;
    } else if (params.objective == .binary) {
        var pos: f64 = 0;
        for (y[0..n_rows]) |v| {
            if (v > 0.5) pos += 1.0;
        }
        const p = std.math.clamp(if (n_rows > 0) pos / @as(f64, @floatFromInt(n_rows)) else 0.5, 1e-6, 1.0 - 1e-6);
        base_scores[0] = @log(p / (1.0 - p));
    } else {
        @memset(base_scores, 0.0);
    }

    // Build quantile bins per feature once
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
                var lo: usize = 0;
                var hi: usize = thrs.len;
                while (lo < hi) {
                    const mid = lo + ((hi - lo) >> 1);
                    if (v < thrs[mid]) hi = mid else lo = mid + 1;
                }
                col_q[r] = @intCast(lo);
            }
        }
    }

    // SoA predictions [n_out, n_rows] for cache locality and zero false sharing across classes
    const preds = try allocator.alloc(f64, n_out * n_rows);
    defer allocator.free(preds);
    for (0..n_out) |c| {
        @memset(preds[c * n_rows .. (c + 1) * n_rows], base_scores[c]);
    }

    const grads = try allocator.alloc(f64, n_out * n_rows);
    defer allocator.free(grads);
    const hess = try allocator.alloc(f64, n_out * n_rows);
    defer allocator.free(hess);
    const probs = try allocator.alloc(f64, n_out);
    defer allocator.free(probs);

    const n_trees = params.n_estimators * n_out;
    const trees = try allocator.alloc(Tree, n_trees);
    errdefer allocator.free(trees);
    var built: usize = 0;
    errdefer for (trees[0..built]) |t| t.deinit(allocator);

    const par_classes = if (pool) |p| (n_out > 1 and p.n_workers > 0) else false;
    const n_cls_workers: usize = if (par_classes) @min(n_out, pool.?.n_threads) else 1;
    const worker_sc = try allocator.alloc(TreeScratch, n_cls_workers);
    var ws_init: usize = 0;
    defer {
        const ws_alloc = if (par_classes) std.heap.smp_allocator else allocator;
        for (worker_sc[0..ws_init]) |*ws| ws.deinit(ws_alloc);
        allocator.free(worker_sc);
    }
    const ws_alloc = if (par_classes) std.heap.smp_allocator else allocator;
    while (ws_init < n_cls_workers) : (ws_init += 1) {
        worker_sc[ws_init] = try TreeScratch.init(ws_alloc, n_rows, n_features, max_bin);
    }

    const tmp_trees: []Tree = if (par_classes) try allocator.alloc(Tree, n_out) else &.{};
    defer if (par_classes) allocator.free(tmp_trees);

    for (0..params.n_estimators) |round| {
        // Compute gradients & hessians once for all outputs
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
                    hess[r] = @max(p * (1.0 - p), 1e-16);
                }
            },
            .multiclass => {
                for (0..n_rows) |r| {
                    var m: f64 = preds[r];
                    for (1..n_out) |k| m = @max(m, preds[k * n_rows + r]);
                    var s: f64 = 0.0;
                    for (0..n_out) |k| {
                        const ev = @exp(preds[k * n_rows + r] - m);
                        probs[k] = ev;
                        s += ev;
                    }
                    const inv_s = if (s > 0.0) 1.0 / s else 0.0;
                    const y_cls: usize = @intFromFloat(@round(y[r]));
                    for (0..n_out) |k| {
                        const p = probs[k] * inv_s;
                        const target: f64 = if (y_cls == k) 1.0 else 0.0;
                        grads[k * n_rows + r] = p - target;
                        hess[k * n_rows + r] = @max(2.0 * p * (1.0 - p), 1e-16);
                    }
                }
            },
        }

        if (par_classes) {
            const Ctx = struct {
                bins: []const FeatureBins,
                qdata: []const u16,
                x: []const f32,
                y_preds: []f64,
                grads: []const f64,
                hess: []const f64,
                n_rows: usize,
                n_features: usize,
                n_out: usize,
                max_bin: usize,
                params: TrainParams,
                round: usize,
                worker_sc: []TreeScratch,
                n_workers: usize,
                tmp_trees: []Tree,
                err_flag: std.atomic.Value(u8) = .init(0),

                fn body(ctx: *@This(), start: usize, end: usize) void {
                    for (start..end) |wi| {
                        const c0 = (wi * ctx.n_out) / ctx.n_workers;
                        const c1 = ((wi + 1) * ctx.n_out) / ctx.n_workers;
                        for (c0..c1) |c| {
                            const seed = ctx.params.seed +% @as(u64, ctx.round) *% 10007 +% @as(u64, c);
                            const g_col = ctx.grads[c * ctx.n_rows .. (c + 1) * ctx.n_rows];
                            const h_col = ctx.hess[c * ctx.n_rows .. (c + 1) * ctx.n_rows];
                            const tree = buildXgbTree(
                                std.heap.smp_allocator,
                                ctx.bins,
                                ctx.qdata,
                                ctx.n_rows,
                                ctx.n_features,
                                ctx.max_bin,
                                g_col,
                                h_col,
                                c,
                                ctx.params,
                                seed,
                                &ctx.worker_sc[wi],
                                null,
                            ) catch {
                                ctx.err_flag.store(1, .release);
                                return;
                            };
                            ctx.tmp_trees[c] = tree;
                            const p_col = ctx.y_preds[c * ctx.n_rows .. (c + 1) * ctx.n_rows];
                            for (0..ctx.n_rows) |r| {
                                p_col[r] += tree.predictRow(ctx.x[r * ctx.n_features .. (r + 1) * ctx.n_features]);
                            }
                        }
                    }
                }
            };
            var ctx: Ctx = .{
                .bins = bins,
                .qdata = qdata,
                .x = x,
                .y_preds = preds,
                .grads = grads,
                .hess = hess,
                .n_rows = n_rows,
                .n_features = n_features,
                .n_out = n_out,
                .max_bin = max_bin,
                .params = params,
                .round = round,
                .worker_sc = worker_sc,
                .n_workers = n_cls_workers,
                .tmp_trees = tmp_trees,
            };
            pool.?.parallelFor(n_cls_workers, 1, &ctx, Ctx.body);
            if (ctx.err_flag.load(.acquire) != 0) return error.OutOfMemory;
            for (0..n_out) |c| {
                const tt = tmp_trees[c];
                defer tt.deinit(std.heap.smp_allocator);
                trees[built] = try dupeTree(allocator, tt);
                built += 1;
            }
        } else {
            for (0..n_out) |c| {
                const seed = params.seed +% @as(u64, round) *% 10007 +% @as(u64, c);
                const g_col = grads[c * n_rows .. (c + 1) * n_rows];
                const h_col = hess[c * n_rows .. (c + 1) * n_rows];
                const tree = try buildXgbTree(
                    allocator,
                    bins,
                    qdata,
                    n_rows,
                    n_features,
                    max_bin,
                    g_col,
                    h_col,
                    c,
                    params,
                    seed,
                    &worker_sc[0],
                    if (n_out == 1) pool else null,
                );
                trees[built] = tree;
                built += 1;
                const p_col = preds[c * n_rows .. (c + 1) * n_rows];
                for (0..n_rows) |r| {
                    p_col[r] += tree.predictRow(x[r * n_features .. (r + 1) * n_features]);
                }
            }
        }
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

test "xgboost train and predict regression, binary, multiclass with NaNs" {
    const allocator = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(123);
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
        x[r * f + 1] = if (r % 13 == 0) std.math.nan(f32) else b;
        x[r * f + 2] = c;
        x[r * f + 3] = d;
        y_reg[r] = 2.0 * a - 1.5 * b + 0.5 * c * c;
        y_bin[r] = if (a + 0.8 * b > 0.0) 1.0 else 0.0;
        y_mc[r] = if (a < -0.6) 0.0 else if (a > 0.6) 2.0 else 1.0;
    }

    var m_reg = try train(allocator, x, y_reg, n, f, .{ .objective = .regression, .n_estimators = 40, .learning_rate = 0.15, .max_depth = 4 }, null);
    defer m_reg.deinit();
    const p_reg = try allocator.alloc(f64, n);
    defer allocator.free(p_reg);
    m_reg.predict(x, n, p_reg);
    var mse: f64 = 0;
    for (0..n) |r| mse += (p_reg[r] - y_reg[r]) * (p_reg[r] - y_reg[r]);
    mse /= @as(f64, @floatFromInt(n));
    try std.testing.expect(mse < 1.5);

    var m_bin = try train(allocator, x, y_bin, n, f, .{ .objective = .binary, .n_estimators = 30, .learning_rate = 0.2, .max_depth = 3 }, null);
    defer m_bin.deinit();
    m_bin.predict(x, n, p_reg);
    var correct: usize = 0;
    for (0..n) |r| {
        const pred: f64 = if (p_reg[r] >= 0.5) 1.0 else 0.0;
        if (pred == y_bin[r]) correct += 1;
    }
    try std.testing.expect(correct > 140);

    var m_mc = try train(allocator, x, y_mc, n, f, .{ .objective = .multiclass, .num_class = 3, .n_estimators = 30, .learning_rate = 0.2, .max_depth = 3 }, null);
    defer m_mc.deinit();
    const p_mc = try allocator.alloc(f64, n * 3);
    defer allocator.free(p_mc);
    m_mc.predict(x, n, p_mc);
    correct = 0;
    for (0..n) |r| {
        var best: usize = 0;
        for (1..3) |k| if (p_mc[r * 3 + k] > p_mc[r * 3 + best]) {
            best = k;
        };
        if (best == @as(usize, @intFromFloat(y_mc[r]))) correct += 1;
    }
    try std.testing.expect(correct > 145);
}
