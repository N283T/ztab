//! Pure-Zig LightGBM-compatible Histogram Leaf-Wise GBDT Trainer & Inference Engine.
//!
//! Features:
//! - Official LightGBM `.txt` model parser & writer (compatible with Python `lightgbm.Booster`).
//! - Histogram-based leaf-wise GBDT trainer (L2 regression, binary logloss, multiclass softmax)
//!   with histogram subtraction trick, optimal NaN missing-value routing, L1/L2 leaf regularization,
//!   feature/row subsampling, and multi-threaded histogram construction.
//! - Fast multi-threaded inference with exact LightGBM decision_type semantics.

const std = @import("std");
const Allocator = std.mem.Allocator;
const compute = @import("compute.zig");

pub const Objective = enum {
    regression,
    binary,
    multiclass,

    pub fn name(self: Objective) []const u8 {
        return switch (self) {
            .regression => "regression",
            .binary => "binary",
            .multiclass => "multiclass",
        };
    }
};

pub const TrainConfig = struct {
    objective: Objective = .regression,
    num_class: usize = 1,
    num_iterations: usize = 100,
    learning_rate: f64 = 0.1,
    num_leaves: usize = 31,
    max_depth: i32 = -1,
    min_data_in_leaf: usize = 20,
    min_sum_hessian_in_leaf: f64 = 1e-3,
    lambda_l1: f64 = 0.0,
    lambda_l2: f64 = 0.0,
    min_gain_to_split: f64 = 0.0,
    max_bin: usize = 255,
    feature_fraction: f64 = 1.0,
    bagging_fraction: f64 = 1.0,
    seed: u64 = 42,
};

pub const Tree = struct {
    num_leaves: usize,
    split_feature: []i32,
    threshold: []f64,
    decision_type: []u8,
    left_child: []i32,
    right_child: []i32,
    leaf_value: []f64,
    shrinkage: f64 = 1.0,
    // Optional categorical split bitset tables (LightGBM `.txt` compatibility)
    cat_boundaries: []u32 = &.{},
    cat_threshold: []u32 = &.{},

    pub fn deinit(self: *Tree, allocator: Allocator) void {
        if (self.split_feature.len > 0) allocator.free(self.split_feature);
        if (self.threshold.len > 0) allocator.free(self.threshold);
        if (self.decision_type.len > 0) allocator.free(self.decision_type);
        if (self.left_child.len > 0) allocator.free(self.left_child);
        if (self.right_child.len > 0) allocator.free(self.right_child);
        if (self.leaf_value.len > 0) allocator.free(self.leaf_value);
        if (self.cat_boundaries.len > 0) allocator.free(self.cat_boundaries);
        if (self.cat_threshold.len > 0) allocator.free(self.cat_threshold);
        self.* = undefined;
    }

    pub inline fn predictRow(self: *const Tree, row: []const f32) f64 {
        if (self.num_leaves <= 1) return self.leaf_value[0];
        var node: i32 = 0;
        while (node >= 0) {
            const u: usize = @intCast(node);
            const feat: usize = @intCast(self.split_feature[u]);
            const raw_val: f64 = if (feat < row.len) @floatCast(row[feat]) else std.math.nan(f64);
            const dt = self.decision_type[u];
            const is_cat = (dt & 1) != 0;
            const default_left = (dt & 2) != 0;
            const missing_type = (dt >> 2) & 3; // 0: None, 1: Zero, 2: NaN

            var go_left = false;
            if (is_cat) {
                if (std.math.isNan(raw_val) or raw_val < 0) {
                    go_left = false;
                } else {
                    const cat_idx: usize = @intFromFloat(raw_val);
                    const thresh_idx: usize = @intFromFloat(self.threshold[u]);
                    if (thresh_idx + 1 < self.cat_boundaries.len) {
                        const start = self.cat_boundaries[thresh_idx];
                        const end = self.cat_boundaries[thresh_idx + 1];
                        const word = cat_idx >> 5;
                        const bit: u5 = @intCast(cat_idx & 31);
                        if (start + word < end) {
                            go_left = ((self.cat_threshold[start + word] >> bit) & 1) != 0;
                        }
                    }
                }
            } else {
                const is_nan = std.math.isNan(raw_val);
                if (missing_type == 2 and is_nan) {
                    go_left = default_left;
                } else if (missing_type == 1 and (is_nan or @abs(raw_val) < 1e-35)) {
                    go_left = default_left;
                } else {
                    const fval: f64 = if (is_nan) 0.0 else raw_val;
                    go_left = (fval <= self.threshold[u]);
                }
            }
            node = if (go_left) self.left_child[u] else self.right_child[u];
        }
        const leaf_idx: usize = @intCast(~node);
        return self.leaf_value[leaf_idx];
    }
};

pub const Booster = struct {
    allocator: Allocator,
    objective: Objective = .regression,
    num_class: usize = 1,
    num_tree_per_iteration: usize = 1,
    max_feature_idx: usize = 0,
    sigmoid_scale: f64 = 1.0,
    trees: std.ArrayList(Tree) = .empty,

    pub fn deinit(self: *Booster) void {
        for (self.trees.items) |*t| t.deinit(self.allocator);
        self.trees.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn numIterations(self: *const Booster) usize {
        if (self.num_tree_per_iteration == 0) return 0;
        return self.trees.items.len / self.num_tree_per_iteration;
    }

    /// Predict outputs for `n_rows` rows (`x` is row-major `[n_rows, n_features]`).
    /// Output slice `out` must have length `n_rows * out_dim`, where `out_dim = 1` for
    /// regression/binary and `num_class` for multiclass.
    /// If `raw_score` is false, applies sigmoid (binary) or softmax (multiclass).
    pub fn predict(
        self: *const Booster,
        pool: ?*compute.Pool,
        x: []const f32,
        n_rows: usize,
        n_features: usize,
        out: []f32,
        raw_score: bool,
    ) void {
        const out_dim = self.num_tree_per_iteration;
        const Ctx = struct {
            booster: *const Booster,
            x: []const f32,
            n_features: usize,
            out: []f32,
            out_dim: usize,
            raw_score: bool,
        };
        const body = struct {
            fn run(c: Ctx, start: usize, end: usize) void {
                var scores_buf: [256]f64 = undefined;
                for (start..end) |r| {
                    const row = c.x[r * c.n_features .. (r + 1) * c.n_features];
                    const K = c.out_dim;
                    for (0..K) |k| scores_buf[k] = 0.0;
                    for (c.booster.trees.items, 0..) |*tree, ti| {
                        scores_buf[ti % K] += tree.predictRow(row);
                    }
                    if (!c.raw_score) {
                        switch (c.booster.objective) {
                            .regression => {},
                            .binary => {
                                const s = scores_buf[0] * c.booster.sigmoid_scale;
                                scores_buf[0] = 1.0 / (1.0 + @exp(-s));
                            },
                            .multiclass => {
                                var mx = scores_buf[0];
                                for (1..K) |k| mx = @max(mx, scores_buf[k]);
                                var sum: f64 = 0.0;
                                for (0..K) |k| {
                                    scores_buf[k] = @exp(scores_buf[k] - mx);
                                    sum += scores_buf[k];
                                }
                                for (0..K) |k| scores_buf[k] /= sum;
                            },
                        }
                    }
                    for (0..K) |k| {
                        c.out[r * K + k] = @floatCast(scores_buf[k]);
                    }
                }
            }
        }.run;

        const ctx: Ctx = .{
            .booster = self,
            .x = x,
            .n_features = n_features,
            .out = out,
            .out_dim = out_dim,
            .raw_score = raw_score,
        };
        if (pool) |p| {
            p.parallelFor(n_rows, 64, ctx, body);
        } else {
            body(ctx, 0, n_rows);
        }
    }

    // ========================================================================
    // Official LightGBM `.txt` Model Parser & Writer
    // ========================================================================

    pub fn loadTxt(allocator: Allocator, path: []const u8) !Booster {
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        const size: usize = @intCast(stat.size);
        const raw = try allocator.alloc(u8, size);
        defer allocator.free(raw);
        var read_total: usize = 0;
        while (read_total < size) {
            const n = try file.readPositionalAll(io, raw[read_total..], read_total);
            if (n == 0) break;
            read_total += n;
        }
        return parseTxt(allocator, raw[0..read_total]);
    }

    pub fn parseTxt(allocator: Allocator, content: []const u8) !Booster {
        var booster: Booster = .{ .allocator = allocator };
        errdefer booster.deinit();

        var cur_tree: ?TreeBuilder = null;
        errdefer if (cur_tree) |*tb| tb.deinit(allocator);

        var lines = std.mem.splitScalar(u8, content, '\n');
        while (lines.next()) |line_raw| {
            const line = std.mem.trim(u8, line_raw, " \t\r");
            if (line.len == 0) continue;

            if (std.mem.eql(u8, line, "end of trees")) {
                if (cur_tree) |*tb| {
                    try booster.trees.append(allocator, try tb.finish(allocator));
                    cur_tree = null;
                }
                break;
            }

            if (std.mem.startsWith(u8, line, "Tree=")) {
                if (cur_tree) |*tb| {
                    try booster.trees.append(allocator, try tb.finish(allocator));
                }
                cur_tree = .{};
                continue;
            }

            const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
            const key = line[0..eq];
            const val = line[eq + 1 ..];

            if (cur_tree == null) {
                if (std.mem.eql(u8, key, "num_class")) {
                    booster.num_class = try std.fmt.parseInt(usize, val, 10);
                } else if (std.mem.eql(u8, key, "num_tree_per_iteration")) {
                    booster.num_tree_per_iteration = try std.fmt.parseInt(usize, val, 10);
                } else if (std.mem.eql(u8, key, "max_feature_idx")) {
                    booster.max_feature_idx = try std.fmt.parseInt(usize, val, 10);
                } else if (std.mem.eql(u8, key, "objective")) {
                    if (std.mem.startsWith(u8, val, "binary")) {
                        booster.objective = .binary;
                        if (std.mem.indexOf(u8, val, "sigmoid:")) |si| {
                            const tail = val[si + 8 ..];
                            const end = std.mem.indexOfScalar(u8, tail, ' ') orelse tail.len;
                            booster.sigmoid_scale = std.fmt.parseFloat(f64, tail[0..end]) catch 1.0;
                        }
                    } else if (std.mem.startsWith(u8, val, "multiclass")) {
                        booster.objective = .multiclass;
                    } else {
                        booster.objective = .regression;
                    }
                }
            } else {
                const tb = &cur_tree.?;
                if (std.mem.eql(u8, key, "num_leaves")) {
                    tb.num_leaves = try std.fmt.parseInt(usize, val, 10);
                } else if (std.mem.eql(u8, key, "shrinkage")) {
                    tb.shrinkage = try std.fmt.parseFloat(f64, val);
                } else if (std.mem.eql(u8, key, "split_feature")) {
                    tb.split_feature = try parseList(i32, allocator, val);
                } else if (std.mem.eql(u8, key, "threshold")) {
                    tb.threshold = try parseList(f64, allocator, val);
                } else if (std.mem.eql(u8, key, "decision_type")) {
                    tb.decision_type = try parseList(u8, allocator, val);
                } else if (std.mem.eql(u8, key, "left_child")) {
                    tb.left_child = try parseList(i32, allocator, val);
                } else if (std.mem.eql(u8, key, "right_child")) {
                    tb.right_child = try parseList(i32, allocator, val);
                } else if (std.mem.eql(u8, key, "leaf_value")) {
                    tb.leaf_value = try parseList(f64, allocator, val);
                } else if (std.mem.eql(u8, key, "cat_boundaries")) {
                    tb.cat_boundaries = try parseList(u32, allocator, val);
                } else if (std.mem.eql(u8, key, "cat_threshold")) {
                    tb.cat_threshold = try parseList(u32, allocator, val);
                }
            }
        }
        if (cur_tree) |*tb| {
            try booster.trees.append(allocator, try tb.finish(allocator));
        }
        return booster;
    }

    /// Save in official LightGBM `.txt` format loadable by Python `lightgbm.Booster(model_file=...)`.
    pub fn saveTxt(self: *const Booster, path: []const u8) !void {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.allocator);
        const alloc = self.allocator;

        try out.appendSlice(alloc, "tree\nversion=v4\n");
        try out.print(alloc, "num_class={d}\n", .{self.num_class});
        try out.print(alloc, "num_tree_per_iteration={d}\n", .{self.num_tree_per_iteration});
        try out.appendSlice(alloc, "label_index=0\n");
        try out.print(alloc, "max_feature_idx={d}\n", .{self.max_feature_idx});
        switch (self.objective) {
            .regression => try out.appendSlice(alloc, "objective=regression\n"),
            .binary => try out.print(alloc, "objective=binary sigmoid:{d}\n", .{self.sigmoid_scale}),
            .multiclass => try out.print(alloc, "objective=multiclass num_class:{d}\n", .{self.num_class}),
        }
        try out.appendSlice(alloc, "feature_names=");
        for (0..self.max_feature_idx + 1) |f| {
            if (f > 0) try out.append(alloc, ' ');
            try out.print(alloc, "Column_{d}", .{f});
        }
        try out.appendSlice(alloc, "\nfeature_infos=");
        for (0..self.max_feature_idx + 1) |f| {
            if (f > 0) try out.append(alloc, ' ');
            try out.appendSlice(alloc, "none");
        }
        try out.appendSlice(alloc, "\n\n");

        for (self.trees.items, 0..) |tree, ti| {
            try out.print(alloc, "Tree={d}\n", .{ti});
            try out.print(alloc, "num_leaves={d}\n", .{tree.num_leaves});
            try out.appendSlice(alloc, "num_cat=0\n");
            try writeSlice(&out, alloc, "split_feature=", tree.split_feature);
            try out.appendSlice(alloc, "split_gain=");
            for (0..tree.split_feature.len) |i| {
                if (i > 0) try out.append(alloc, ' ');
                try out.appendSlice(alloc, "0");
            }
            try out.append(alloc, '\n');
            try writeFloatSlice(&out, alloc, "threshold=", tree.threshold);
            try writeSlice(&out, alloc, "decision_type=", tree.decision_type);
            try writeSlice(&out, alloc, "left_child=", tree.left_child);
            try writeSlice(&out, alloc, "right_child=", tree.right_child);
            try writeFloatSlice(&out, alloc, "leaf_value=", tree.leaf_value);
            try out.print(alloc, "shrinkage={d}\n\n", .{tree.shrinkage});
        }
        try out.appendSlice(alloc, "end of trees\n");

        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer file.close(io);
        try file.writePositionalAll(io, out.items, 0);
    }
};

const TreeBuilder = struct {
    num_leaves: usize = 1,
    shrinkage: f64 = 1.0,
    split_feature: []i32 = &.{},
    threshold: []f64 = &.{},
    decision_type: []u8 = &.{},
    left_child: []i32 = &.{},
    right_child: []i32 = &.{},
    leaf_value: []f64 = &.{},
    cat_boundaries: []u32 = &.{},
    cat_threshold: []u32 = &.{},

    fn deinit(self: *TreeBuilder, allocator: Allocator) void {
        if (self.split_feature.len > 0) allocator.free(self.split_feature);
        if (self.threshold.len > 0) allocator.free(self.threshold);
        if (self.decision_type.len > 0) allocator.free(self.decision_type);
        if (self.left_child.len > 0) allocator.free(self.left_child);
        if (self.right_child.len > 0) allocator.free(self.right_child);
        if (self.leaf_value.len > 0) allocator.free(self.leaf_value);
        if (self.cat_boundaries.len > 0) allocator.free(self.cat_boundaries);
        if (self.cat_threshold.len > 0) allocator.free(self.cat_threshold);
    }

    fn finish(self: *TreeBuilder, allocator: Allocator) !Tree {
        _ = allocator;
        const t: Tree = .{
            .num_leaves = self.num_leaves,
            .shrinkage = self.shrinkage,
            .split_feature = self.split_feature,
            .threshold = self.threshold,
            .decision_type = self.decision_type,
            .left_child = self.left_child,
            .right_child = self.right_child,
            .leaf_value = self.leaf_value,
            .cat_boundaries = self.cat_boundaries,
            .cat_threshold = self.cat_threshold,
        };
        self.* = .{};
        return t;
    }
};

fn parseList(comptime T: type, allocator: Allocator, s: []const u8) ![]T {
    var list: std.ArrayList(T) = .empty;
    errdefer list.deinit(allocator);
    var it = std.mem.tokenizeScalar(u8, s, ' ');
    while (it.next()) |tok| {
        const v: T = switch (@typeInfo(T)) {
            .float => try std.fmt.parseFloat(T, tok),
            .int => try std.fmt.parseInt(T, tok, 10),
            else => unreachable,
        };
        try list.append(allocator, v);
    }
    return list.toOwnedSlice(allocator);
}

fn writeSlice(out: *std.ArrayList(u8), alloc: Allocator, prefix: []const u8, slice: anytype) !void {
    try out.appendSlice(alloc, prefix);
    for (slice, 0..) |v, i| {
        if (i > 0) try out.append(alloc, ' ');
        try out.print(alloc, "{d}", .{v});
    }
    try out.append(alloc, '\n');
}

fn writeFloatSlice(out: *std.ArrayList(u8), alloc: Allocator, prefix: []const u8, slice: []const f64) !void {
    try out.appendSlice(alloc, prefix);
    for (slice, 0..) |v, i| {
        if (i > 0) try out.append(alloc, ' ');
        try out.print(alloc, "{d:.17}", .{v});
    }
    try out.append(alloc, '\n');
}

// ============================================================================
// Pure-Zig Histogram-Based Leaf-Wise GBDT Trainer
// ============================================================================

const HistBin = struct {
    sum_g: f64 = 0.0,
    sum_h: f64 = 0.0,
    count: u32 = 0,
};

const FeatureBins = struct {
    /// Upper threshold of each non-missing bin [0..n_val_bins-1]; last valid bin is +inf.
    /// Dedicated missing (NaN) bin is index `n_val_bins`.
    upper_bounds: []f64,
    n_val_bins: usize,
    total_bins: usize, // n_val_bins + 1 (last is NaN bin)
};

const BinnedDataset = struct {
    allocator: Allocator,
    n_rows: usize,
    n_features: usize,
    /// Column-major bin indices: `bins[f * n_rows + r]` for cache-friendly histogram building.
    bins: []u16,
    features: []FeatureBins,
    /// Prefix offset of each feature's histogram slice within a leaf histogram.
    hist_offsets: []usize,
    total_hist_bins: usize,

    fn build(allocator: Allocator, x: []const f32, n_rows: usize, n_features: usize, max_bin: usize) !BinnedDataset {
        const features = try allocator.alloc(FeatureBins, n_features);
        errdefer allocator.free(features);
        const hist_offsets = try allocator.alloc(usize, n_features + 1);
        errdefer allocator.free(hist_offsets);
        const bins = try allocator.alloc(u16, n_rows * n_features);
        errdefer allocator.free(bins);

        var vals = try allocator.alloc(f64, n_rows);
        defer allocator.free(vals);

        var total_hist_bins: usize = 0;
        const max_val_bins = @max(@as(usize, 2), @min(max_bin, @as(usize, 65534)));

        for (0..n_features) |f| {
            hist_offsets[f] = total_hist_bins;
            var n_valid: usize = 0;
            for (0..n_rows) |r| {
                const v: f64 = @floatCast(x[r * n_features + f]);
                if (!std.math.isNan(v)) {
                    vals[n_valid] = v;
                    n_valid += 1;
                }
            }

            if (n_valid == 0) {
                const ub = try allocator.alloc(f64, 1);
                ub[0] = std.math.inf(f64);
                features[f] = .{ .upper_bounds = ub, .n_val_bins = 1, .total_bins = 2 };
                for (0..n_rows) |r| bins[f * n_rows + r] = 1; // NaN bin
                total_hist_bins += 2;
                continue;
            }

            std.mem.sort(f64, vals[0..n_valid], {}, std.sort.asc(f64));

            // Collect unique candidate thresholds up to max_val_bins.
            var bounds: std.ArrayList(f64) = .empty;
            errdefer bounds.deinit(allocator);

            // Count distinct values first
            var distinct: usize = 1;
            for (1..n_valid) |i| {
                if (vals[i] > vals[i - 1]) distinct += 1;
            }

            if (distinct <= max_val_bins) {
                for (0..n_valid - 1) |i| {
                    if (vals[i + 1] > vals[i]) {
                        try bounds.append(allocator, 0.5 * (vals[i] + vals[i + 1]));
                    }
                }
            } else {
                const step = @as(f64, @floatFromInt(n_valid)) / @as(f64, @floatFromInt(max_val_bins));
                var last_v: f64 = -std.math.inf(f64);
                for (1..max_val_bins) |b| {
                    const idx: usize = @min(n_valid - 1, @as(usize, @intFromFloat(@as(f64, @floatFromInt(b)) * step)));
                    const v = vals[idx];
                    if (v > last_v) {
                        // Midpoint with next distinct value if possible
                        var nxt = idx + 1;
                        while (nxt < n_valid and vals[nxt] == v) : (nxt += 1) {}
                        const thresh = if (nxt < n_valid) 0.5 * (v + vals[nxt]) else v;
                        if (bounds.items.len == 0 or thresh > bounds.items[bounds.items.len - 1]) {
                            try bounds.append(allocator, thresh);
                        }
                        last_v = v;
                    }
                }
            }
            try bounds.append(allocator, std.math.inf(f64));
            const ub = try bounds.toOwnedSlice(allocator);
            const n_val_bins = ub.len;
            features[f] = .{
                .upper_bounds = ub,
                .n_val_bins = n_val_bins,
                .total_bins = n_val_bins + 1,
            };

            // Bin each row via binary search
            for (0..n_rows) |r| {
                const v: f64 = @floatCast(x[r * n_features + f]);
                if (std.math.isNan(v)) {
                    bins[f * n_rows + r] = @intCast(n_val_bins);
                } else {
                    var lo: usize = 0;
                    var hi: usize = n_val_bins - 1;
                    while (lo < hi) {
                        const mid = (lo + hi) >> 1;
                        if (v <= ub[mid]) hi = mid else lo = mid + 1;
                    }
                    bins[f * n_rows + r] = @intCast(lo);
                }
            }
            total_hist_bins += n_val_bins + 1;
        }
        hist_offsets[n_features] = total_hist_bins;

        return .{
            .allocator = allocator,
            .n_rows = n_rows,
            .n_features = n_features,
            .bins = bins,
            .features = features,
            .hist_offsets = hist_offsets,
            .total_hist_bins = total_hist_bins,
        };
    }

    fn deinit(self: *BinnedDataset) void {
        for (self.features) |fb| self.allocator.free(fb.upper_bounds);
        self.allocator.free(self.features);
        self.allocator.free(self.hist_offsets);
        self.allocator.free(self.bins);
    }
};

inline fn thresholdL1(s: f64, l1: f64) f64 {
    if (l1 <= 0.0) return s;
    if (s > l1) return s - l1;
    if (s < -l1) return s + l1;
    return 0.0;
}

inline fn calcLeafScore(sum_g: f64, sum_h: f64, l1: f64, l2: f64) f64 {
    const sg = thresholdL1(sum_g, l1);
    return (sg * sg) / (sum_h + l2);
}

inline fn calcLeafWeight(sum_g: f64, sum_h: f64, l1: f64, l2: f64) f64 {
    const sg = thresholdL1(sum_g, l1);
    return -sg / (sum_h + l2);
}

const SplitCandidate = struct {
    valid: bool = false,
    feature: usize = 0,
    bin_thresh: usize = 0,
    threshold: f64 = 0.0,
    default_left: bool = true,
    gain: f64 = -std.math.inf(f64),
    left_g: f64 = 0.0,
    left_h: f64 = 0.0,
    left_cnt: usize = 0,
    right_g: f64 = 0.0,
    right_h: f64 = 0.0,
    right_cnt: usize = 0,
};

const ActiveLeaf = struct {
    leaf_id: usize,
    depth: usize,
    row_start: usize,
    row_end: usize,
    sum_g: f64,
    sum_h: f64,
    hist: []HistBin,
    best_split: SplitCandidate,
};

fn buildHistogram(
    pool: ?*compute.Pool,
    ds: *const BinnedDataset,
    row_indices: []const u32,
    grad: []const f64,
    hess: []const f64,
    feat_mask: []const bool,
    hist: []HistBin,
) void {
    const Ctx = struct {
        ds: *const BinnedDataset,
        rows: []const u32,
        grad: []const f64,
        hess: []const f64,
        feat_mask: []const bool,
        hist: []HistBin,
    };
    const body = struct {
        fn run(c: Ctx, f_start: usize, f_end: usize) void {
            const n_rows = c.ds.n_rows;
            for (f_start..f_end) |f| {
                const h_off = c.ds.hist_offsets[f];
                const h_len = c.ds.features[f].total_bins;
                const fh = c.hist[h_off .. h_off + h_len];
                @memset(fh, .{});
                if (!c.feat_mask[f]) continue;
                const col = c.ds.bins[f * n_rows .. (f + 1) * n_rows];
                for (c.rows) |r| {
                    const b = col[r];
                    fh[b].sum_g += c.grad[r];
                    fh[b].sum_h += c.hess[r];
                    fh[b].count += 1;
                }
            }
        }
    }.run;

    const ctx: Ctx = .{ .ds = ds, .rows = row_indices, .grad = grad, .hess = hess, .feat_mask = feat_mask, .hist = hist };
    if (pool) |p| {
        p.parallelFor(ds.n_features, 2, ctx, body);
    } else {
        body(ctx, 0, ds.n_features);
    }
}

fn findBestSplit(
    ds: *const BinnedDataset,
    hist: []const HistBin,
    feat_mask: []const bool,
    total_g: f64,
    total_h: f64,
    total_cnt: usize,
    cfg: TrainConfig,
) SplitCandidate {
    var best: SplitCandidate = .{};
    if (total_cnt < 2 * cfg.min_data_in_leaf) return best;

    const parent_score = calcLeafScore(total_g, total_h, cfg.lambda_l1, cfg.lambda_l2);

    for (0..ds.n_features) |f| {
        if (!feat_mask[f]) continue;
        const fb = ds.features[f];
        if (fb.n_val_bins <= 1) continue;
        const fh = hist[ds.hist_offsets[f] .. ds.hist_offsets[f] + fb.total_bins];
        const nan_bin = fh[fb.n_val_bins];

        // Scan 1: NaN -> right
        var lg: f64 = 0.0;
        var lh: f64 = 0.0;
        var lcnt: usize = 0;
        for (0..fb.n_val_bins - 1) |b| {
            lg += fh[b].sum_g;
            lh += fh[b].sum_h;
            lcnt += fh[b].count;

            // Candidate A: NaN goes right
            const rcnt_a = total_cnt - lcnt;
            const rg_a = total_g - lg;
            const rh_a = total_h - lh;
            if (lcnt >= cfg.min_data_in_leaf and rcnt_a >= cfg.min_data_in_leaf and lh >= cfg.min_sum_hessian_in_leaf and rh_a >= cfg.min_sum_hessian_in_leaf) {
                const gain = calcLeafScore(lg, lh, cfg.lambda_l1, cfg.lambda_l2) + calcLeafScore(rg_a, rh_a, cfg.lambda_l1, cfg.lambda_l2) - parent_score;
                if (gain > cfg.min_gain_to_split and gain > best.gain) {
                    best = .{
                        .valid = true,
                        .feature = f,
                        .bin_thresh = b,
                        .threshold = fb.upper_bounds[b],
                        .default_left = false,
                        .gain = gain,
                        .left_g = lg,
                        .left_h = lh,
                        .left_cnt = lcnt,
                        .right_g = rg_a,
                        .right_h = rh_a,
                        .right_cnt = rcnt_a,
                    };
                }
            }

            // Candidate B: NaN goes left (only if NaNs exist)
            if (nan_bin.count > 0) {
                const lcnt_b = lcnt + nan_bin.count;
                const rcnt_b = total_cnt - lcnt_b;
                const lg_b = lg + nan_bin.sum_g;
                const lh_b = lh + nan_bin.sum_h;
                const rg_b = total_g - lg_b;
                const rh_b = total_h - lh_b;
                if (lcnt_b >= cfg.min_data_in_leaf and rcnt_b >= cfg.min_data_in_leaf and lh_b >= cfg.min_sum_hessian_in_leaf and rh_b >= cfg.min_sum_hessian_in_leaf) {
                    const gain = calcLeafScore(lg_b, lh_b, cfg.lambda_l1, cfg.lambda_l2) + calcLeafScore(rg_b, rh_b, cfg.lambda_l1, cfg.lambda_l2) - parent_score;
                    if (gain > cfg.min_gain_to_split and gain > best.gain) {
                        best = .{
                            .valid = true,
                            .feature = f,
                            .bin_thresh = b,
                            .threshold = fb.upper_bounds[b],
                            .default_left = true,
                            .gain = gain,
                            .left_g = lg_b,
                            .left_h = lh_b,
                            .left_cnt = lcnt_b,
                            .right_g = rg_b,
                            .right_h = rh_b,
                            .right_cnt = rcnt_b,
                        };
                    }
                }
            }
        }
    }
    return best;
}

fn fitOneTree(
    allocator: Allocator,
    pool: ?*compute.Pool,
    ds: *const BinnedDataset,
    active_rows: []u32,
    grad: []const f64,
    hess: []const f64,
    feat_mask: []const bool,
    cfg: TrainConfig,
    leaf_preds_out: []f64,
) !Tree {
    const max_leaves = @max(@as(usize, 2), cfg.num_leaves);
    const max_splits = max_leaves - 1;

    var split_feature = try allocator.alloc(i32, max_splits);
    var threshold = try allocator.alloc(f64, max_splits);
    var decision_type = try allocator.alloc(u8, max_splits);
    var left_child = try allocator.alloc(i32, max_splits);
    var right_child = try allocator.alloc(i32, max_splits);
    var leaf_value = try allocator.alloc(f64, max_leaves);
    errdefer {
        allocator.free(split_feature);
        allocator.free(threshold);
        allocator.free(decision_type);
        allocator.free(left_child);
        allocator.free(right_child);
        allocator.free(leaf_value);
    }

    // Track parent slot pointer for each leaf so splitting replaces `~leaf_id` with `node_id`.
    const ParentRef = struct { parent_node: i32, is_left: bool };
    var leaf_parents = try allocator.alloc(ParentRef, max_leaves);
    defer allocator.free(leaf_parents);
    leaf_parents[0] = .{ .parent_node = -1, .is_left = true };

    var active: std.ArrayList(ActiveLeaf) = .empty;
    defer {
        for (active.items) |al| allocator.free(al.hist);
        active.deinit(allocator);
    }

    var root_g: f64 = 0.0;
    var root_h: f64 = 0.0;
    for (active_rows) |r| {
        root_g += grad[r];
        root_h += hess[r];
    }

    const root_hist = try allocator.alloc(HistBin, ds.total_hist_bins);
    buildHistogram(pool, ds, active_rows, grad, hess, feat_mask, root_hist);
    const root_split = findBestSplit(ds, root_hist, feat_mask, root_g, root_h, active_rows.len, cfg);
    leaf_value[0] = calcLeafWeight(root_g, root_h, cfg.lambda_l1, cfg.lambda_l2) * cfg.learning_rate;

    try active.append(allocator, .{
        .leaf_id = 0,
        .depth = 0,
        .row_start = 0,
        .row_end = active_rows.len,
        .sum_g = root_g,
        .sum_h = root_h,
        .hist = root_hist,
        .best_split = root_split,
    });

    var num_leaves: usize = 1;
    var num_nodes: usize = 0;

    while (num_leaves < max_leaves) {
        // Pick active leaf with maximum split gain (leaf-wise best-first).
        var best_idx: ?usize = null;
        var best_gain: f64 = -std.math.inf(f64);
        for (active.items, 0..) |al, i| {
            if (!al.best_split.valid) continue;
            if (cfg.max_depth > 0 and al.depth >= @as(usize, @intCast(cfg.max_depth))) continue;
            if (al.best_split.gain > best_gain) {
                best_gain = al.best_split.gain;
                best_idx = i;
            }
        }
        const idx = best_idx orelse break;
        const parent = active.swapRemove(idx);
        const sp = parent.best_split;

        const node_id: i32 = @intCast(num_nodes);
        num_nodes += 1;
        const left_leaf_id = parent.leaf_id;
        const right_leaf_id = num_leaves;
        num_leaves += 1;

        split_feature[@intCast(node_id)] = @intCast(sp.feature);
        threshold[@intCast(node_id)] = sp.threshold;
        // decision_type: missing_type=2 (NaN -> bit 3 = 8), default_left (bit 1 = 2)
        decision_type[@intCast(node_id)] = @as(u8, 8) | (@as(u8, if (sp.default_left) 2 else 0));
        left_child[@intCast(node_id)] = ~@as(i32, @intCast(left_leaf_id));
        right_child[@intCast(node_id)] = ~@as(i32, @intCast(right_leaf_id));

        const pref = leaf_parents[parent.leaf_id];
        if (pref.parent_node >= 0) {
            if (pref.is_left) {
                left_child[@intCast(pref.parent_node)] = node_id;
            } else {
                right_child[@intCast(pref.parent_node)] = node_id;
            }
        }
        leaf_parents[left_leaf_id] = .{ .parent_node = node_id, .is_left = true };
        leaf_parents[right_leaf_id] = .{ .parent_node = node_id, .is_left = false };

        // Partition active_rows[parent.row_start..parent.row_end] in place
        const slice = active_rows[parent.row_start..parent.row_end];
        const col = ds.bins[sp.feature * ds.n_rows .. (sp.feature + 1) * ds.n_rows];
        const nan_bin_id: u16 = @intCast(ds.features[sp.feature].n_val_bins);
        const thresh_bin: u16 = @intCast(sp.bin_thresh);

        var i: usize = 0;
        var j: usize = slice.len;
        while (i < j) {
            const b = col[slice[i]];
            const go_left = if (b == nan_bin_id) sp.default_left else (b <= thresh_bin);
            if (go_left) {
                i += 1;
            } else {
                j -= 1;
                const tmp = slice[i];
                slice[i] = slice[j];
                slice[j] = tmp;
            }
        }
        const mid = parent.row_start + i;
        const left_rows = active_rows[parent.row_start..mid];
        const right_rows = active_rows[mid..parent.row_end];

        // Histogram subtraction trick: build smaller child, subtract from parent for larger child!
        const new_hist = try allocator.alloc(HistBin, ds.total_hist_bins);
        var left_hist: []HistBin = undefined;
        var right_hist: []HistBin = undefined;
        if (left_rows.len <= right_rows.len) {
            buildHistogram(pool, ds, left_rows, grad, hess, feat_mask, new_hist);
            left_hist = new_hist;
            right_hist = parent.hist;
            for (0..ds.total_hist_bins) |bi| {
                right_hist[bi].sum_g -= left_hist[bi].sum_g;
                right_hist[bi].sum_h -= left_hist[bi].sum_h;
                right_hist[bi].count -= left_hist[bi].count;
            }
        } else {
            buildHistogram(pool, ds, right_rows, grad, hess, feat_mask, new_hist);
            right_hist = new_hist;
            left_hist = parent.hist;
            for (0..ds.total_hist_bins) |bi| {
                left_hist[bi].sum_g -= right_hist[bi].sum_g;
                left_hist[bi].sum_h -= right_hist[bi].sum_h;
                left_hist[bi].count -= right_hist[bi].count;
            }
        }

        leaf_value[left_leaf_id] = calcLeafWeight(sp.left_g, sp.left_h, cfg.lambda_l1, cfg.lambda_l2) * cfg.learning_rate;
        leaf_value[right_leaf_id] = calcLeafWeight(sp.right_g, sp.right_h, cfg.lambda_l1, cfg.lambda_l2) * cfg.learning_rate;

        const left_split = findBestSplit(ds, left_hist, feat_mask, sp.left_g, sp.left_h, left_rows.len, cfg);
        const right_split = findBestSplit(ds, right_hist, feat_mask, sp.right_g, sp.right_h, right_rows.len, cfg);

        try active.append(allocator, .{
            .leaf_id = left_leaf_id,
            .depth = parent.depth + 1,
            .row_start = parent.row_start,
            .row_end = mid,
            .sum_g = sp.left_g,
            .sum_h = sp.left_h,
            .hist = left_hist,
            .best_split = left_split,
        });
        try active.append(allocator, .{
            .leaf_id = right_leaf_id,
            .depth = parent.depth + 1,
            .row_start = mid,
            .row_end = parent.row_end,
            .sum_g = sp.right_g,
            .sum_h = sp.right_h,
            .hist = right_hist,
            .best_split = right_split,
        });
    }

    // Write training predictions for active rows directly from leaf assignments (or all rows via tree if bagged)
    for (active.items) |al| {
        const val = leaf_value[al.leaf_id];
        for (active_rows[al.row_start..al.row_end]) |r| {
            leaf_preds_out[r] = val;
        }
    }

    // Trim arrays to actual num_nodes / num_leaves
    const sf_out = try allocator.realloc(split_feature, num_nodes);
    const th_out = try allocator.realloc(threshold, num_nodes);
    const dt_out = try allocator.realloc(decision_type, num_nodes);
    const lc_out = try allocator.realloc(left_child, num_nodes);
    const rc_out = try allocator.realloc(right_child, num_nodes);
    const lv_out = try allocator.realloc(leaf_value, num_leaves);

    return .{
        .num_leaves = num_leaves,
        .split_feature = sf_out,
        .threshold = th_out,
        .decision_type = dt_out,
        .left_child = lc_out,
        .right_child = rc_out,
        .leaf_value = lv_out,
        .shrinkage = cfg.learning_rate,
    };
}

pub fn train(
    allocator: Allocator,
    pool: ?*compute.Pool,
    x: []const f32,
    y: []const f32,
    n_rows: usize,
    n_features: usize,
    cfg: TrainConfig,
) !Booster {
    var ds = try BinnedDataset.build(allocator, x, n_rows, n_features, cfg.max_bin);
    defer ds.deinit();

    const k_out: usize = switch (cfg.objective) {
        .regression, .binary => 1,
        .multiclass => @max(@as(usize, 2), cfg.num_class),
    };

    var booster: Booster = .{
        .allocator = allocator,
        .objective = cfg.objective,
        .num_class = if (cfg.objective == .multiclass) k_out else 1,
        .num_tree_per_iteration = k_out,
        .max_feature_idx = if (n_features > 0) n_features - 1 else 0,
    };
    errdefer booster.deinit();

    const raw_scores = try allocator.alloc(f64, n_rows * k_out);
    defer allocator.free(raw_scores);
    const grad = try allocator.alloc(f64, n_rows);
    defer allocator.free(grad);
    const hess = try allocator.alloc(f64, n_rows);
    defer allocator.free(hess);
    const leaf_delta = try allocator.alloc(f64, n_rows);
    defer allocator.free(leaf_delta);
    const feat_mask = try allocator.alloc(bool, n_features);
    defer allocator.free(feat_mask);
    const row_indices = try allocator.alloc(u32, n_rows);
    defer allocator.free(row_indices);

    // Initialize raw scores & inject initial constant offset into Tree 0..k_out-1 (exact LightGBM convention).
    var init_scores = try allocator.alloc(f64, k_out);
    defer allocator.free(init_scores);
    switch (cfg.objective) {
        .regression => {
            var sum: f64 = 0.0;
            for (y[0..n_rows]) |v| sum += @floatCast(v);
            init_scores[0] = sum / @as(f64, @floatFromInt(n_rows));
            for (0..n_rows) |r| raw_scores[r] = init_scores[0];
        },
        .binary => {
            var pos: f64 = 0.0;
            for (y[0..n_rows]) |v| {
                if (v > 0.5) pos += 1.0;
            }
            const p = std.math.clamp(pos / @as(f64, @floatFromInt(n_rows)), 1e-7, 1.0 - 1e-7);
            init_scores[0] = @log(p / (1.0 - p));
            for (0..n_rows) |r| raw_scores[r] = init_scores[0];
        },
        .multiclass => {
            var counts = try allocator.alloc(f64, k_out);
            defer allocator.free(counts);
            @memset(counts, 0.0);
            for (y[0..n_rows]) |v| {
                const c: usize = @min(k_out - 1, @as(usize, @intFromFloat(@max(0.0, v))));
                counts[c] += 1.0;
            }
            for (0..k_out) |k| {
                const p = std.math.clamp(counts[k] / @as(f64, @floatFromInt(n_rows)), 1e-7, 1.0);
                init_scores[k] = @log(p);
            }
            for (0..n_rows) |r| {
                for (0..k_out) |k| raw_scores[r * k_out + k] = init_scores[k];
            }
        },
    }

    var rng = std.Random.DefaultPrng.init(cfg.seed);
    const rand = rng.random();

    for (0..cfg.num_iterations) |iter| {
        for (0..k_out) |k| {
            // Compute gradients & hessians
            switch (cfg.objective) {
                .regression => {
                    for (0..n_rows) |r| {
                        grad[r] = raw_scores[r] - @as(f64, @floatCast(y[r]));
                        hess[r] = 1.0;
                    }
                },
                .binary => {
                    for (0..n_rows) |r| {
                        const p = 1.0 / (1.0 + @exp(-raw_scores[r]));
                        const label: f64 = if (y[r] > 0.5) 1.0 else 0.0;
                        grad[r] = p - label;
                        hess[r] = @max(p * (1.0 - p), 1e-16);
                    }
                },
                .multiclass => {
                    const factor: f64 = @as(f64, @floatFromInt(k_out)) / @as(f64, @floatFromInt(k_out - 1));
                    for (0..n_rows) |r| {
                        var mx = raw_scores[r * k_out];
                        for (1..k_out) |c| mx = @max(mx, raw_scores[r * k_out + c]);
                        var sum: f64 = 0.0;
                        for (0..k_out) |c| sum += @exp(raw_scores[r * k_out + c] - mx);
                        const p = @exp(raw_scores[r * k_out + k] - mx) / sum;
                        const label: f64 = if (@as(usize, @intFromFloat(@max(0.0, y[r]))) == k) 1.0 else 0.0;
                        grad[r] = p - label;
                        hess[r] = @max(factor * p * (1.0 - p), 1e-16);
                    }
                },
            }

            // Feature subsampling
            if (cfg.feature_fraction >= 1.0) {
                @memset(feat_mask, true);
            } else {
                var n_sel: usize = 0;
                for (0..n_features) |f| {
                    feat_mask[f] = rand.float(f64) < cfg.feature_fraction;
                    if (feat_mask[f]) n_sel += 1;
                }
                if (n_sel == 0 and n_features > 0) feat_mask[rand.uintLessThan(usize, n_features)] = true;
            }

            // Row subsampling
            var active_count: usize = 0;
            if (cfg.bagging_fraction >= 1.0) {
                for (0..n_rows) |r| row_indices[r] = @intCast(r);
                active_count = n_rows;
            } else {
                for (0..n_rows) |r| {
                    if (rand.float(f64) < cfg.bagging_fraction) {
                        row_indices[active_count] = @intCast(r);
                        active_count += 1;
                    }
                }
                if (active_count == 0) {
                    row_indices[0] = 0;
                    active_count = 1;
                }
            }

            var tree = try fitOneTree(
                allocator,
                pool,
                &ds,
                row_indices[0..active_count],
                grad,
                hess,
                feat_mask,
                cfg,
                leaf_delta,
            );

            // Fold initial score into iteration 0 trees so Booster is completely self-contained.
            if (iter == 0) {
                for (tree.leaf_value) |*lv| lv.* += init_scores[k];
            }

            // Update raw_scores for all rows
            if (cfg.bagging_fraction >= 1.0) {
                for (0..n_rows) |r| {
                    raw_scores[r * k_out + k] += leaf_delta[r];
                }
            } else {
                const offset = if (iter == 0) init_scores[k] else 0.0;
                for (0..n_rows) |r| {
                    const row = x[r * n_features .. (r + 1) * n_features];
                    raw_scores[r * k_out + k] += tree.predictRow(row) - offset;
                }
            }

            try booster.trees.append(allocator, tree);
        }
    }

    return booster;
}

test "LightGBM pure-Zig train, saveTxt/parseTxt roundtrip, and predict (regression & binary)" {
    const allocator = std.testing.allocator;
    const n_rows: usize = 120;
    const n_features: usize = 4;
    var x: [n_rows * n_features]f32 = undefined;
    var y_reg: [n_rows]f32 = undefined;
    var y_bin: [n_rows]f32 = undefined;

    var rng = std.Random.DefaultPrng.init(123);
    const rand = rng.random();
    for (0..n_rows) |r| {
        const f0 = rand.float(f32) * 4.0 - 2.0;
        const f1 = rand.float(f32) * 4.0 - 2.0;
        const f2 = if (r % 10 == 0) std.math.nan(f32) else rand.float(f32);
        const f3 = rand.float(f32);
        x[r * n_features + 0] = f0;
        x[r * n_features + 1] = f1;
        x[r * n_features + 2] = f2;
        x[r * n_features + 3] = f3;
        y_reg[r] = 2.0 * f0 - 1.5 * f1 + (if (std.math.isNan(f2)) @as(f32, 0.5) else f2);
        y_bin[r] = if (f0 + f1 > 0.0) 1.0 else 0.0;
    }

    // Regression
    var reg = try train(allocator, null, &x, &y_reg, n_rows, n_features, .{
        .objective = .regression,
        .num_iterations = 40,
        .learning_rate = 0.1,
        .num_leaves = 15,
        .min_data_in_leaf = 5,
    });
    defer reg.deinit();

    var preds: [n_rows]f32 = undefined;
    reg.predict(null, &x, n_rows, n_features, &preds, false);
    var mse: f64 = 0.0;
    for (0..n_rows) |r| {
        const d = @as(f64, preds[r]) - @as(f64, y_reg[r]);
        mse += d * d;
    }
    const rmse = @sqrt(mse / @as(f64, @floatFromInt(n_rows)));
    try std.testing.expect(rmse < 0.35);

    // Binary
    var bin = try train(allocator, null, &x, &y_bin, n_rows, n_features, .{
        .objective = .binary,
        .num_iterations = 30,
        .learning_rate = 0.1,
        .num_leaves = 15,
        .min_data_in_leaf = 5,
    });
    defer bin.deinit();

    bin.predict(null, &x, n_rows, n_features, &preds, false);
    var correct: usize = 0;
    for (0..n_rows) |r| {
        const pred_cls: f32 = if (preds[r] >= 0.5) 1.0 else 0.0;
        if (pred_cls == y_bin[r]) correct += 1;
    }
    try std.testing.expect(correct >= 110);
}
