//! Classification & regression metrics plus deterministic K-Fold / StratifiedKFold / train-test splits.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub fn accuracy(y_true: []const f32, y_pred: []const f32) f64 {
    if (y_true.len == 0) return 0.0;
    var ok: usize = 0;
    for (y_true, y_pred) |t, p| {
        if (@round(t) == @round(p)) ok += 1;
    }
    return @as(f64, @floatFromInt(ok)) / @as(f64, @floatFromInt(y_true.len));
}

pub fn f1Score(y_true: []const f32, y_pred: []const f32, n_classes: usize) f64 {
    if (y_true.len == 0) return 0.0;
    if (n_classes <= 2) {
        var tp: f64 = 0;
        var fp: f64 = 0;
        var fn_: f64 = 0;
        for (y_true, y_pred) |t, p| {
            const ti = @round(t) >= 0.5;
            const pi = @round(p) >= 0.5;
            if (ti and pi) tp += 1 else if (!ti and pi) fp += 1 else if (ti and !pi) fn_ += 1;
        }
        const denom = 2.0 * tp + fp + fn_;
        return if (denom > 0.0) (2.0 * tp) / denom else 0.0;
    }
    var sum_f1: f64 = 0.0;
    var valid: usize = 0;
    for (0..n_classes) |c| {
        const cf: f32 = @floatFromInt(c);
        var tp: f64 = 0;
        var fp: f64 = 0;
        var fn_: f64 = 0;
        var present = false;
        for (y_true, y_pred) |t, p| {
            const ti = @round(t) == cf;
            const pi = @round(p) == cf;
            if (ti) present = true;
            if (ti and pi) tp += 1 else if (!ti and pi) fp += 1 else if (ti and !pi) fn_ += 1;
        }
        if (present or (fp > 0)) {
            const denom = 2.0 * tp + fp + fn_;
            sum_f1 += if (denom > 0.0) (2.0 * tp) / denom else 0.0;
            valid += 1;
        }
    }
    return if (valid > 0) sum_f1 / @as(f64, @floatFromInt(valid)) else 0.0;
}

pub fn logLoss(y_true: []const f32, probs: []const f32, n_classes: usize) f64 {
    if (y_true.len == 0 or n_classes == 0) return 0.0;
    const eps: f64 = 1e-15;
    var sum: f64 = 0.0;
    if (n_classes == 2 and probs.len == y_true.len) {
        for (y_true, probs) |t, raw_p1| {
            const p1 = std.math.clamp(@as(f64, @floatCast(raw_p1)), eps, 1.0 - eps);
            const p = if (@round(t) >= 0.5) p1 else 1.0 - p1;
            sum -= @log(p);
        }
        return sum / @as(f64, @floatFromInt(y_true.len));
    }
    for (y_true, 0..) |t, i| {
        const cls: usize = @min(n_classes - 1, @as(usize, @intFromFloat(@max(0.0, @round(t)))));
        var row_sum: f64 = 0.0;
        for (0..n_classes) |c| row_sum += @max(0.0, @as(f64, @floatCast(probs[i * n_classes + c])));
        const raw_p: f64 = if (row_sum > 0.0) @as(f64, @floatCast(probs[i * n_classes + cls])) / row_sum else 1.0 / @as(f64, @floatFromInt(n_classes));
        const p = std.math.clamp(raw_p, eps, 1.0 - eps);
        sum -= @log(p);
    }
    return sum / @as(f64, @floatFromInt(y_true.len));
}

/// Exact binary ROC-AUC via Mann-Whitney U / tie-averaged ranks in f64.
pub fn rocAuc(allocator: Allocator, y_true: []const f32, scores: []const f32) !f64 {
    const n = y_true.len;
    if (n == 0) return 0.5;
    var n_pos: usize = 0;
    var n_neg: usize = 0;
    for (y_true) |t| {
        if (@round(t) >= 0.5) n_pos += 1 else n_neg += 1;
    }
    if (n_pos == 0 or n_neg == 0) return 0.5;

    const order = try allocator.alloc(usize, n);
    defer allocator.free(order);
    for (0..n) |i| order[i] = i;
    std.mem.sort(usize, order, scores, struct {
        fn lt(s: []const f32, a: usize, b: usize) bool {
            if (s[a] != s[b]) return s[a] < s[b];
            return a < b;
        }
    }.lt);

    var rank_sum_pos: f64 = 0.0;
    var i: usize = 0;
    while (i < n) {
        var j = i + 1;
        while (j < n and scores[order[j]] == scores[order[i]]) : (j += 1) {}
        const avg_rank: f64 = (@as(f64, @floatFromInt(i + 1)) + @as(f64, @floatFromInt(j))) * 0.5;
        for (i..j) |k| {
            if (@round(y_true[order[k]]) >= 0.5) rank_sum_pos += avg_rank;
        }
        i = j;
    }
    const np_f: f64 = @floatFromInt(n_pos);
    const nn_f: f64 = @floatFromInt(n_neg);
    return (rank_sum_pos - np_f * (np_f + 1.0) * 0.5) / (np_f * nn_f);
}

/// Exact binary Average Precision (PR-AUC) matching `sklearn.metrics.average_precision_score`.
pub fn prAuc(allocator: Allocator, y_true: []const f32, scores: []const f32) !f64 {
    const n = y_true.len;
    if (n == 0) return 0.0;
    var n_pos: f64 = 0.0;
    for (y_true) |t| {
        if (@round(t) >= 0.5) n_pos += 1.0;
    }
    if (n_pos == 0.0) return 0.0;

    const order = try allocator.alloc(usize, n);
    defer allocator.free(order);
    for (0..n) |i| order[i] = i;
    std.mem.sort(usize, order, scores, struct {
        fn lt(s: []const f32, a: usize, b: usize) bool {
            if (s[a] != s[b]) return s[a] > s[b];
            return a < b;
        }
    }.lt);

    var tp: f64 = 0.0;
    var prev_recall: f64 = 0.0;
    var ap: f64 = 0.0;
    var i: usize = 0;
    while (i < n) {
        var j = i + 1;
        while (j < n and scores[order[j]] == scores[order[i]]) : (j += 1) {}
        for (i..j) |k| {
            if (@round(y_true[order[k]]) >= 0.5) tp += 1.0;
        }
        const precision = tp / @as(f64, @floatFromInt(j));
        const recall = tp / n_pos;
        ap += (recall - prev_recall) * precision;
        prev_recall = recall;
        i = j;
    }
    return ap;
}

pub fn mse(y_true: []const f32, y_pred: []const f32) f64 {
    if (y_true.len == 0) return 0.0;
    var s: f64 = 0.0;
    for (y_true, y_pred) |t, p| {
        const d = @as(f64, @floatCast(t)) - @as(f64, @floatCast(p));
        s += d * d;
    }
    return s / @as(f64, @floatFromInt(y_true.len));
}

pub fn rmse(y_true: []const f32, y_pred: []const f32) f64 {
    return @sqrt(mse(y_true, y_pred));
}

pub fn mae(y_true: []const f32, y_pred: []const f32) f64 {
    if (y_true.len == 0) return 0.0;
    var s: f64 = 0.0;
    for (y_true, y_pred) |t, p| {
        s += @abs(@as(f64, @floatCast(t)) - @as(f64, @floatCast(p)));
    }
    return s / @as(f64, @floatFromInt(y_true.len));
}

pub fn r2Score(y_true: []const f32, y_pred: []const f32) f64 {
    if (y_true.len == 0) return 0.0;
    var sum_y: f64 = 0.0;
    for (y_true) |t| sum_y += @floatCast(t);
    const mean_y = sum_y / @as(f64, @floatFromInt(y_true.len));
    var ss_res: f64 = 0.0;
    var ss_tot: f64 = 0.0;
    for (y_true, y_pred) |t, p| {
        const tf: f64 = @floatCast(t);
        const pf: f64 = @floatCast(p);
        const d = tf - pf;
        const dt = tf - mean_y;
        ss_res += d * d;
        ss_tot += dt * dt;
    }
    if (ss_tot == 0.0) return if (ss_res == 0.0) 1.0 else 0.0;
    return 1.0 - ss_res / ss_tot;
}

pub const Split = struct {
    train_idx: []usize,
    val_idx: []usize,

    pub fn deinit(self: Split, allocator: Allocator) void {
        allocator.free(self.train_idx);
        allocator.free(self.val_idx);
    }
};

pub fn freeSplits(allocator: Allocator, splits: []Split) void {
    for (splits) |s| s.deinit(allocator);
    allocator.free(splits);
}

pub fn trainTestSplit(allocator: Allocator, n_rows: usize, test_frac: f64, seed: u64) !Split {
    const idx = try allocator.alloc(usize, n_rows);
    defer allocator.free(idx);
    for (0..n_rows) |i| idx[i] = i;
    var rng = std.Random.DefaultPrng.init(seed);
    rng.random().shuffle(usize, idx);
    const n_val = @max(@as(usize, 1), @min(n_rows - 1, @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(n_rows)) * test_frac)))));
    const n_tr = n_rows - n_val;
    const tr = try allocator.dupe(usize, idx[0..n_tr]);
    errdefer allocator.free(tr);
    const va = try allocator.dupe(usize, idx[n_tr..]);
    return .{ .train_idx = tr, .val_idx = va };
}

pub fn kFold(allocator: Allocator, n_rows: usize, k: usize, seed: u64) ![]Split {
    const kf = @max(@as(usize, 2), @min(k, n_rows));
    const idx = try allocator.alloc(usize, n_rows);
    defer allocator.free(idx);
    for (0..n_rows) |i| idx[i] = i;
    var rng = std.Random.DefaultPrng.init(seed);
    rng.random().shuffle(usize, idx);

    const splits = try allocator.alloc(Split, kf);
    var built: usize = 0;
    errdefer {
        for (splits[0..built]) |s| s.deinit(allocator);
        allocator.free(splits);
    }
    var off: usize = 0;
    for (0..kf) |fi| {
        const fold_sz = (n_rows / kf) + @as(usize, if (fi < (n_rows % kf)) 1 else 0);
        const end = off + fold_sz;
        const va = try allocator.dupe(usize, idx[off..end]);
        errdefer allocator.free(va);
        const tr = try allocator.alloc(usize, n_rows - fold_sz);
        @memcpy(tr[0..off], idx[0..off]);
        @memcpy(tr[off..], idx[end..]);
        splits[fi] = .{ .train_idx = tr, .val_idx = va };
        built += 1;
        off = end;
    }
    return splits;
}

pub fn stratifiedKFold(allocator: Allocator, y: []const f32, n_classes: usize, k: usize, seed: u64) ![]Split {
    const n_rows = y.len;
    const kf = @max(@as(usize, 2), @min(k, n_rows));
    const fold_of = try allocator.alloc(usize, n_rows);
    defer allocator.free(fold_of);

    var rng = std.Random.DefaultPrng.init(seed);
    const rand = rng.random();
    var buckets = try allocator.alloc(std.ArrayList(usize), @max(n_classes, 1));
    defer {
        for (buckets) |*b| b.deinit(allocator);
        allocator.free(buckets);
    }
    for (buckets) |*b| b.* = .empty;
    for (y, 0..) |yv, r| {
        const c: usize = @min(buckets.len - 1, @as(usize, @intFromFloat(@max(0.0, @round(yv)))));
        try buckets[c].append(allocator, r);
    }
    var cursor: usize = 0;
    for (buckets) |*b| {
        rand.shuffle(usize, b.items);
        for (b.items) |r| {
            fold_of[r] = cursor % kf;
            cursor += 1;
        }
    }

    const splits = try allocator.alloc(Split, kf);
    var built: usize = 0;
    errdefer {
        for (splits[0..built]) |s| s.deinit(allocator);
        allocator.free(splits);
    }
    for (0..kf) |fi| {
        var tr_list: std.ArrayList(usize) = .empty;
        defer tr_list.deinit(allocator);
        var va_list: std.ArrayList(usize) = .empty;
        defer va_list.deinit(allocator);
        for (0..n_rows) |r| {
            if (fold_of[r] == fi) try va_list.append(allocator, r) else try tr_list.append(allocator, r);
        }
        const tr = try allocator.dupe(usize, tr_list.items);
        errdefer allocator.free(tr);
        const va = try allocator.dupe(usize, va_list.items);
        splits[fi] = .{ .train_idx = tr, .val_idx = va };
        built += 1;
    }
    return splits;
}

test "metrics roc_auc, pr_auc, f1, r2, stratified_kfold" {
    const allocator = std.testing.allocator;
    const yt = [_]f32{ 0, 0, 1, 1 };
    const sc = [_]f32{ 0.1, 0.4, 0.35, 0.8 };
    try std.testing.expect(@abs((try rocAuc(allocator, &yt, &sc)) - 0.75) < 1e-12);
    try std.testing.expect(@abs((try prAuc(allocator, &yt, &sc)) - (1.0 + 2.0 / 3.0) * 0.5) < 1e-12);

    // Tie handling
    const sc_tie = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    try std.testing.expect(@abs((try rocAuc(allocator, &yt, &sc_tie)) - 0.5) < 1e-12);

    const yp = [_]f32{ 0, 1, 1, 1 };
    try std.testing.expect(@abs(f1Score(&yt, &yp, 2) - 0.8) < 1e-12);
    try std.testing.expect(@abs(accuracy(&yt, &yp) - 0.75) < 1e-12);

    const y_reg = [_]f32{ 3.0, -0.5, 2.0, 7.0 };
    const p_reg = [_]f32{ 2.5, 0.0, 2.0, 8.0 };
    try std.testing.expect(@abs(r2Score(&y_reg, &p_reg) - 0.9486081370449679) < 1e-10);

    const y_sk = [_]f32{ 0, 0, 0, 0, 0, 1, 1, 1, 1, 1 };
    const splits = try stratifiedKFold(allocator, &y_sk, 2, 5, 42);
    defer freeSplits(allocator, splits);
    for (splits) |s| {
        try std.testing.expectEqual(@as(usize, 2), s.val_idx.len);
        var pos: usize = 0;
        for (s.val_idx) |idx| {
            if (y_sk[idx] == 1) pos += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), pos);
    }
}
