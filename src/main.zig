//! ztab CLI — Pure-Zig Tabular ML & Foundation Model Engine
//! Supports: LightGBM (train + infer + `.txt` compat), TabICL v2 (clf + reg),
//!           TabPFN v3.5 (unified clf + reg), and TabPFN v2.6 (clf + reg).

const std = @import("std");
const build_options = @import("build_options");
const ztab = @import("ztab");

const ModelKind = enum { lgbm, tabicl, tabpfn, tabpfn_v26 };
const TaskKind = enum { classification, regression };

const CliOpts = struct {
    model: ModelKind = .lgbm,
    task: TaskKind = .classification,
    device: ztab.compute.DeviceMode = .auto,
    threads: usize = 0,
    precision: ztab.compute.WeightDType = .f32,
    weights: ?[]const u8 = null,
    train_csv: ?[]const u8 = null,
    test_csv: ?[]const u8 = null,
    target_col: []const u8 = "target",
    out_csv: ?[]const u8 = null,
    // LightGBM options
    lgbm_load: ?[]const u8 = null,
    lgbm_save: ?[]const u8 = null,
    n_estimators: usize = 100,
    learning_rate: f64 = 0.1,
    num_leaves: usize = 31,
    min_data_in_leaf: usize = 20,
    lambda_l2: f64 = 0.0,
    // Foundation model options (TabICL / TabPFN)
    temperature: f32 = 0.9,
    ensemble: usize = 1,
    seed: u64 = 42,
    // Raw binary tensor mode for exact PyTorch oracle verification
    raw_x: ?[]const u8 = null,
    raw_y: ?[]const u8 = null,
    raw_out: ?[]const u8 = null,
    n_train: usize = 0,
    n_test: usize = 0,
    n_features: usize = 0,
    n_classes: usize = 2,
};

fn usage() void {
    std.debug.print(
        \\ztab v{s} — Pure-Zig Tabular ML/DL Engine (Apple Metal + Multi-threaded SIMD/AMX CPU)
        \\
        \\Usage:
        \\  ztab --model <lgbm|tabicl|tabpfn|tabpfn-v2.6> --task <classification|regression> [options]
        \\
        \\Common options:
        \\  --train <train.csv>       Training CSV/TSV file
        \\  --test <test.csv>         Test CSV/TSV file
        \\  --target <col>            Target column name (default: target)
        \\  --out <preds.csv>         Output predictions CSV path
        \\  --device <auto|metal|cpu> Compute backend (default: auto)
        \\  --threads <N>             CPU worker threads (default: auto)
        \\  --bf16                    Use BF16 weights on Metal/CPU
        \\  --q8                      Use fused Group-32 INT8 quantized weights on Metal/CPU
        \\  --weights <path>          Model .safetensors path (auto-detected under ~/.cache/ztab/)
        \\  --ensemble <K>            Feature-permutation ensemble size for TabICL/TabPFN (default: 1)
        \\  --seed <N>                Random seed (default: 42)
        \\
        \\LightGBM options:
        \\  --lgbm-load <model.txt>   Load existing LightGBM .txt model (skip training)
        \\  --lgbm-save <model.txt>   Save trained model in official LightGBM .txt format
        \\  --n-estimators <N>        Boosting rounds (default: 100)
        \\  --lr <f64>                Learning rate (default: 0.1)
        \\  --num-leaves <N>          Max leaves per tree (default: 31)
        \\  --min-data-in-leaf <N>    Min samples per leaf (default: 20)
        \\  --lambda-l2 <f64>         L2 leaf regularization (default: 0.0)
        \\
        \\Oracle raw-tensor mode (FP32 little-endian binary I/O):
        \\  --raw-x <x.bin> --raw-y <y.bin> --n-train N --n-test M --n-features H --raw-out <out.bin>
        \\
    , .{build_options.version});
}

fn precLabel(p: ztab.compute.WeightDType) []const u8 {
    return switch (p) {
        .f32 => "FP32",
        .bf16 => "BF16",
        .q8 => "Q8",
    };
}

fn parseArgs(allocator: std.mem.Allocator, args: []const []const u8) !?CliOpts {
    if (args.len < 2) {
        usage();
        return null;
    }
    var opts: CliOpts = .{};
    var idx: usize = 1;
    while (idx < args.len) : (idx += 1) {
        const arg = args[idx];
        const nextVal = struct {
            fn get(a: []const []const u8, i: *usize) ![]const u8 {
                if (i.* + 1 >= a.len) return error.MissingArg;
                i.* += 1;
                return a[i.*];
            }
        }.get;
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            usage();
            return null;
        } else if (std.mem.eql(u8, arg, "--model")) {
            const v = try nextVal(args, &idx);
            if (std.mem.eql(u8, v, "lgbm")) opts.model = .lgbm else if (std.mem.eql(u8, v, "tabicl")) opts.model = .tabicl else if (std.mem.eql(u8, v, "tabpfn") or std.mem.eql(u8, v, "tabpfn-v3.5")) opts.model = .tabpfn else if (std.mem.eql(u8, v, "tabpfn-v2.6") or std.mem.eql(u8, v, "tabpfn26")) opts.model = .tabpfn_v26 else return error.InvalidModel;
        } else if (std.mem.eql(u8, arg, "--task")) {
            const v = try nextVal(args, &idx);
            if (std.mem.eql(u8, v, "classification") or std.mem.eql(u8, v, "clf")) opts.task = .classification else if (std.mem.eql(u8, v, "regression") or std.mem.eql(u8, v, "reg")) opts.task = .regression else return error.InvalidTask;
        } else if (std.mem.eql(u8, arg, "--device")) {
            const v = try nextVal(args, &idx);
            if (std.mem.eql(u8, v, "auto")) opts.device = .auto else if (std.mem.eql(u8, v, "metal")) opts.device = .metal else if (std.mem.eql(u8, v, "cpu")) opts.device = .cpu else return error.InvalidDevice;
        } else if (std.mem.eql(u8, arg, "--bf16")) {
            opts.precision = .bf16;
        } else if (std.mem.eql(u8, arg, "--q8")) {
            opts.precision = .q8;
        } else if (std.mem.eql(u8, arg, "--threads")) {
            opts.threads = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--weights")) {
            opts.weights = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--train")) {
            opts.train_csv = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--test")) {
            opts.test_csv = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--target")) {
            opts.target_col = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--out") or std.mem.eql(u8, arg, "-o")) {
            opts.out_csv = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--lgbm-load")) {
            opts.lgbm_load = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--lgbm-save")) {
            opts.lgbm_save = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--n-estimators")) {
            opts.n_estimators = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            opts.learning_rate = try std.fmt.parseFloat(f64, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--num-leaves")) {
            opts.num_leaves = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--min-data-in-leaf")) {
            opts.min_data_in_leaf = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--lambda-l2")) {
            opts.lambda_l2 = try std.fmt.parseFloat(f64, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--temperature")) {
            opts.temperature = try std.fmt.parseFloat(f32, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--ensemble")) {
            opts.ensemble = @max(@as(usize, 1), try std.fmt.parseInt(usize, try nextVal(args, &idx), 10));
        } else if (std.mem.eql(u8, arg, "--seed")) {
            opts.seed = try std.fmt.parseInt(u64, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--raw-x")) {
            opts.raw_x = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--raw-y")) {
            opts.raw_y = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--raw-out")) {
            opts.raw_out = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--n-train")) {
            opts.n_train = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--n-test")) {
            opts.n_test = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--n-features")) {
            opts.n_features = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--n-classes")) {
            opts.n_classes = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else {
            std.debug.print("Unknown argument: {s}\n", .{arg});
            return error.UnknownArg;
        }
    }
    return opts;
}

fn defaultWeightsPath(allocator: std.mem.Allocator, model: ModelKind, task: TaskKind) ![]u8 {
    const home = std.c.getenv("HOME") orelse return error.NoHomeDir;
    const home_s = std.mem.span(home);
    return switch (model) {
        .tabicl => switch (task) {
            .classification => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/tabicl/tabicl-classifier-v2.safetensors" }),
            .regression => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/tabicl/tabicl-regressor-v2.safetensors" }),
        },
        .tabpfn => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/tabpfn/tabpfn-v3.5-20260909.safetensors" }),
        .tabpfn_v26 => switch (task) {
            .classification => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/tabpfn/tabpfn-v2.6-classifier.safetensors" }),
            .regression => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/tabpfn/tabpfn-v2.6-regressor.safetensors" }),
        },
        .lgbm => error.NoWeightsNeeded,
    };
}

fn permuteColumns(src: []const f32, dst: []f32, n_rows: usize, n_features: usize, perm: []const usize) void {
    for (0..n_rows) |r| {
        const srow = src[r * n_features .. (r + 1) * n_features];
        const drow = dst[r * n_features .. (r + 1) * n_features];
        for (0..n_features) |c| drow[c] = srow[perm[c]];
    }
}

fn readF32File(allocator: std.mem.Allocator, path: []const u8) ![]f32 {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    const size: usize = @intCast(stat.size);
    const raw = try allocator.alloc(u8, size);
    errdefer allocator.free(raw);
    var total: usize = 0;
    while (total < size) {
        const n = try file.readPositionalAll(io, raw[total..], total);
        if (n == 0) break;
        total += n;
    }
    const n_f32 = total / 4;
    const out = try allocator.alloc(f32, n_f32);
    @memcpy(std.mem.sliceAsBytes(out), raw[0 .. n_f32 * 4]);
    allocator.free(raw);
    return out;
}

fn writeF32File(path: []const u8, data: []const f32) !void {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writePositionalAll(io, std.mem.sliceAsBytes(data), 0);
}

fn writePredictionsCsv(allocator: std.mem.Allocator, path: []const u8, preds: []const f32, n_rows: usize, out_dim: usize, is_clf: bool) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    if (!is_clf) {
        try buf.appendSlice(allocator, "prediction\n");
        for (0..n_rows) |r| try buf.print(allocator, "{d:.6}\n", .{preds[r]});
    } else if (out_dim == 1) {
        try buf.appendSlice(allocator, "prob_1,pred_class\n");
        for (0..n_rows) |r| {
            const p = preds[r];
            const cls: usize = if (p >= 0.5) 1 else 0;
            try buf.print(allocator, "{d:.6},{d}\n", .{ p, cls });
        }
    } else {
        for (0..out_dim) |c| try buf.print(allocator, "prob_{d},", .{c});
        try buf.appendSlice(allocator, "pred_class\n");
        for (0..n_rows) |r| {
            var best_c: usize = 0;
            var best_p: f32 = -1.0;
            for (0..out_dim) |c| {
                const p = preds[r * out_dim + c];
                if (p > best_p) {
                    best_p = p;
                    best_c = c;
                }
                try buf.print(allocator, "{d:.6},", .{p});
            }
            try buf.print(allocator, "{d}\n", .{best_c});
        }
    }
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writePositionalAll(io, buf.items, 0);
}

fn printMetrics(y_true: []const f32, preds: []const f32, n_rows: usize, out_dim: usize, is_clf: bool) void {
    if (!is_clf) {
        var mse: f64 = 0.0;
        var mae: f64 = 0.0;
        var y_sum: f64 = 0.0;
        for (0..n_rows) |r| y_sum += @floatCast(y_true[r]);
        const y_mean = y_sum / @as(f64, @floatFromInt(n_rows));
        var ss_tot: f64 = 0.0;
        for (0..n_rows) |r| {
            const yt: f64 = @floatCast(y_true[r]);
            const yp: f64 = @floatCast(preds[r]);
            const d = yp - yt;
            mse += d * d;
            mae += @abs(d);
            const dt = yt - y_mean;
            ss_tot += dt * dt;
        }
        const rmse = @sqrt(mse / @as(f64, @floatFromInt(n_rows)));
        const r2 = if (ss_tot > 0) 1.0 - mse / ss_tot else 0.0;
        std.debug.print("Metrics (n={d}): RMSE={d:.5}  MAE={d:.5}  R2={d:.5}\n", .{ n_rows, rmse, mae / @as(f64, @floatFromInt(n_rows)), r2 });
    } else {
        var correct: usize = 0;
        var logloss: f64 = 0.0;
        for (0..n_rows) |r| {
            const yt: usize = @intFromFloat(@round(y_true[r]));
            if (out_dim == 1) {
                const p: f64 = std.math.clamp(@as(f64, @floatCast(preds[r])), 1e-7, 1.0 - 1e-7);
                const pred_c: usize = if (p >= 0.5) 1 else 0;
                if (pred_c == yt) correct += 1;
                logloss -= if (yt == 1) @log(p) else @log(1.0 - p);
            } else {
                var best_c: usize = 0;
                var best_p: f32 = -1.0;
                for (0..out_dim) |c| {
                    if (preds[r * out_dim + c] > best_p) {
                        best_p = preds[r * out_dim + c];
                        best_c = c;
                    }
                }
                if (best_c == yt) correct += 1;
                const pt: f64 = std.math.clamp(@as(f64, @floatCast(preds[r * out_dim + @min(yt, out_dim - 1)])), 1e-7, 1.0);
                logloss -= @log(pt);
            }
        }
        const acc = @as(f64, @floatFromInt(correct)) / @as(f64, @floatFromInt(n_rows));
        std.debug.print("Metrics (n={d}): Accuracy={d:.4} ({d}/{d})  LogLoss={d:.5}\n", .{ n_rows, acc, correct, n_rows, logloss / @as(f64, @floatFromInt(n_rows)) });
    }
}

fn nowMs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i64, ts.sec) * 1000 + @divTrunc(@as(i64, ts.nsec), 1_000_000);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    const opts = (try parseArgs(allocator, args)) orelse return;
    var diag: ztab.metal.Diag = .{};

    // ========================================================================
    // 1. Raw binary tensor oracle mode
    // ========================================================================
    if (opts.raw_x) |rx_path| {
        const x_all = try readF32File(allocator, rx_path);
        const y_tr: []f32 = if (opts.raw_y) |ry_path| try readF32File(allocator, ry_path) else &.{};
        switch (opts.model) {
            .lgbm => {
                const model_path = opts.lgbm_load orelse return error.MissingLgbmModel;
                var booster = try ztab.lgbm.Booster.loadTxt(allocator, model_path);
                defer booster.deinit();
                const out = try allocator.alloc(f32, opts.n_test * booster.num_tree_per_iteration);
                booster.predict(null, x_all, opts.n_test, opts.n_features, out, false);
                if (opts.raw_out) |ro| try writeF32File(ro, out);
                std.debug.print("ztab lgbm raw infer done ({d} rows x {d} out)\n", .{ opts.n_test, booster.num_tree_per_iteration });
            },
            .tabicl => {
                var eng = try ztab.compute.Engine.init(opts.device, opts.threads, opts.precision, &diag);
                defer eng.deinit();
                const wpath = opts.weights orelse try defaultWeightsPath(allocator, .tabicl, opts.task);
                const t0 = nowMs();
                var model = try ztab.tabicl.Model.load(allocator, &eng, wpath, &diag);
                defer model.deinit();
                const t1 = nowMs();
                const out = model.forwardRaw(&eng, x_all, y_tr, opts.n_train, opts.n_test, opts.n_features, &diag) catch |err| {
                    std.debug.print("TabICL error: {s} (diag: {s})\n", .{ @errorName(err), diag.message() });
                    return err;
                };
                const t2 = nowMs();
                if (opts.raw_out) |ro| try writeF32File(ro, out);
                std.debug.print("ztab tabicl [{s} {s}] load={d}ms forward={d}ms out=[{d},{d}]\n", .{ eng.deviceName(), precLabel(opts.precision), t1 - t0, t2 - t1, opts.n_test, model.outDim() });
            },
            .tabpfn => {
                var eng = try ztab.compute.Engine.init(opts.device, opts.threads, opts.precision, &diag);
                defer eng.deinit();
                const wpath = opts.weights orelse try defaultWeightsPath(allocator, .tabpfn, opts.task);
                const t0 = nowMs();
                var model = try ztab.tabpfn.Model.load(allocator, &eng, wpath, &diag);
                defer model.deinit();
                const t1 = nowMs();
                const t_kind: ztab.tabpfn.TaskType = if (opts.task == .classification) .multiclass else .regression;
                const out = model.forwardRaw(&eng, x_all, y_tr, opts.n_train, opts.n_test, opts.n_features, t_kind, &diag) catch |err| {
                    std.debug.print("TabPFN v3.5 error: {s} (diag: {s})\n", .{ @errorName(err), diag.message() });
                    return err;
                };
                const t2 = nowMs();
                if (opts.raw_out) |ro| try writeF32File(ro, out);
                std.debug.print("ztab tabpfn [{s} {s}] load={d}ms forward={d}ms out=[{d},{d}]\n", .{ eng.deviceName(), precLabel(opts.precision), t1 - t0, t2 - t1, opts.n_test, model.outDim(t_kind) });
            },
            .tabpfn_v26 => {
                var eng = try ztab.compute.Engine.init(opts.device, opts.threads, opts.precision, &diag);
                defer eng.deinit();
                const wpath = opts.weights orelse try defaultWeightsPath(allocator, .tabpfn_v26, opts.task);
                const t0 = nowMs();
                var model = try ztab.tabpfn_v26.Model.load(allocator, &eng, wpath, &diag);
                defer model.deinit();
                const t1 = nowMs();
                const out = model.forwardRaw(&eng, x_all, y_tr, opts.n_train, opts.n_test, opts.n_features, &diag) catch |err| {
                    std.debug.print("TabPFN v2.6 error: {s} (diag: {s})\n", .{ @errorName(err), diag.message() });
                    return err;
                };
                const t2 = nowMs();
                if (opts.raw_out) |ro| try writeF32File(ro, out);
                std.debug.print("ztab tabpfn-v2.6 [{s} {s}] load={d}ms forward={d}ms out=[{d},{d}]\n", .{ eng.deviceName(), precLabel(opts.precision), t1 - t0, t2 - t1, opts.n_test, model.outDim() });
            },
        }
        return;
    }

    // ========================================================================
    // 2. Standard CSV Tabular Pipeline
    // ========================================================================
    const is_clf = (opts.task == .classification);
    if (opts.model == .lgbm) {
        const pool = try ztab.compute.Pool.create(if (opts.threads > 0) opts.threads else 8);
        defer pool.destroy();

        var booster: ztab.lgbm.Booster = undefined;
        var owned_map: ?ztab.csv.CategoryMap = null;
        defer if (owned_map) |*m| m.deinit();

        if (opts.lgbm_load) |mpath| {
            booster = try ztab.lgbm.Booster.loadTxt(allocator, mpath);
        } else {
            const tr_path = opts.train_csv orelse return error.MissingTrainCsv;
            var loaded_tr = try ztab.csv.loadCsv(allocator, tr_path, null, .{
                .target_col = opts.target_col,
                .is_classification = is_clf,
                .allow_new_categories = true,
            });
            owned_map = loaded_tr.owned_map;
            defer loaded_tr.table.deinit();
            const y_tr = loaded_tr.table.y orelse return error.TargetColumnNotFound;
            const obj: ztab.lgbm.Objective = if (!is_clf) .regression else if (loaded_tr.table.n_classes <= 2) .binary else .multiclass;
            const t0 = nowMs();
            booster = try ztab.lgbm.train(allocator, pool, loaded_tr.table.x, y_tr, loaded_tr.table.n_rows, loaded_tr.table.n_features, .{
                .objective = obj,
                .num_class = if (obj == .multiclass) loaded_tr.table.n_classes else 1,
                .num_iterations = opts.n_estimators,
                .learning_rate = opts.learning_rate,
                .num_leaves = opts.num_leaves,
                .min_data_in_leaf = opts.min_data_in_leaf,
                .lambda_l2 = opts.lambda_l2,
                .seed = opts.seed,
            });
            const t1 = nowMs();
            std.debug.print("ztab lgbm trained {d} trees ({s}) on {d}x{d} in {d}ms\n", .{ booster.trees.items.len, obj.name(), loaded_tr.table.n_rows, loaded_tr.table.n_features, t1 - t0 });
            if (opts.lgbm_save) |sp| try booster.saveTxt(sp);
        }
        defer booster.deinit();

        if (opts.test_csv) |te_path| {
            var loaded_te = try ztab.csv.loadCsv(allocator, te_path, if (owned_map) |*m| m else null, .{
                .target_col = opts.target_col,
                .is_classification = is_clf,
                .allow_new_categories = false,
            });
            defer loaded_te.table.deinit();
            const out_dim = booster.num_tree_per_iteration;
            const preds = try allocator.alloc(f32, loaded_te.table.n_rows * out_dim);
            const t0 = nowMs();
            booster.predict(pool, loaded_te.table.x, loaded_te.table.n_rows, loaded_te.table.n_features, preds, false);
            const t1 = nowMs();
            std.debug.print("ztab lgbm predicted {d} rows in {d}ms\n", .{ loaded_te.table.n_rows, t1 - t0 });
            if (loaded_te.table.y) |yt| printMetrics(yt, preds, loaded_te.table.n_rows, out_dim, is_clf);
            if (opts.out_csv) |op| try writePredictionsCsv(allocator, op, preds, loaded_te.table.n_rows, out_dim, is_clf);
        }
        return;
    }

    // Foundation models (TabICL v2, TabPFN v3.5, TabPFN v2.6) with 1x load + optional feature-permutation ensemble
    const tr_path = opts.train_csv orelse return error.MissingTrainCsv;
    const te_path = opts.test_csv orelse return error.MissingTestCsv;
    var loaded_tr = try ztab.csv.loadCsv(allocator, tr_path, null, .{
        .target_col = opts.target_col,
        .is_classification = is_clf,
        .allow_new_categories = true,
    });
    defer loaded_tr.table.deinit();
    defer if (loaded_tr.owned_map) |*m| m.deinit();
    const y_tr = loaded_tr.table.y orelse return error.TargetColumnNotFound;

    var loaded_te = try ztab.csv.loadCsv(allocator, te_path, if (loaded_tr.owned_map) |*m| m else null, .{
        .target_col = opts.target_col,
        .is_classification = is_clf,
        .allow_new_categories = false,
    });
    defer loaded_te.table.deinit();

    const n_tr = loaded_tr.table.n_rows;
    const n_te = loaded_te.table.n_rows;
    const n_feat = loaded_tr.table.n_features;
    const C = if (is_clf) loaded_tr.table.n_classes else 1;
    const out_dim = if (is_clf) C else 1;

    var eng = try ztab.compute.Engine.init(opts.device, opts.threads, opts.precision, &diag);
    defer eng.deinit();
    const wpath = opts.weights orelse try defaultWeightsPath(allocator, opts.model, opts.task);

    const x_tr_p = try allocator.alloc(f32, n_tr * n_feat);
    const x_te_p = try allocator.alloc(f32, n_te * n_feat);
    const perm = try allocator.alloc(usize, n_feat);
    const ens_acc = try allocator.alloc(f32, n_te * out_dim);
    @memset(ens_acc, 0.0);

    var rng = std.Random.DefaultPrng.init(opts.seed);
    const rand = rng.random();

    const t0 = nowMs();
    switch (opts.model) {
        .tabicl => {
            var model = try ztab.tabicl.Model.load(allocator, &eng, wpath, &diag);
            defer model.deinit();
            const t1 = nowMs();
            for (0..opts.ensemble) |m| {
                for (0..n_feat) |i| perm[i] = i;
                if (m > 0) rand.shuffle(usize, perm);
                permuteColumns(loaded_tr.table.x, x_tr_p, n_tr, n_feat, perm);
                permuteColumns(loaded_te.table.x, x_te_p, n_te, n_feat, perm);
                const sub = if (is_clf)
                    try ztab.tabicl.predictClassification(&model, &eng, x_tr_p, y_tr, x_te_p, n_tr, n_te, n_feat, C, opts.temperature, &diag)
                else
                    try ztab.tabicl.predictRegression(&model, &eng, x_tr_p, y_tr, x_te_p, n_tr, n_te, n_feat, &diag);
                for (0..n_te * out_dim) |i| ens_acc[i] += sub[i];
            }
            const t2 = nowMs();
            const inv_k: f32 = 1.0 / @as(f32, @floatFromInt(opts.ensemble));
            for (ens_acc) |*v| v.* *= inv_k;
            std.debug.print("ztab tabicl [{s} {s}] load={d}ms infer={d}ms (ens={d}, {d} train, {d} test, {d} feat)\n", .{ eng.deviceName(), precLabel(opts.precision), t1 - t0, t2 - t1, opts.ensemble, n_tr, n_te, n_feat });
        },
        .tabpfn => {
            var model = try ztab.tabpfn.Model.load(allocator, &eng, wpath, &diag);
            defer model.deinit();
            const t1 = nowMs();
            for (0..opts.ensemble) |m| {
                for (0..n_feat) |i| perm[i] = i;
                if (m > 0) rand.shuffle(usize, perm);
                permuteColumns(loaded_tr.table.x, x_tr_p, n_tr, n_feat, perm);
                permuteColumns(loaded_te.table.x, x_te_p, n_te, n_feat, perm);
                const sub = if (is_clf)
                    try ztab.tabpfn.predictClassification(&model, &eng, x_tr_p, y_tr, x_te_p, n_tr, n_te, n_feat, C, opts.temperature, &diag)
                else
                    try ztab.tabpfn.predictRegression(&model, &eng, x_tr_p, y_tr, x_te_p, n_tr, n_te, n_feat, &diag);
                for (0..n_te * out_dim) |i| ens_acc[i] += sub[i];
            }
            const t2 = nowMs();
            const inv_k: f32 = 1.0 / @as(f32, @floatFromInt(opts.ensemble));
            for (ens_acc) |*v| v.* *= inv_k;
            std.debug.print("ztab tabpfn [{s} {s}] load={d}ms infer={d}ms (ens={d}, {d} train, {d} test, {d} feat)\n", .{ eng.deviceName(), precLabel(opts.precision), t1 - t0, t2 - t1, opts.ensemble, n_tr, n_te, n_feat });
        },
        .tabpfn_v26 => {
            var model = try ztab.tabpfn_v26.Model.load(allocator, &eng, wpath, &diag);
            defer model.deinit();
            const t1 = nowMs();
            for (0..opts.ensemble) |m| {
                for (0..n_feat) |i| perm[i] = i;
                if (m > 0) rand.shuffle(usize, perm);
                permuteColumns(loaded_tr.table.x, x_tr_p, n_tr, n_feat, perm);
                permuteColumns(loaded_te.table.x, x_te_p, n_te, n_feat, perm);
                const sub = if (is_clf)
                    try ztab.tabpfn_v26.predictClassification(&model, &eng, x_tr_p, y_tr, x_te_p, n_tr, n_te, n_feat, C, opts.temperature, &diag)
                else
                    try ztab.tabpfn_v26.predictRegression(&model, &eng, x_tr_p, y_tr, x_te_p, n_tr, n_te, n_feat, &diag);
                for (0..n_te * out_dim) |i| ens_acc[i] += sub[i];
            }
            const t2 = nowMs();
            const inv_k: f32 = 1.0 / @as(f32, @floatFromInt(opts.ensemble));
            for (ens_acc) |*v| v.* *= inv_k;
            std.debug.print("ztab tabpfn-v2.6 [{s} {s}] load={d}ms infer={d}ms (ens={d}, {d} train, {d} test, {d} feat)\n", .{ eng.deviceName(), precLabel(opts.precision), t1 - t0, t2 - t1, opts.ensemble, n_tr, n_te, n_feat });
        },
        .lgbm => unreachable,
    }

    if (loaded_te.table.y) |yt| printMetrics(yt, ens_acc, n_te, out_dim, is_clf);
    if (opts.out_csv) |op| try writePredictionsCsv(allocator, op, ens_acc, n_te, out_dim, is_clf);
}
