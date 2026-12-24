//! ztab CLI — Pure-Zig Tabular ML & Foundation Model Engine
//! Classic ML: lgbm, xgb, catboost, rf, et, ridge, logreg, mlp
//! Foundation Models: tabicl, nanotabicl, tabpfn (v3.5), tabpfn-v2.6, kumo-small, kumo-large, causilo
//! Synthetic Prior: --gen-prior (NanoTabICL SCM generator)

const std = @import("std");
const build_options = @import("build_options");
const ztab = @import("ztab");

const ModelKind = enum {
    lgbm,
    xgb,
    catboost,
    rf,
    et,
    ridge,
    logreg,
    mlp,
    tabicl,
    nanotabicl,
    tabpfn,
    tabpfn_v26,
    kumo_small,
    kumo_large,
    causilo,
};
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
    // GBDT / Classic ML options
    lgbm_load: ?[]const u8 = null,
    lgbm_save: ?[]const u8 = null,
    xgb_load: ?[]const u8 = null,
    xgb_save: ?[]const u8 = null,
    catboost_load: ?[]const u8 = null,
    catboost_save: ?[]const u8 = null,
    n_estimators: usize = 100,
    n_trees: usize = 100,
    learning_rate: f64 = 0.1,
    num_leaves: usize = 31,
    max_depth: usize = 6,
    min_data_in_leaf: usize = 20,
    lambda_l2: f64 = 1.0,
    alpha: f64 = 1.0,
    epochs: usize = 100,
    hidden_dim: usize = 128,
    // Foundation model options
    temperature: f32 = 0.9,
    ensemble: usize = 1,
    seed: u64 = 42,
    profile: bool = false,
    bench_kernels: bool = false,
    no_mpp: bool = false,
    // Prior generator options
    gen_prior: ?[]const u8 = null,
    n_rows: usize = 300,
    filter_prior: bool = false,
    // Raw binary tensor mode for exact PyTorch oracle verification
    raw_x: ?[]const u8 = null,
    raw_y: ?[]const u8 = null,
    raw_out: ?[]const u8 = null,
    n_train: usize = 0,
    n_test: usize = 0,
    n_features: usize = 10,
    n_classes: usize = 2,
};

fn usage() void {
    std.debug.print(
        \\ztab v{s} — Pure-Zig Tabular ML/DL Engine (Apple Metal + Multi-threaded SIMD/AMX CPU)
        \\
        \\Usage:
        \\  ztab --model <model> --task <classification|regression> [options]
        \\
        \\Models:
        \\  Classic ML:  lgbm | xgb | catboost | rf | et | ridge | logreg | mlp
        \\  Foundation:  tabicl | nanotabicl | tabpfn | tabpfn-v2.6 | kumo-small | kumo-large | causilo
        \\
        \\Common options:
        \\  --train <train.csv>       Training CSV/TSV file
        \\  --test <test.csv>         Test CSV/TSV file
        \\  --target <col>            Target column name (default: target)
        \\  --out <preds.csv>         Output predictions CSV path
        \\  --device <auto|metal|cpu> Compute backend (default: auto)
        \\  --threads <N>             CPU worker threads (default: auto)
        \\  --f16 / --bf16 / --q8     FP16, BF16, or fused Group-32 INT8 weights (Metal/CPU)
        \\  --weights <path>          Model .safetensors path (auto-detected under ~/.cache/ztab/)
        \\  --ensemble <K>            Feature-permutation ensemble size (default: 1)
        \\  --seed <N>                Random seed (default: 42)
        \\  --profile                 Per-kernel Metal GPU timing & allocation breakdown
        \\  --bench-kernels           Run Metal GEMM/SDPA kernel microbenchmarks and exit
        \\  --no-mpp                  Disable Metal 4 MPP matmul2d fast path (A/B compare)
        \\
        \\Classic ML options:
        \\  --lgbm-load / --lgbm-save <model.txt>      LightGBM .txt import/export
        \\  --xgb-load / --xgb-save <model.json>       XGBoost JSON import/export
        \\  --catboost-load / --catboost-save <m.json> CatBoost oblivious-tree JSON import/export
        \\  --n-estimators <N>        Boosting rounds (default: 100)
        \\  --n-trees <N>             RF / ExtraTrees count (default: 100)
        \\  --lr <f64>                Learning rate (default: 0.1)
        \\  --num-leaves <N>          LightGBM max leaves (default: 31)
        \\  --max-depth <N>           XGB/CatBoost/Forest max depth (default: 6)
        \\  --min-data-in-leaf <N>    Min samples per leaf (default: 20)
        \\  --lambda-l2 <f64>         L2 regularization (default: 1.0)
        \\  --alpha <f64>             Ridge / LogReg L2 penalty (default: 1.0)
        \\  --epochs <N>              MLP training epochs (default: 100)
        \\  --hidden-dim <N>          MLP hidden width (default: 128)
        \\
        \\NanoTabICL synthetic SCM prior generator:
        \\  --gen-prior <out.csv> --n-rows N --n-features C --task classification|regression [--n-classes K] [--seed S] [--filter]
        \\
        \\Oracle raw-tensor mode (FP32 little-endian binary I/O):
        \\  --raw-x <x.bin> --raw-y <y.bin> --n-train N --n-test M --n-features H --raw-out <out.bin>
        \\
    , .{build_options.version});
}

fn precLabel(p: ztab.compute.WeightDType) []const u8 {
    return switch (p) {
        .f32 => "FP32",
        .f16 => "FP16",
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
            if (std.mem.eql(u8, v, "lgbm")) opts.model = .lgbm else if (std.mem.eql(u8, v, "xgb") or std.mem.eql(u8, v, "xgboost")) opts.model = .xgb else if (std.mem.eql(u8, v, "catboost") or std.mem.eql(u8, v, "cb")) opts.model = .catboost else if (std.mem.eql(u8, v, "rf")) opts.model = .rf else if (std.mem.eql(u8, v, "et") or std.mem.eql(u8, v, "extratrees")) opts.model = .et else if (std.mem.eql(u8, v, "ridge")) opts.model = .ridge else if (std.mem.eql(u8, v, "logreg") or std.mem.eql(u8, v, "lr")) opts.model = .logreg else if (std.mem.eql(u8, v, "mlp")) opts.model = .mlp else if (std.mem.eql(u8, v, "tabicl")) opts.model = .tabicl else if (std.mem.eql(u8, v, "nanotabicl")) opts.model = .nanotabicl else if (std.mem.eql(u8, v, "tabpfn") or std.mem.eql(u8, v, "tabpfn-v3.5")) opts.model = .tabpfn else if (std.mem.eql(u8, v, "tabpfn-v2.6") or std.mem.eql(u8, v, "tabpfn26")) opts.model = .tabpfn_v26 else if (std.mem.eql(u8, v, "kumo-small")) opts.model = .kumo_small else if (std.mem.eql(u8, v, "kumo") or std.mem.eql(u8, v, "kumo-large")) opts.model = .kumo_large else if (std.mem.eql(u8, v, "causilo")) opts.model = .causilo else return error.InvalidModel;
        } else if (std.mem.eql(u8, arg, "--task")) {
            const v = try nextVal(args, &idx);
            if (std.mem.eql(u8, v, "classification") or std.mem.eql(u8, v, "clf")) opts.task = .classification else if (std.mem.eql(u8, v, "regression") or std.mem.eql(u8, v, "reg")) opts.task = .regression else return error.InvalidTask;
        } else if (std.mem.eql(u8, arg, "--device")) {
            const v = try nextVal(args, &idx);
            if (std.mem.eql(u8, v, "auto")) opts.device = .auto else if (std.mem.eql(u8, v, "metal")) opts.device = .metal else if (std.mem.eql(u8, v, "cpu")) opts.device = .cpu else return error.InvalidDevice;
        } else if (std.mem.eql(u8, arg, "--f16")) {
            opts.precision = .f16;
        } else if (std.mem.eql(u8, arg, "--bf16")) {
            opts.precision = .bf16;
        } else if (std.mem.eql(u8, arg, "--q8")) {
            opts.precision = .q8;
        } else if (std.mem.eql(u8, arg, "--filter")) {
            opts.filter_prior = true;
        } else if (std.mem.eql(u8, arg, "--profile")) {
            opts.profile = true;
        } else if (std.mem.eql(u8, arg, "--bench-kernels")) {
            opts.bench_kernels = true;
        } else if (std.mem.eql(u8, arg, "--no-mpp")) {
            opts.no_mpp = true;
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
        } else if (std.mem.eql(u8, arg, "--gen-prior")) {
            opts.gen_prior = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--n-rows")) {
            opts.n_rows = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--lgbm-load")) {
            opts.lgbm_load = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--lgbm-save")) {
            opts.lgbm_save = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--xgb-load")) {
            opts.xgb_load = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--xgb-save")) {
            opts.xgb_save = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--catboost-load")) {
            opts.catboost_load = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--catboost-save")) {
            opts.catboost_save = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--n-estimators")) {
            opts.n_estimators = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--n-trees")) {
            opts.n_trees = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            opts.learning_rate = try std.fmt.parseFloat(f64, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--num-leaves")) {
            opts.num_leaves = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--max-depth")) {
            opts.max_depth = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--min-data-in-leaf")) {
            opts.min_data_in_leaf = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--lambda-l2")) {
            opts.lambda_l2 = try std.fmt.parseFloat(f64, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--alpha")) {
            opts.alpha = try std.fmt.parseFloat(f64, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--epochs")) {
            opts.epochs = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--hidden-dim")) {
            opts.hidden_dim = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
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
        .tabicl, .nanotabicl => switch (task) {
            .classification => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/tabicl/tabicl-classifier-v2.safetensors" }),
            .regression => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/tabicl/tabicl-regressor-v2.safetensors" }),
        },
        .tabpfn => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/tabpfn/tabpfn-v3.5-20260909.safetensors" }),
        .tabpfn_v26 => switch (task) {
            .classification => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/tabpfn/tabpfn-v2.6-classifier.safetensors" }),
            .regression => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/tabpfn/tabpfn-v2.6-regressor.safetensors" }),
        },
        .kumo_small => switch (task) {
            .classification => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/kumo/small_classifier.safetensors" }),
            .regression => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/kumo/small_regressor.safetensors" }),
        },
        .kumo_large => switch (task) {
            .classification => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/kumo/large_classifier.safetensors" }),
            .regression => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/kumo/large_regressor.safetensors" }),
        },
        .causilo => switch (task) {
            .classification => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/causilo/classifier.safetensors" }),
            .regression => std.fs.path.join(allocator, &.{ home_s, ".cache/ztab/causilo/regressor.safetensors" }),
        },
        else => error.NoWeightsNeeded,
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

fn f64ToF32(allocator: std.mem.Allocator, src: []const f64) ![]f32 {
    const out = try allocator.alloc(f32, src.len);
    for (src, 0..) |v, i| out[i] = @floatCast(v);
    return out;
}

fn f32ToF64(allocator: std.mem.Allocator, src: []const f32) ![]f64 {
    const out = try allocator.alloc(f64, src.len);
    for (src, 0..) |v, i| out[i] = @floatCast(v);
    return out;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    const opts = (try parseArgs(allocator, args)) orelse return;
    var diag: ztab.metal.Diag = .{};

    // ========================================================================
    // 0. NanoTabICL SCM Synthetic Prior Generator / Kernel Microbenchmark
    // ========================================================================
    if (opts.bench_kernels) {
        var eng = try ztab.compute.Engine.init(opts.device, opts.threads, opts.precision, &diag);
        defer eng.deinit();
        if (opts.no_mpp) eng.has_mpp = false;
        try eng.benchKernels(&diag);
        return;
    }
    if (opts.gen_prior) |out_path| {
        const t0 = nowMs();
        var ds = try ztab.prior.generateDataset(allocator, .{
            .n_rows = opts.n_rows,
            .n_features = opts.n_features,
            .task = if (opts.task == .classification) .classification else .regression,
            .n_classes = opts.n_classes,
            .filter = opts.filter_prior,
            .seed = opts.seed,
        });
        defer ds.deinit();
        try ds.writeCsv(out_path);
        const t1 = nowMs();
        std.debug.print("ztab prior generated {d}x{d} ({s}, filter={}) -> {s} in {d}ms\n", .{ ds.n_rows, ds.n_features, @tagName(opts.task), opts.filter_prior, out_path, t1 - t0 });
        return;
    }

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
            .xgb => {
                const model_path = opts.xgb_load orelse return error.MissingXgbModel;
                var m = try ztab.xgboost.Model.loadJson(allocator, model_path);
                defer m.deinit();
                const n_out = m.numOutputs();
                const out64 = try allocator.alloc(f64, opts.n_test * n_out);
                m.predict(x_all, opts.n_test, out64);
                const out = try f64ToF32(allocator, out64);
                if (opts.raw_out) |ro| try writeF32File(ro, out);
                std.debug.print("ztab xgb raw infer done ({d} rows x {d} out)\n", .{ opts.n_test, n_out });
            },
            .tabicl, .nanotabicl => {
                var eng = try ztab.compute.Engine.init(opts.device, opts.threads, opts.precision, &diag);
                defer eng.deinit();
                const wpath = opts.weights orelse try defaultWeightsPath(allocator, opts.model, opts.task);
                const t0 = nowMs();
                var model = try ztab.tabicl.Model.load(allocator, &eng, wpath, &diag);
                defer model.deinit();
                const t1 = nowMs();
                eng.profile_enabled = opts.profile;
                eng.resetProfile();
                const out = model.forwardRaw(&eng, x_all, y_tr, opts.n_train, opts.n_test, opts.n_features, &diag) catch |err| {
                    std.debug.print("TabICL error: {s} (diag: {s})\n", .{ @errorName(err), diag.message() });
                    return err;
                };
                const t2 = nowMs();
                if (opts.raw_out) |ro| try writeF32File(ro, out);
                std.debug.print("ztab {s} [{s} {s}] load={d}ms forward={d}ms gpu={d:.2}ms out=[{d},{d}]\n", .{ @tagName(opts.model), eng.deviceName(), precLabel(opts.precision), t1 - t0, t2 - t1, eng.batched_gpu_us * 1e-3, opts.n_test, model.outDim() });
                if (opts.profile) eng.printProfile();
            },
            .tabpfn => {
                var eng = try ztab.compute.Engine.init(opts.device, opts.threads, opts.precision, &diag);
                defer eng.deinit();
                const wpath = opts.weights orelse try defaultWeightsPath(allocator, .tabpfn, opts.task);
                const t0 = nowMs();
                var model = try ztab.tabpfn.Model.load(allocator, &eng, wpath, &diag);
                defer model.deinit();
                const t1 = nowMs();
                eng.profile_enabled = opts.profile;
                eng.resetProfile();
                const t_kind: ztab.tabpfn.TaskType = if (opts.task == .classification) .multiclass else .regression;
                const out = model.forwardRaw(&eng, x_all, y_tr, opts.n_train, opts.n_test, opts.n_features, t_kind, &diag) catch |err| {
                    std.debug.print("TabPFN v3.5 error: {s} (diag: {s})\n", .{ @errorName(err), diag.message() });
                    return err;
                };
                const t2 = nowMs();
                if (opts.raw_out) |ro| try writeF32File(ro, out);
                std.debug.print("ztab tabpfn [{s} {s}] load={d}ms forward={d}ms gpu={d:.2}ms out=[{d},{d}]\n", .{ eng.deviceName(), precLabel(opts.precision), t1 - t0, t2 - t1, eng.batched_gpu_us * 1e-3, opts.n_test, model.outDim(t_kind) });
                if (opts.profile) eng.printProfile();
            },
            .tabpfn_v26 => {
                var eng = try ztab.compute.Engine.init(opts.device, opts.threads, opts.precision, &diag);
                defer eng.deinit();
                const wpath = opts.weights orelse try defaultWeightsPath(allocator, .tabpfn_v26, opts.task);
                const t0 = nowMs();
                var model = try ztab.tabpfn_v26.Model.load(allocator, &eng, wpath, &diag);
                defer model.deinit();
                const t1 = nowMs();
                eng.profile_enabled = opts.profile;
                eng.resetProfile();
                const out = model.forwardRaw(&eng, x_all, y_tr, opts.n_train, opts.n_test, opts.n_features, &diag) catch |err| {
                    std.debug.print("TabPFN v2.6 error: {s} (diag: {s})\n", .{ @errorName(err), diag.message() });
                    return err;
                };
                const t2 = nowMs();
                if (opts.raw_out) |ro| try writeF32File(ro, out);
                std.debug.print("ztab tabpfn-v2.6 [{s} {s}] load={d}ms forward={d}ms gpu={d:.2}ms out=[{d},{d}]\n", .{ eng.deviceName(), precLabel(opts.precision), t1 - t0, t2 - t1, eng.batched_gpu_us * 1e-3, opts.n_test, model.outDim() });
                if (opts.profile) eng.printProfile();
            },
            .kumo_small, .kumo_large => {
                var eng = try ztab.compute.Engine.init(opts.device, opts.threads, opts.precision, &diag);
                defer eng.deinit();
                const wpath = opts.weights orelse try defaultWeightsPath(allocator, opts.model, opts.task);
                const t0 = nowMs();
                var model = try ztab.kumo.Model.load(allocator, &eng, wpath, &diag);
                defer model.deinit();
                const t1 = nowMs();
                eng.profile_enabled = opts.profile;
                eng.resetProfile();
                const out = model.forwardRaw(&eng, x_all, y_tr, null, opts.n_train, opts.n_test, opts.n_features, &diag) catch |err| {
                    std.debug.print("Kumo error: {s} (diag: {s})\n", .{ @errorName(err), diag.message() });
                    return err;
                };
                const t2 = nowMs();
                if (opts.raw_out) |ro| try writeF32File(ro, out);
                std.debug.print("ztab {s} [{s} {s}] load={d}ms forward={d}ms gpu={d:.2}ms out=[{d},{d}]\n", .{ @tagName(opts.model), eng.deviceName(), precLabel(opts.precision), t1 - t0, t2 - t1, eng.batched_gpu_us * 1e-3, opts.n_test, model.outDim() });
                if (opts.profile) eng.printProfile();
            },
            .causilo => {
                var eng = try ztab.compute.Engine.init(opts.device, opts.threads, opts.precision, &diag);
                defer eng.deinit();
                const wpath = opts.weights orelse try defaultWeightsPath(allocator, .causilo, opts.task);
                const t0 = nowMs();
                var model = try ztab.causilo.Model.load(allocator, &eng, wpath, &diag);
                defer model.deinit();
                const t1 = nowMs();
                eng.profile_enabled = opts.profile;
                eng.resetProfile();
                const out = model.forwardRaw(&eng, x_all, y_tr, opts.n_train, opts.n_test, opts.n_features, &diag) catch |err| {
                    std.debug.print("Causilo error: {s} (diag: {s})\n", .{ @errorName(err), diag.message() });
                    return err;
                };
                const t2 = nowMs();
                if (opts.raw_out) |ro| try writeF32File(ro, out);
                std.debug.print("ztab causilo [{s} {s}] load={d}ms forward={d}ms gpu={d:.2}ms out=[{d},{d}]\n", .{ eng.deviceName(), precLabel(opts.precision), t1 - t0, t2 - t1, eng.batched_gpu_us * 1e-3, opts.n_test, model.outDim() });
                if (opts.profile) eng.printProfile();
            },
            else => return error.RawModeUnsupported,
        }
        return;
    }

    // ========================================================================
    // 2. Standard CSV Tabular Pipeline
    // ========================================================================
    const is_clf = (opts.task == .classification);
    const tr_path = opts.train_csv;
    const te_path = opts.test_csv;

    // Classic ML dispatch
    switch (opts.model) {
        .lgbm => {
            var pool: ?*ztab.compute.Pool = null;
            defer if (pool) |p| p.destroy();
            var booster: ztab.lgbm.Booster = undefined;
            var owned_map: ?ztab.csv.CategoryMap = null;
            defer if (owned_map) |*m| m.deinit();
            if (opts.lgbm_load) |mpath| {
                pool = try ztab.compute.Pool.create(if (opts.threads > 0) opts.threads else 8);
                booster = try ztab.lgbm.Booster.loadTxt(allocator, mpath);
            } else {
                const tp = tr_path orelse return error.MissingTrainCsv;
                var loaded_tr = try ztab.csv.loadCsv(allocator, tp, null, .{ .target_col = opts.target_col, .is_classification = is_clf, .allow_new_categories = true });
                owned_map = loaded_tr.owned_map;
                defer loaded_tr.table.deinit();
                const auto_threads: usize = if (loaded_tr.table.n_rows * loaded_tr.table.n_features < 20_000) 1 else 8;
                pool = try ztab.compute.Pool.create(if (opts.threads > 0) opts.threads else auto_threads);
                const y_tr = loaded_tr.table.y orelse return error.TargetColumnNotFound;
                const obj: ztab.lgbm.Objective = if (!is_clf) .regression else if (loaded_tr.table.n_classes <= 2) .binary else .multiclass;
                const t0 = nowMs();
                booster = try ztab.lgbm.train(allocator, pool.?, loaded_tr.table.x, y_tr, loaded_tr.table.n_rows, loaded_tr.table.n_features, .{
                    .objective = obj,
                    .num_class = if (obj == .multiclass) loaded_tr.table.n_classes else 1,
                    .num_iterations = opts.n_estimators,
                    .learning_rate = opts.learning_rate,
                    .num_leaves = opts.num_leaves,
                    .min_data_in_leaf = opts.min_data_in_leaf,
                    .lambda_l2 = opts.lambda_l2,
                    .seed = opts.seed,
                });
                std.debug.print("ztab lgbm trained {d} trees ({s}) on {d}x{d} in {d}ms\n", .{ booster.trees.items.len, obj.name(), loaded_tr.table.n_rows, loaded_tr.table.n_features, nowMs() - t0 });
                if (opts.lgbm_save) |sp| try booster.saveTxt(sp);
            }
            defer booster.deinit();
            if (te_path) |tep| {
                var loaded_te = try ztab.csv.loadCsv(allocator, tep, if (owned_map) |*m| m else null, .{ .target_col = opts.target_col, .is_classification = is_clf, .allow_new_categories = false });
                defer loaded_te.table.deinit();
                const out_dim = booster.num_tree_per_iteration;
                const preds = try allocator.alloc(f32, loaded_te.table.n_rows * out_dim);
                const t0 = nowMs();
                booster.predict(pool.?, loaded_te.table.x, loaded_te.table.n_rows, loaded_te.table.n_features, preds, false);
                std.debug.print("ztab lgbm predicted {d} rows in {d}ms\n", .{ loaded_te.table.n_rows, nowMs() - t0 });
                if (loaded_te.table.y) |yt| printMetrics(yt, preds, loaded_te.table.n_rows, out_dim, is_clf);
                if (opts.out_csv) |op| try writePredictionsCsv(allocator, op, preds, loaded_te.table.n_rows, out_dim, is_clf);
            }
            return;
        },
        .xgb => {
            var model: ztab.xgboost.Model = undefined;
            var owned_map: ?ztab.csv.CategoryMap = null;
            defer if (owned_map) |*m| m.deinit();
            const pool = try ztab.compute.Pool.create(if (opts.threads > 0) opts.threads else 8);
            defer pool.destroy();
            if (opts.xgb_load) |mp| {
                model = try ztab.xgboost.Model.loadJson(allocator, mp);
            } else {
                const tp = tr_path orelse return error.MissingTrainCsv;
                var loaded_tr = try ztab.csv.loadCsv(allocator, tp, null, .{ .target_col = opts.target_col, .is_classification = is_clf, .allow_new_categories = true });
                owned_map = loaded_tr.owned_map;
                defer loaded_tr.table.deinit();
                const y_tr = try f32ToF64(allocator, loaded_tr.table.y orelse return error.TargetColumnNotFound);
                const obj: ztab.xgboost.Objective = if (!is_clf) .regression else if (loaded_tr.table.n_classes <= 2) .binary else .multiclass;
                const t0 = nowMs();
                model = try ztab.xgboost.train(allocator, loaded_tr.table.x, y_tr, loaded_tr.table.n_rows, loaded_tr.table.n_features, .{
                    .objective = obj,
                    .num_class = if (obj == .multiclass) loaded_tr.table.n_classes else 1,
                    .n_estimators = opts.n_estimators,
                    .learning_rate = opts.learning_rate,
                    .max_depth = opts.max_depth,
                    .reg_lambda = opts.lambda_l2,
                    .seed = opts.seed,
                }, pool);
                std.debug.print("ztab xgb trained {d} trees on {d}x{d} in {d}ms\n", .{ model.trees.len, loaded_tr.table.n_rows, loaded_tr.table.n_features, nowMs() - t0 });
                if (opts.xgb_save) |sp| try model.saveJson(allocator, sp);
            }
            defer model.deinit();
            if (te_path) |tep| {
                var loaded_te = try ztab.csv.loadCsv(allocator, tep, if (owned_map) |*m| m else null, .{ .target_col = opts.target_col, .is_classification = is_clf, .allow_new_categories = false });
                defer loaded_te.table.deinit();
                const out_dim = model.numOutputs();
                const p64 = try allocator.alloc(f64, loaded_te.table.n_rows * out_dim);
                const t0 = nowMs();
                model.predictPool(pool, loaded_te.table.x, loaded_te.table.n_rows, p64);
                const preds = try f64ToF32(allocator, p64);
                std.debug.print("ztab xgb predicted {d} rows in {d}ms\n", .{ loaded_te.table.n_rows, nowMs() - t0 });
                if (loaded_te.table.y) |yt| printMetrics(yt, preds, loaded_te.table.n_rows, out_dim, is_clf);
                if (opts.out_csv) |op| try writePredictionsCsv(allocator, op, preds, loaded_te.table.n_rows, out_dim, is_clf);
            }
            return;
        },
        .catboost => {
            var model: ztab.catboost.Model = undefined;
            var owned_map: ?ztab.csv.CategoryMap = null;
            defer if (owned_map) |*m| m.deinit();
            const pool = try ztab.compute.Pool.create(if (opts.threads > 0) opts.threads else 8);
            defer pool.destroy();
            if (opts.catboost_load) |mp| {
                model = try ztab.catboost.Model.loadJson(allocator, mp);
            } else {
                const tp = tr_path orelse return error.MissingTrainCsv;
                var loaded_tr = try ztab.csv.loadCsv(allocator, tp, null, .{ .target_col = opts.target_col, .is_classification = is_clf, .allow_new_categories = true });
                owned_map = loaded_tr.owned_map;
                defer loaded_tr.table.deinit();
                const y_tr = try f32ToF64(allocator, loaded_tr.table.y orelse return error.TargetColumnNotFound);
                const obj: ztab.catboost.Objective = if (!is_clf) .regression else if (loaded_tr.table.n_classes <= 2) .binary else .multiclass;
                const t0 = nowMs();
                model = try ztab.catboost.train(allocator, loaded_tr.table.x, y_tr, loaded_tr.table.n_rows, loaded_tr.table.n_features, .{
                    .objective = obj,
                    .num_class = if (obj == .multiclass) loaded_tr.table.n_classes else 1,
                    .n_estimators = opts.n_estimators,
                    .learning_rate = opts.learning_rate,
                    .depth = opts.max_depth,
                    .l2_leaf_reg = opts.lambda_l2,
                    .seed = opts.seed,
                }, pool);
                std.debug.print("ztab catboost trained {d} oblivious trees on {d}x{d} in {d}ms\n", .{ model.trees.len, loaded_tr.table.n_rows, loaded_tr.table.n_features, nowMs() - t0 });
                if (opts.catboost_save) |sp| try model.saveJson(allocator, sp);
            }
            defer model.deinit();
            if (te_path) |tep| {
                var loaded_te = try ztab.csv.loadCsv(allocator, tep, if (owned_map) |*m| m else null, .{ .target_col = opts.target_col, .is_classification = is_clf, .allow_new_categories = false });
                defer loaded_te.table.deinit();
                const out_dim = model.numOutputs();
                const p64 = try allocator.alloc(f64, loaded_te.table.n_rows * out_dim);
                const t0 = nowMs();
                model.predict(loaded_te.table.x, loaded_te.table.n_rows, p64);
                const preds = try f64ToF32(allocator, p64);
                std.debug.print("ztab catboost predicted {d} rows in {d}ms\n", .{ loaded_te.table.n_rows, nowMs() - t0 });
                if (loaded_te.table.y) |yt| printMetrics(yt, preds, loaded_te.table.n_rows, out_dim, is_clf);
                if (opts.out_csv) |op| try writePredictionsCsv(allocator, op, preds, loaded_te.table.n_rows, out_dim, is_clf);
            }
            return;
        },
        .rf, .et, .ridge, .logreg, .mlp => {
            const tp = tr_path orelse return error.MissingTrainCsv;
            const tep = te_path orelse return error.MissingTestCsv;
            var loaded_tr = try ztab.csv.loadCsv(allocator, tp, null, .{ .target_col = opts.target_col, .is_classification = is_clf, .allow_new_categories = true });
            defer loaded_tr.table.deinit();
            defer if (loaded_tr.owned_map) |*m| m.deinit();
            var loaded_te = try ztab.csv.loadCsv(allocator, tep, if (loaded_tr.owned_map) |*m| m else null, .{ .target_col = opts.target_col, .is_classification = is_clf, .allow_new_categories = false });
            defer loaded_te.table.deinit();

            const y_tr = try f32ToF64(allocator, loaded_tr.table.y orelse return error.TargetColumnNotFound);
            const n_tr = loaded_tr.table.n_rows;
            const n_te = loaded_te.table.n_rows;
            const nf = loaded_tr.table.n_features;
            const nc = if (is_clf) loaded_tr.table.n_classes else 1;
            const t0 = nowMs();
            var out_dim: usize = if (is_clf) nc else 1;
            var p64: []f64 = undefined;

            switch (opts.model) {
                .rf, .et => {
                    const pool = try ztab.compute.Pool.create(if (opts.threads > 0) opts.threads else 8);
                    defer pool.destroy();
                    var fm = try ztab.forest.train(allocator, loaded_tr.table.x, y_tr, n_tr, nf, .{
                        .mode = if (opts.model == .rf) .rf else .et,
                        .task = if (is_clf) .classification else .regression,
                        .n_trees = opts.n_trees,
                        .max_depth = if (opts.max_depth == 6) 16 else opts.max_depth,
                        .num_class = nc,
                        .bootstrap = (opts.model == .rf),
                        .seed = opts.seed,
                    }, pool);
                    defer fm.deinit();
                    out_dim = fm.out_dim;
                    p64 = try allocator.alloc(f64, n_te * out_dim);
                    fm.predictPool(pool, loaded_te.table.x, n_te, p64);
                },
                .ridge => {
                    var rm = try ztab.linear.trainRidge(allocator, loaded_tr.table.x, y_tr, n_tr, nf, opts.alpha);
                    defer rm.deinit();
                    out_dim = 1;
                    p64 = try allocator.alloc(f64, n_te);
                    rm.predict(loaded_te.table.x, n_te, p64);
                },
                .logreg => {
                    var lm = try ztab.linear.trainLogreg(allocator, loaded_tr.table.x, y_tr, n_tr, nf, nc, opts.alpha, 500);
                    defer lm.deinit();
                    out_dim = lm.out_dim;
                    p64 = try allocator.alloc(f64, n_te * out_dim);
                    lm.predict(loaded_te.table.x, n_te, p64);
                },
                .mlp => {
                    const pool = try ztab.compute.Pool.create(if (opts.threads > 0) opts.threads else 8);
                    defer pool.destroy();
                    const obj: ztab.mlp.Objective = if (!is_clf) .regression else if (nc <= 2) .binary else .multiclass;
                    var mm = try ztab.mlp.train(allocator, loaded_tr.table.x, y_tr, n_tr, nf, .{
                        .objective = obj,
                        .num_class = nc,
                        .hidden_dim = opts.hidden_dim,
                        .epochs = opts.epochs,
                        .lr = if (opts.learning_rate == 0.1) 3e-3 else opts.learning_rate,
                        .seed = opts.seed,
                    }, pool);
                    defer mm.deinit();
                    out_dim = mm.out_dim;
                    p64 = try allocator.alloc(f64, n_te * out_dim);
                    mm.predict(loaded_te.table.x, n_te, p64);
                },
                else => unreachable,
            }
            const preds = try f64ToF32(allocator, p64);
            std.debug.print("ztab {s} fit+predict ({d} train, {d} test, {d} feat) in {d}ms\n", .{ @tagName(opts.model), n_tr, n_te, nf, nowMs() - t0 });
            if (loaded_te.table.y) |yt| printMetrics(yt, preds, n_te, out_dim, is_clf);
            if (opts.out_csv) |op| try writePredictionsCsv(allocator, op, preds, n_te, out_dim, is_clf);
            return;
        },
        else => {},
    }

    // Foundation models with 1x load + optional feature-permutation ensemble
    const tp = tr_path orelse return error.MissingTrainCsv;
    const tep = te_path orelse return error.MissingTestCsv;
    var loaded_tr = try ztab.csv.loadCsv(allocator, tp, null, .{ .target_col = opts.target_col, .is_classification = is_clf, .allow_new_categories = true });
    defer loaded_tr.table.deinit();
    defer if (loaded_tr.owned_map) |*m| m.deinit();
    const y_tr = loaded_tr.table.y orelse return error.TargetColumnNotFound;

    var loaded_te = try ztab.csv.loadCsv(allocator, tep, if (loaded_tr.owned_map) |*m| m else null, .{ .target_col = opts.target_col, .is_classification = is_clf, .allow_new_categories = false });
    defer loaded_te.table.deinit();

    const n_tr = loaded_tr.table.n_rows;
    const n_te = loaded_te.table.n_rows;
    const n_feat = loaded_tr.table.n_features;
    const C = if (is_clf) loaded_tr.table.n_classes else 1;
    const out_dim = if (is_clf) C else 1;

    var eng = try ztab.compute.Engine.init(opts.device, opts.threads, opts.precision, &diag);
    defer eng.deinit();
    eng.profile_enabled = opts.profile;
    const wpath = opts.weights orelse try defaultWeightsPath(allocator, opts.model, opts.task);

    const x_tr_p = try allocator.alloc(f32, n_tr * n_feat);
    const x_te_p = try allocator.alloc(f32, n_te * n_feat);
    const perm = try allocator.alloc(usize, n_feat);
    const ens_acc = try allocator.alloc(f32, n_te * out_dim);
    @memset(ens_acc, 0.0);

    var rng = std.Random.DefaultPrng.init(opts.seed);
    const rand = rng.random();

    const t0 = nowMs();
    var t1: i64 = t0;
    var t2: i64 = t0;
    switch (opts.model) {
        .tabicl, .nanotabicl => {
            var model = try ztab.tabicl.Model.load(allocator, &eng, wpath, &diag);
            defer model.deinit();
            t1 = nowMs();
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
            t2 = nowMs();
        },
        .tabpfn => {
            var model = try ztab.tabpfn.Model.load(allocator, &eng, wpath, &diag);
            defer model.deinit();
            t1 = nowMs();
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
            t2 = nowMs();
        },
        .tabpfn_v26 => {
            var model = try ztab.tabpfn_v26.Model.load(allocator, &eng, wpath, &diag);
            defer model.deinit();
            t1 = nowMs();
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
            t2 = nowMs();
        },
        .kumo_small, .kumo_large => {
            var model = try ztab.kumo.Model.load(allocator, &eng, wpath, &diag);
            defer model.deinit();
            t1 = nowMs();
            for (0..opts.ensemble) |m| {
                for (0..n_feat) |i| perm[i] = i;
                if (m > 0) rand.shuffle(usize, perm);
                permuteColumns(loaded_tr.table.x, x_tr_p, n_tr, n_feat, perm);
                permuteColumns(loaded_te.table.x, x_te_p, n_te, n_feat, perm);
                const sub = if (is_clf)
                    try ztab.kumo.predictClassification(&model, &eng, x_tr_p, y_tr, x_te_p, null, n_tr, n_te, n_feat, C, &diag)
                else
                    try ztab.kumo.predictRegression(&model, &eng, x_tr_p, y_tr, x_te_p, null, n_tr, n_te, n_feat, &diag);
                for (0..n_te * out_dim) |i| ens_acc[i] += sub[i];
            }
            t2 = nowMs();
        },
        .causilo => {
            var model = try ztab.causilo.Model.load(allocator, &eng, wpath, &diag);
            defer model.deinit();
            t1 = nowMs();
            for (0..opts.ensemble) |m| {
                for (0..n_feat) |i| perm[i] = i;
                if (m > 0) rand.shuffle(usize, perm);
                permuteColumns(loaded_tr.table.x, x_tr_p, n_tr, n_feat, perm);
                permuteColumns(loaded_te.table.x, x_te_p, n_te, n_feat, perm);
                const sub = if (is_clf)
                    try ztab.causilo.predictClassification(&model, &eng, x_tr_p, y_tr, x_te_p, n_tr, n_te, n_feat, C, &diag)
                else
                    try ztab.causilo.predictRegression(&model, &eng, x_tr_p, y_tr, x_te_p, n_tr, n_te, n_feat, &diag);
                for (0..n_te * out_dim) |i| ens_acc[i] += sub[i];
            }
            t2 = nowMs();
        },
        else => unreachable,
    }
    const inv_k: f32 = 1.0 / @as(f32, @floatFromInt(opts.ensemble));
    for (ens_acc) |*v| v.* *= inv_k;
    std.debug.print("ztab {s} [{s} {s}] load={d}ms infer={d}ms gpu={d:.2}ms (ens={d}, {d} train, {d} test, {d} feat)\n", .{ @tagName(opts.model), eng.deviceName(), precLabel(opts.precision), t1 - t0, t2 - t1, eng.batched_gpu_us * 1e-3, opts.ensemble, n_tr, n_te, n_feat });
    if (opts.profile) eng.printProfile();

    if (loaded_te.table.y) |yt| printMetrics(yt, ens_acc, n_te, out_dim, is_clf);
    if (opts.out_csv) |op| try writePredictionsCsv(allocator, op, ens_acc, n_te, out_dim, is_clf);
}
