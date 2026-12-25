//! ztab CLI — Pure-Zig Tabular ML & Foundation Model Engine
//! Classic ML: lgbm, xgb, catboost, rf, et, ridge, logreg, lasso, elasticnet, svm, knn, nb, mlp
//! Unsupervised: pca, kmeans, dbscan
//! Foundation Models: tabicl, nanotabicl, tabpfn (v3.5), tabpfn-v2.6, kumo-small, kumo-large, causilo
//! DataFrame: --df-info / --df-convert (CSV, Parquet, Arrow IPC, .npy, .npz)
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
    lasso,
    elasticnet,
    svm,
    knn,
    nb,
    mlp,
    pca,
    kmeans,
    dbscan,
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
    l1_ratio: f64 = 0.5,
    k: usize = 5,
    kernel: ztab.classic_ml.SvmKernel = .rbf,
    gamma: f64 = 0.0,
    eps: f64 = 0.5,
    min_samples: usize = 5,
    n_components: usize = 2,
    cv: usize = 0,
    epochs: usize = 100,
    hidden_dim: usize = 128,
    // DataFrame CLI options
    df_info: ?[]const u8 = null,
    df_convert: ?[]const u8 = null,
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
        \\  Classic ML:   lgbm | xgb | catboost | rf | et | ridge | logreg | lasso | elasticnet | svm | knn | nb | mlp
        \\  Unsupervised: pca | kmeans | dbscan
        \\  Foundation:   tabicl | nanotabicl | tabpfn | tabpfn-v2.6 | kumo-small | kumo-large | causilo
        \\
        \\Common options:
        \\  --train <file>            Training table (CSV/TSV/Parquet/Arrow/Feather/NPY/NPZ)
        \\  --test <file>             Test table (CSV/TSV/Parquet/Arrow/Feather/NPY/NPZ)
        \\  --target <col>            Target column name (default: target)
        \\  --out <file>              Output predictions CSV path (or converted table with --df-convert)
        \\  --cv <K>                  Run K-fold CV (StratifiedKFold for clf, KFold for reg) on --train
        \\  --device <auto|metal|cuda|cpu> Compute backend (default: auto)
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
        \\  --alpha <f64>             Ridge / LogReg / Lasso / ElasticNet penalty (default: 1.0)
        \\  --l1-ratio <f64>          ElasticNet L1 mix (default: 0.5; 1.0 for lasso)
        \\  --k <N>                   KNN neighbors / KMeans clusters (default: 5)
        \\  --kernel <linear|rbf>     SVM kernel (default: rbf)
        \\  --gamma <f64>             SVM RBF gamma (default: 0 = scale)
        \\  --eps <f64>               DBSCAN neighborhood radius (default: 0.5)
        \\  --min-samples <N>         DBSCAN min points (default: 5)
        \\  --n-components <N>        PCA output dimensions (default: 2)
        \\  --epochs <N>              MLP training epochs (default: 100)
        \\  --hidden-dim <N>          MLP hidden width (default: 128)
        \\
        \\DataFrame tools:
        \\  --df-info <path>          Print schema, shape, describe stats, and head preview
        \\  --df-convert <in> --out <out>  Convert between CSV, Parquet, Arrow/Feather, NPY/NPZ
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
            if (std.mem.eql(u8, v, "lgbm")) opts.model = .lgbm else if (std.mem.eql(u8, v, "xgb") or std.mem.eql(u8, v, "xgboost")) opts.model = .xgb else if (std.mem.eql(u8, v, "catboost") or std.mem.eql(u8, v, "cb")) opts.model = .catboost else if (std.mem.eql(u8, v, "rf")) opts.model = .rf else if (std.mem.eql(u8, v, "et") or std.mem.eql(u8, v, "extratrees")) opts.model = .et else if (std.mem.eql(u8, v, "ridge")) opts.model = .ridge else if (std.mem.eql(u8, v, "logreg") or std.mem.eql(u8, v, "lr")) opts.model = .logreg else if (std.mem.eql(u8, v, "lasso")) opts.model = .lasso else if (std.mem.eql(u8, v, "elasticnet") or std.mem.eql(u8, v, "enet")) opts.model = .elasticnet else if (std.mem.eql(u8, v, "svm") or std.mem.eql(u8, v, "svc") or std.mem.eql(u8, v, "svr")) opts.model = .svm else if (std.mem.eql(u8, v, "knn")) opts.model = .knn else if (std.mem.eql(u8, v, "nb") or std.mem.eql(u8, v, "gnb")) opts.model = .nb else if (std.mem.eql(u8, v, "mlp")) opts.model = .mlp else if (std.mem.eql(u8, v, "pca")) opts.model = .pca else if (std.mem.eql(u8, v, "kmeans")) opts.model = .kmeans else if (std.mem.eql(u8, v, "dbscan")) opts.model = .dbscan else if (std.mem.eql(u8, v, "tabicl")) opts.model = .tabicl else if (std.mem.eql(u8, v, "nanotabicl")) opts.model = .nanotabicl else if (std.mem.eql(u8, v, "tabpfn") or std.mem.eql(u8, v, "tabpfn-v3.5")) opts.model = .tabpfn else if (std.mem.eql(u8, v, "tabpfn-v2.6") or std.mem.eql(u8, v, "tabpfn26")) opts.model = .tabpfn_v26 else if (std.mem.eql(u8, v, "kumo-small")) opts.model = .kumo_small else if (std.mem.eql(u8, v, "kumo") or std.mem.eql(u8, v, "kumo-large")) opts.model = .kumo_large else if (std.mem.eql(u8, v, "causilo")) opts.model = .causilo else return error.InvalidModel;
        } else if (std.mem.eql(u8, arg, "--task")) {
            const v = try nextVal(args, &idx);
            if (std.mem.eql(u8, v, "classification") or std.mem.eql(u8, v, "clf")) opts.task = .classification else if (std.mem.eql(u8, v, "regression") or std.mem.eql(u8, v, "reg")) opts.task = .regression else return error.InvalidTask;
        } else if (std.mem.eql(u8, arg, "--device")) {
            const v = try nextVal(args, &idx);
            if (std.mem.eql(u8, v, "auto")) opts.device = .auto else if (std.mem.eql(u8, v, "metal")) opts.device = .metal else if (std.mem.eql(u8, v, "cuda")) opts.device = .cuda else if (std.mem.eql(u8, v, "cpu")) opts.device = .cpu else return error.InvalidDevice;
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
        } else if (std.mem.eql(u8, arg, "--l1-ratio")) {
            opts.l1_ratio = try std.fmt.parseFloat(f64, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--k")) {
            opts.k = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--kernel")) {
            const v = try nextVal(args, &idx);
            if (std.mem.eql(u8, v, "linear")) opts.kernel = .linear else if (std.mem.eql(u8, v, "rbf")) opts.kernel = .rbf else return error.InvalidKernel;
        } else if (std.mem.eql(u8, arg, "--gamma")) {
            opts.gamma = try std.fmt.parseFloat(f64, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--eps")) {
            opts.eps = try std.fmt.parseFloat(f64, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--min-samples")) {
            opts.min_samples = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--n-components")) {
            opts.n_components = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--cv")) {
            opts.cv = try std.fmt.parseInt(usize, try nextVal(args, &idx), 10);
        } else if (std.mem.eql(u8, arg, "--df-info")) {
            opts.df_info = try allocator.dupe(u8, try nextVal(args, &idx));
        } else if (std.mem.eql(u8, arg, "--df-convert")) {
            opts.df_convert = try allocator.dupe(u8, try nextVal(args, &idx));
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

fn endsWithIgnoreCase(haystack: []const u8, suffix: []const u8) bool {
    if (haystack.len < suffix.len) return false;
    return std.ascii.eqlIgnoreCase(haystack[haystack.len - suffix.len ..], suffix);
}

fn loadTableAuto(
    allocator: std.mem.Allocator,
    path: []const u8,
    cat_map: ?*ztab.csv.CategoryMap,
    target_col: ?[]const u8,
    is_clf: bool,
    allow_new: bool,
) !struct { table: ztab.csv.Table, owned_map: ?ztab.csv.CategoryMap } {
    if (endsWithIgnoreCase(path, ".parquet") or endsWithIgnoreCase(path, ".pq") or
        endsWithIgnoreCase(path, ".arrow") or endsWithIgnoreCase(path, ".feather") or
        endsWithIgnoreCase(path, ".ipc") or endsWithIgnoreCase(path, ".npy") or
        endsWithIgnoreCase(path, ".npz"))
    {
        var frame = try ztab.df.DataFrame.readAuto(allocator, path);
        defer frame.deinit();
        const res = try frame.toTable(target_col, cat_map, is_clf, allow_new);
        return .{ .table = res.table, .owned_map = res.owned_map };
    }
    const res = try ztab.csv.loadCsv(allocator, path, cat_map, .{
        .target_col = target_col orelse "target",
        .is_classification = is_clf,
        .allow_new_categories = allow_new,
    });
    return .{ .table = res.table, .owned_map = res.owned_map };
}

fn writeDfAuto(frame: *const ztab.df.DataFrame, path: []const u8) !void {
    if (endsWithIgnoreCase(path, ".parquet") or endsWithIgnoreCase(path, ".pq")) {
        try frame.writeParquet(path, .snappy);
    } else if (endsWithIgnoreCase(path, ".npy")) {
        try frame.writeNpyF32(path);
    } else {
        try frame.writeCsv(path);
    }
}

fn printMetrics(allocator: std.mem.Allocator, y_true: []const f32, preds: []const f32, n_rows: usize, out_dim: usize, is_clf: bool) void {
    if (!is_clf) {
        const r = ztab.metrics.rmse(y_true[0..n_rows], preds[0..n_rows]);
        const m = ztab.metrics.mae(y_true[0..n_rows], preds[0..n_rows]);
        const r2 = ztab.metrics.r2Score(y_true[0..n_rows], preds[0..n_rows]);
        std.debug.print("Metrics (n={d}): RMSE={d:.5}  MAE={d:.5}  R2={d:.5}\n", .{ n_rows, r, m, r2 });
    } else {
        const n_classes: usize = if (out_dim <= 1) 2 else out_dim;
        const pred_cls = allocator.alloc(f32, n_rows) catch return;
        defer allocator.free(pred_cls);
        var bin_scores: ?[]f32 = null;
        defer if (bin_scores) |bs| allocator.free(bs);
        if (out_dim <= 1) {
            for (0..n_rows) |r| pred_cls[r] = if (preds[r] >= 0.5) 1.0 else 0.0;
        } else {
            if (n_classes == 2) bin_scores = allocator.alloc(f32, n_rows) catch null;
            for (0..n_rows) |r| {
                var best_c: usize = 0;
                var best_p: f32 = -1.0;
                for (0..out_dim) |c| {
                    if (preds[r * out_dim + c] > best_p) {
                        best_p = preds[r * out_dim + c];
                        best_c = c;
                    }
                }
                pred_cls[r] = @floatFromInt(best_c);
                if (bin_scores) |bs| bs[r] = preds[r * out_dim + 1];
            }
        }
        const acc = ztab.metrics.accuracy(y_true[0..n_rows], pred_cls);
        const f1 = ztab.metrics.f1Score(y_true[0..n_rows], pred_cls, n_classes);
        const ll = ztab.metrics.logLoss(y_true[0..n_rows], preds[0 .. n_rows * out_dim], n_classes);
        if (n_classes == 2) {
            const scores: []const f32 = if (bin_scores) |bs| bs else preds[0..n_rows];
            const auc = ztab.metrics.rocAuc(allocator, y_true[0..n_rows], scores) catch std.math.nan(f64);
            const pr = ztab.metrics.prAuc(allocator, y_true[0..n_rows], scores) catch std.math.nan(f64);
            std.debug.print("Metrics (n={d}): Accuracy={d:.4}  F1={d:.4}  ROC-AUC={d:.5}  PR-AUC={d:.5}  LogLoss={d:.5}\n", .{ n_rows, acc, f1, auc, pr, ll });
        } else {
            std.debug.print("Metrics (n={d}): Accuracy={d:.4}  MacroF1={d:.4}  LogLoss={d:.5}\n", .{ n_rows, acc, f1, ll });
        }
    }
}

fn gatherRows(allocator: std.mem.Allocator, x: []const f32, y: []const f32, idx: []const usize, n_feat: usize) !struct { x: []f32, y: []f32 } {
    const xo = try allocator.alloc(f32, idx.len * n_feat);
    const yo = try allocator.alloc(f32, idx.len);
    for (idx, 0..) |r, i| {
        @memcpy(xo[i * n_feat .. (i + 1) * n_feat], x[r * n_feat .. (r + 1) * n_feat]);
        yo[i] = y[r];
    }
    return .{ .x = xo, .y = yo };
}

fn fitPredictClassic(
    allocator: std.mem.Allocator,
    opts: CliOpts,
    pool: ?*ztab.compute.Pool,
    x_tr: []const f32,
    y_tr: []const f32,
    n_tr: usize,
    x_te: []const f32,
    n_te: usize,
    nf: usize,
    nc: usize,
    is_clf: bool,
) !struct { preds: []f32, out_dim: usize } {
    const y_tr64 = try f32ToF64(allocator, y_tr[0..n_tr]);
    defer allocator.free(y_tr64);
    switch (opts.model) {
        .lgbm => {
            const obj: ztab.lgbm.Objective = if (!is_clf) .regression else if (nc <= 2) .binary else .multiclass;
            var booster = try ztab.lgbm.train(allocator, pool.?, x_tr, y_tr, n_tr, nf, .{
                .objective = obj,
                .num_class = if (obj == .multiclass) nc else 1,
                .num_iterations = opts.n_estimators,
                .learning_rate = opts.learning_rate,
                .num_leaves = opts.num_leaves,
                .min_data_in_leaf = opts.min_data_in_leaf,
                .lambda_l2 = opts.lambda_l2,
                .seed = opts.seed,
            });
            defer booster.deinit();
            const out_dim = booster.num_tree_per_iteration;
            const out = try allocator.alloc(f32, n_te * out_dim);
            booster.predict(pool.?, x_te, n_te, nf, out, false);
            return .{ .preds = out, .out_dim = out_dim };
        },
        .xgb => {
            const obj: ztab.xgboost.Objective = if (!is_clf) .regression else if (nc <= 2) .binary else .multiclass;
            var m = try ztab.xgboost.train(allocator, x_tr, y_tr64, n_tr, nf, .{
                .objective = obj,
                .num_class = if (obj == .multiclass) nc else 1,
                .n_estimators = opts.n_estimators,
                .learning_rate = opts.learning_rate,
                .max_depth = opts.max_depth,
                .reg_lambda = opts.lambda_l2,
                .seed = opts.seed,
            }, pool.?);
            defer m.deinit();
            const out_dim = m.numOutputs();
            const p64 = try allocator.alloc(f64, n_te * out_dim);
            defer allocator.free(p64);
            m.predictPool(pool.?, x_te, n_te, p64);
            return .{ .preds = try f64ToF32(allocator, p64), .out_dim = out_dim };
        },
        .catboost => {
            const obj: ztab.catboost.Objective = if (!is_clf) .regression else if (nc <= 2) .binary else .multiclass;
            var m = try ztab.catboost.train(allocator, x_tr, y_tr64, n_tr, nf, .{
                .objective = obj,
                .num_class = if (obj == .multiclass) nc else 1,
                .n_estimators = opts.n_estimators,
                .learning_rate = opts.learning_rate,
                .depth = opts.max_depth,
                .l2_leaf_reg = opts.lambda_l2,
                .seed = opts.seed,
            }, pool.?);
            defer m.deinit();
            const out_dim = m.numOutputs();
            const p64 = try allocator.alloc(f64, n_te * out_dim);
            defer allocator.free(p64);
            m.predict(x_te, n_te, p64);
            return .{ .preds = try f64ToF32(allocator, p64), .out_dim = out_dim };
        },
        .rf, .et => {
            var fm = try ztab.forest.train(allocator, x_tr, y_tr64, n_tr, nf, .{
                .mode = if (opts.model == .rf) .rf else .et,
                .task = if (is_clf) .classification else .regression,
                .n_trees = opts.n_trees,
                .max_depth = if (opts.max_depth == 6) 16 else opts.max_depth,
                .num_class = nc,
                .bootstrap = (opts.model == .rf),
                .seed = opts.seed,
            }, pool.?);
            defer fm.deinit();
            const out_dim = fm.out_dim;
            const p64 = try allocator.alloc(f64, n_te * out_dim);
            defer allocator.free(p64);
            fm.predictPool(pool.?, x_te, n_te, p64);
            return .{ .preds = try f64ToF32(allocator, p64), .out_dim = out_dim };
        },
        .ridge => {
            var rm = try ztab.linear.trainRidge(allocator, x_tr, y_tr64, n_tr, nf, opts.alpha);
            defer rm.deinit();
            const p64 = try allocator.alloc(f64, n_te);
            defer allocator.free(p64);
            rm.predict(x_te, n_te, p64);
            return .{ .preds = try f64ToF32(allocator, p64), .out_dim = 1 };
        },
        .logreg => {
            var lm = try ztab.linear.trainLogreg(allocator, x_tr, y_tr64, n_tr, nf, nc, opts.alpha, 500);
            defer lm.deinit();
            const out_dim = lm.out_dim;
            const p64 = try allocator.alloc(f64, n_te * out_dim);
            defer allocator.free(p64);
            lm.predict(x_te, n_te, p64);
            return .{ .preds = try f64ToF32(allocator, p64), .out_dim = out_dim };
        },
        .lasso, .elasticnet => {
            var em = try ztab.classic_ml.trainElasticNet(allocator, x_tr, y_tr64, n_tr, nf, .{
                .alpha = opts.alpha,
                .l1_ratio = if (opts.model == .lasso) 1.0 else opts.l1_ratio,
            });
            defer em.deinit();
            const p64 = try allocator.alloc(f64, n_te);
            defer allocator.free(p64);
            em.predict(x_te, n_te, p64);
            return .{ .preds = try f64ToF32(allocator, p64), .out_dim = 1 };
        },
        .nb => {
            var m = try ztab.classic_ml.trainGaussianNB(allocator, x_tr, y_tr, n_tr, nf, nc, 1e-9);
            defer m.deinit();
            const p64 = try allocator.alloc(f64, n_te * nc);
            defer allocator.free(p64);
            m.predictProba(x_te, n_te, p64);
            return .{ .preds = try f64ToF32(allocator, p64), .out_dim = nc };
        },
        .knn => {
            var m = try ztab.classic_ml.KnnModel.fit(allocator, x_tr, y_tr, n_tr, nf, if (is_clf) nc else 0, opts.k, .euclidean, .uniform);
            defer m.deinit();
            const out_dim: usize = if (is_clf) nc else 1;
            const p64 = try allocator.alloc(f64, n_te * out_dim);
            defer allocator.free(p64);
            m.predict(x_te, n_te, p64, pool);
            return .{ .preds = try f64ToF32(allocator, p64), .out_dim = out_dim };
        },
        .svm => {
            const sp: ztab.classic_ml.SvmParams = .{
                .C = if (opts.alpha == 1.0) 1.0 else opts.alpha,
                .gamma = opts.gamma,
                .kernel = opts.kernel,
                .seed = opts.seed,
            };
            if (is_clf) {
                var m = try ztab.classic_ml.trainSvc(allocator, x_tr, y_tr, n_tr, nf, nc, sp);
                defer m.deinit();
                const p64 = try allocator.alloc(f64, n_te * nc);
                defer allocator.free(p64);
                m.predictProba(x_te, n_te, p64);
                return .{ .preds = try f64ToF32(allocator, p64), .out_dim = nc };
            } else {
                var m = try ztab.classic_ml.trainSvr(allocator, x_tr, y_tr64, n_tr, nf, sp);
                defer m.deinit();
                const p64 = try allocator.alloc(f64, n_te);
                defer allocator.free(p64);
                m.predict(x_te, n_te, p64);
                return .{ .preds = try f64ToF32(allocator, p64), .out_dim = 1 };
            }
        },
        .mlp => {
            const obj: ztab.mlp.Objective = if (!is_clf) .regression else if (nc <= 2) .binary else .multiclass;
            var mm = try ztab.mlp.train(allocator, x_tr, y_tr64, n_tr, nf, .{
                .objective = obj,
                .num_class = nc,
                .hidden_dim = opts.hidden_dim,
                .epochs = opts.epochs,
                .lr = if (opts.learning_rate == 0.1) 3e-3 else opts.learning_rate,
                .seed = opts.seed,
            }, pool.?);
            defer mm.deinit();
            const out_dim = mm.out_dim;
            const p64 = try allocator.alloc(f64, n_te * out_dim);
            defer allocator.free(p64);
            mm.predict(x_te, n_te, p64);
            return .{ .preds = try f64ToF32(allocator, p64), .out_dim = out_dim };
        },
        else => return error.UnsupportedModelForClassic,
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
    if (opts.df_info) |path| {
        var frame = try ztab.df.DataFrame.readAuto(allocator, path);
        defer frame.deinit();
        std.debug.print("DataFrame: {s}  shape=({d}, {d})\n", .{ path, frame.n_rows, frame.columns.items.len });
        for (frame.columns.items, 0..) |c, i| {
            std.debug.print("  [{d}] {s}: {s}\n", .{ i, c.name, @tagName(c.dtype()) });
        }
        const head_s = try frame.formatTable(allocator, 10);
        defer allocator.free(head_s);
        std.debug.print("\n{s}\n", .{head_s});
        var desc = try frame.describe();
        defer desc.deinit();
        const desc_s = try desc.formatTable(allocator, 20);
        defer allocator.free(desc_s);
        std.debug.print("\nDescribe:\n{s}\n", .{desc_s});
        return;
    }
    if (opts.df_convert) |in_path| {
        const out_path = opts.out_csv orelse return error.MissingOutPath;
        const t0 = nowMs();
        var frame = try ztab.df.DataFrame.readAuto(allocator, in_path);
        defer frame.deinit();
        try writeDfAuto(&frame, out_path);
        std.debug.print("ztab df converted {s} ({d}x{d}) -> {s} in {d}ms\n", .{ in_path, frame.n_rows, frame.columns.items.len, out_path, nowMs() - t0 });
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
    // 2. Standard Tabular Pipeline (CSV/TSV/Parquet/Arrow/Feather/NPY/NPZ)
    // ========================================================================
    const is_clf = (opts.task == .classification);
    const tr_path = opts.train_csv;
    const te_path = opts.test_csv;

    // Unsupervised models
    switch (opts.model) {
        .pca, .kmeans, .dbscan => {
            const tp = tr_path orelse return error.MissingTrainCsv;
            var loaded = try loadTableAuto(allocator, tp, null, null, false, true);
            defer loaded.table.deinit();
            defer if (loaded.owned_map) |*m| m.deinit();
            const n_rows = loaded.table.n_rows;
            const nf = loaded.table.n_features;
            const t0 = nowMs();
            if (opts.model == .pca) {
                const k = @min(opts.n_components, @min(n_rows, nf));
                var pm = try ztab.unsupervised.fitPca(allocator, loaded.table.x, n_rows, nf, k);
                defer pm.deinit();
                const trans = try allocator.alloc(f64, n_rows * k);
                defer allocator.free(trans);
                pm.transform(loaded.table.x, n_rows, trans);
                std.debug.print("ztab pca ({d}x{d} -> {d}) in {d}ms  EVR=[", .{ n_rows, nf, k, nowMs() - t0 });
                for (pm.explained_variance_ratio, 0..) |r, i| {
                    if (i > 0) std.debug.print(", ", .{});
                    std.debug.print("{d:.4}", .{r});
                }
                std.debug.print("]\n", .{});
                if (opts.out_csv) |op| {
                    var buf: std.ArrayList(u8) = .empty;
                    defer buf.deinit(allocator);
                    for (0..k) |c| {
                        if (c > 0) try buf.append(allocator, ',');
                        try buf.print(allocator, "pc_{d}", .{c});
                    }
                    try buf.append(allocator, '\n');
                    for (0..n_rows) |r| {
                        for (0..k) |c| {
                            if (c > 0) try buf.append(allocator, ',');
                            try buf.print(allocator, "{d:.6}", .{trans[r * k + c]});
                        }
                        try buf.append(allocator, '\n');
                    }
                    var threaded: std.Io.Threaded = .init_single_threaded;
                    const io = threaded.io();
                    const file = try std.Io.Dir.cwd().createFile(io, op, .{});
                    defer file.close(io);
                    try file.writePositionalAll(io, buf.items, 0);
                }
            } else {
                const pool = try ztab.compute.Pool.create(if (opts.threads > 0) opts.threads else 8);
                defer pool.destroy();
                var labels: []i32 = undefined;
                if (opts.model == .kmeans) {
                    var km = try ztab.unsupervised.fitKMeans(allocator, loaded.table.x, n_rows, nf, opts.k, 10, 300, opts.seed, pool);
                    defer km.deinit();
                    labels = try allocator.dupe(i32, km.labels);
                    std.debug.print("ztab kmeans k={d} ({d}x{d}) inertia={d:.4} in {d}ms\n", .{ km.k, n_rows, nf, km.inertia, nowMs() - t0 });
                } else {
                    labels = try ztab.unsupervised.fitDbscan(allocator, loaded.table.x, n_rows, nf, opts.eps, opts.min_samples, pool);
                    var max_lbl: i32 = -1;
                    var noise: usize = 0;
                    for (labels) |l| {
                        if (l < 0) noise += 1 else if (l > max_lbl) max_lbl = l;
                    }
                    std.debug.print("ztab dbscan eps={d:.3} min_samples={d} ({d}x{d}) clusters={d} noise={d} in {d}ms\n", .{ opts.eps, opts.min_samples, n_rows, nf, if (max_lbl >= 0) max_lbl + 1 else 0, noise, nowMs() - t0 });
                }
                defer allocator.free(labels);
                if (opts.out_csv) |op| {
                    var buf: std.ArrayList(u8) = .empty;
                    defer buf.deinit(allocator);
                    try buf.appendSlice(allocator, "cluster\n");
                    for (labels) |l| try buf.print(allocator, "{d}\n", .{l});
                    var threaded: std.Io.Threaded = .init_single_threaded;
                    const io = threaded.io();
                    const file = try std.Io.Dir.cwd().createFile(io, op, .{});
                    defer file.close(io);
                    try file.writePositionalAll(io, buf.items, 0);
                }
            }
            return;
        },
        else => {},
    }

    // K-fold CV mode for classic ML
    if (opts.cv >= 2) {
        switch (opts.model) {
            .lgbm, .xgb, .catboost, .rf, .et, .ridge, .logreg, .lasso, .elasticnet, .nb, .knn, .svm, .mlp => {
                const tp = tr_path orelse return error.MissingTrainCsv;
                var loaded = try loadTableAuto(allocator, tp, null, opts.target_col, is_clf, true);
                defer loaded.table.deinit();
                defer if (loaded.owned_map) |*m| m.deinit();
                const y = loaded.table.y orelse return error.TargetColumnNotFound;
                const n = loaded.table.n_rows;
                const nf = loaded.table.n_features;
                const nc = if (is_clf) loaded.table.n_classes else 1;
                const pool = try ztab.compute.Pool.create(if (opts.threads > 0) opts.threads else 8);
                defer pool.destroy();
                const splits = if (is_clf)
                    try ztab.metrics.stratifiedKFold(allocator, y, nc, opts.cv, opts.seed)
                else
                    try ztab.metrics.kFold(allocator, n, opts.cv, opts.seed);
                defer ztab.metrics.freeSplits(allocator, splits);
                var oof: ?[]f32 = null;
                var out_dim: usize = 0;
                const t0 = nowMs();
                for (splits) |sp| {
                    const tr = try gatherRows(allocator, loaded.table.x, y, sp.train_idx, nf);
                    defer allocator.free(tr.x);
                    defer allocator.free(tr.y);
                    const te = try gatherRows(allocator, loaded.table.x, y, sp.val_idx, nf);
                    defer allocator.free(te.x);
                    defer allocator.free(te.y);
                    const res = try fitPredictClassic(allocator, opts, pool, tr.x, tr.y, sp.train_idx.len, te.x, sp.val_idx.len, nf, nc, is_clf);
                    defer allocator.free(res.preds);
                    if (oof == null) {
                        out_dim = res.out_dim;
                        oof = try allocator.alloc(f32, n * out_dim);
                    }
                    for (sp.val_idx, 0..) |orig_r, i| {
                        @memcpy(oof.?[orig_r * out_dim .. (orig_r + 1) * out_dim], res.preds[i * out_dim .. (i + 1) * out_dim]);
                    }
                }
                defer if (oof) |o| allocator.free(o);
                std.debug.print("ztab {s} {d}-fold CV on {d}x{d} in {d}ms\n", .{ @tagName(opts.model), opts.cv, n, nf, nowMs() - t0 });
                printMetrics(allocator, y, oof.?, n, out_dim, is_clf);
                return;
            },
            else => return error.CvNotSupportedForModel,
        }
    }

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
                var loaded_tr = try loadTableAuto(allocator, tp, null, opts.target_col, is_clf, true);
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
                var loaded_te = try loadTableAuto(allocator, tep, if (owned_map) |*m| m else null, opts.target_col, is_clf, false);
                defer loaded_te.table.deinit();
                const out_dim = booster.num_tree_per_iteration;
                const preds = try allocator.alloc(f32, loaded_te.table.n_rows * out_dim);
                const t0 = nowMs();
                booster.predict(pool.?, loaded_te.table.x, loaded_te.table.n_rows, loaded_te.table.n_features, preds, false);
                std.debug.print("ztab lgbm predicted {d} rows in {d}ms\n", .{ loaded_te.table.n_rows, nowMs() - t0 });
                if (loaded_te.table.y) |yt| printMetrics(allocator, yt, preds, loaded_te.table.n_rows, out_dim, is_clf);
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
                var loaded_tr = try loadTableAuto(allocator, tp, null, opts.target_col, is_clf, true);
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
                var loaded_te = try loadTableAuto(allocator, tep, if (owned_map) |*m| m else null, opts.target_col, is_clf, false);
                defer loaded_te.table.deinit();
                const out_dim = model.numOutputs();
                const p64 = try allocator.alloc(f64, loaded_te.table.n_rows * out_dim);
                const t0 = nowMs();
                model.predictPool(pool, loaded_te.table.x, loaded_te.table.n_rows, p64);
                const preds = try f64ToF32(allocator, p64);
                std.debug.print("ztab xgb predicted {d} rows in {d}ms\n", .{ loaded_te.table.n_rows, nowMs() - t0 });
                if (loaded_te.table.y) |yt| printMetrics(allocator, yt, preds, loaded_te.table.n_rows, out_dim, is_clf);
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
                var loaded_tr = try loadTableAuto(allocator, tp, null, opts.target_col, is_clf, true);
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
                var loaded_te = try loadTableAuto(allocator, tep, if (owned_map) |*m| m else null, opts.target_col, is_clf, false);
                defer loaded_te.table.deinit();
                const out_dim = model.numOutputs();
                const p64 = try allocator.alloc(f64, loaded_te.table.n_rows * out_dim);
                const t0 = nowMs();
                model.predict(loaded_te.table.x, loaded_te.table.n_rows, p64);
                const preds = try f64ToF32(allocator, p64);
                std.debug.print("ztab catboost predicted {d} rows in {d}ms\n", .{ loaded_te.table.n_rows, nowMs() - t0 });
                if (loaded_te.table.y) |yt| printMetrics(allocator, yt, preds, loaded_te.table.n_rows, out_dim, is_clf);
                if (opts.out_csv) |op| try writePredictionsCsv(allocator, op, preds, loaded_te.table.n_rows, out_dim, is_clf);
            }
            return;
        },
        .rf, .et, .ridge, .logreg, .lasso, .elasticnet, .nb, .knn, .svm, .mlp => {
            const tp = tr_path orelse return error.MissingTrainCsv;
            const tep = te_path orelse return error.MissingTestCsv;
            var loaded_tr = try loadTableAuto(allocator, tp, null, opts.target_col, is_clf, true);
            defer loaded_tr.table.deinit();
            defer if (loaded_tr.owned_map) |*m| m.deinit();
            var loaded_te = try loadTableAuto(allocator, tep, if (loaded_tr.owned_map) |*m| m else null, opts.target_col, is_clf, false);
            defer loaded_te.table.deinit();

            const y_tr = loaded_tr.table.y orelse return error.TargetColumnNotFound;
            const n_tr = loaded_tr.table.n_rows;
            const n_te = loaded_te.table.n_rows;
            const nf = loaded_tr.table.n_features;
            const nc = if (is_clf) loaded_tr.table.n_classes else 1;
            const pool = try ztab.compute.Pool.create(if (opts.threads > 0) opts.threads else 8);
            defer pool.destroy();
            const t0 = nowMs();
            const res = try fitPredictClassic(allocator, opts, pool, loaded_tr.table.x, y_tr, n_tr, loaded_te.table.x, n_te, nf, nc, is_clf);
            defer allocator.free(res.preds);
            std.debug.print("ztab {s} fit+predict ({d} train, {d} test, {d} feat) in {d}ms\n", .{ @tagName(opts.model), n_tr, n_te, nf, nowMs() - t0 });
            if (loaded_te.table.y) |yt| printMetrics(allocator, yt, res.preds, n_te, res.out_dim, is_clf);
            if (opts.out_csv) |op| try writePredictionsCsv(allocator, op, res.preds, n_te, res.out_dim, is_clf);
            return;
        },
        else => {},
    }

    // Foundation models with 1x load + optional feature-permutation ensemble
    const tp = tr_path orelse return error.MissingTrainCsv;
    const tep = te_path orelse return error.MissingTestCsv;
    var loaded_tr = try loadTableAuto(allocator, tp, null, opts.target_col, is_clf, true);
    defer loaded_tr.table.deinit();
    defer if (loaded_tr.owned_map) |*m| m.deinit();
    const y_tr = loaded_tr.table.y orelse return error.TargetColumnNotFound;

    var loaded_te = try loadTableAuto(allocator, tep, if (loaded_tr.owned_map) |*m| m else null, opts.target_col, is_clf, false);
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

    if (loaded_te.table.y) |yt| printMetrics(allocator, yt, ens_acc, n_te, out_dim, is_clf);
    if (opts.out_csv) |op| try writePredictionsCsv(allocator, op, ens_acc, n_te, out_dim, is_clf);
}
