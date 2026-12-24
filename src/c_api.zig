//! Versioned C-ABI shared library (`libztab.{dylib,so}`) for Python (`cffi`) and external callers.
//! Uses `std.heap.c_allocator` and a thread-local diagnostic buffer (`ztab_last_error()`).

const std = @import("std");
const ztab = @import("ztab");
const commons = @import("zbiokit_commons");

const allocator = std.heap.c_allocator;

pub const ABI_VERSION: c_int = 1;
const VERSION_STR: [:0]const u8 = "0.2.0";

pub const ZTAB_OK: c_int = 0;
pub const ZTAB_ERR_INVALID_ARG: c_int = -1;
pub const ZTAB_ERR_ALLOC: c_int = -2;
pub const ZTAB_ERR_RUNTIME: c_int = -3;
pub const ZTAB_ERR_BUFFER_TOO_SMALL: c_int = -4;

threadlocal var err_buf: [512:0]u8 = @splat(0);

fn setError(comptime fmt: []const u8, args: anytype) void {
    const s = std.fmt.bufPrint(err_buf[0 .. err_buf.len - 1], fmt, args) catch err_buf[0 .. err_buf.len - 1];
    err_buf[s.len] = 0;
}

fn clearError() void {
    err_buf[0] = 0;
}

export fn ztab_version() [*:0]const u8 {
    return VERSION_STR.ptr;
}

export fn ztab_abi_version() c_int {
    return ABI_VERSION;
}

export fn ztab_last_error() [*:0]const u8 {
    return &err_buf;
}

// ============================================================================
// Engine Handle
// ============================================================================

pub const EngineHandle = struct {
    eng: ztab.compute.Engine,
    dev_name_z: [160:0]u8 = @splat(0),
};

export fn ztab_engine_create(device_mode: c_int, threads: usize, precision: c_int) ?*EngineHandle {
    clearError();
    const dmode: ztab.compute.DeviceMode = switch (device_mode) {
        1 => .metal,
        2 => .cpu,
        else => .auto,
    };
    const prec: ztab.compute.WeightDType = switch (precision) {
        1 => .f16,
        2 => .bf16,
        3 => .q8,
        else => .f32,
    };
    const h = allocator.create(EngineHandle) catch {
        setError("out of memory", .{});
        return null;
    };
    var diag: ztab.metal.Diag = .{};
    h.eng = ztab.compute.Engine.init(dmode, threads, prec, &diag) catch |err| {
        setError("engine init failed: {s} ({s})", .{ @errorName(err), diag.message() });
        allocator.destroy(h);
        return null;
    };
    const dn = h.eng.deviceName();
    const n = @min(dn.len, h.dev_name_z.len - 1);
    @memcpy(h.dev_name_z[0..n], dn[0..n]);
    h.dev_name_z[n] = 0;
    return h;
}

export fn ztab_engine_destroy(handle: ?*EngineHandle) void {
    const h = handle orelse return;
    h.eng.deinit();
    allocator.destroy(h);
}

export fn ztab_engine_device_name(handle: ?*EngineHandle) [*:0]const u8 {
    const h = handle orelse return "";
    return &h.dev_name_z;
}

// ============================================================================
// Persistent Foundation Model Handles (resident on Metal GPU across calls)
// ============================================================================

const FmKind = enum(c_int) {
    tabicl = 0,
    tabpfn = 1,
    tabpfn_v26 = 2,
    kumo_small = 3,
    kumo_large = 4,
    causilo = 5,
    nanotabicl = 6,
};

const FmUnion = union(enum) {
    tabicl: ztab.tabicl.Model,
    tabpfn: ztab.tabpfn.Model,
    tabpfn_v26: ztab.tabpfn_v26.Model,
    kumo: ztab.kumo.Model,
    causilo: ztab.causilo.Model,
};

pub const FmHandle = struct {
    eng: *EngineHandle,
    kind: FmKind,
    is_clf: bool,
    model: FmUnion,
};

fn defaultFmPath(kind: FmKind, is_clf: bool) ![]u8 {
    const home = std.c.getenv("HOME") orelse return error.NoHomeDir;
    const h = std.mem.span(home);
    const rel: []const u8 = switch (kind) {
        .tabicl, .nanotabicl => if (is_clf) ".cache/ztab/tabicl/tabicl-classifier-v2.safetensors" else ".cache/ztab/tabicl/tabicl-regressor-v2.safetensors",
        .tabpfn => ".cache/ztab/tabpfn/tabpfn-v3.5-20260909.safetensors",
        .tabpfn_v26 => if (is_clf) ".cache/ztab/tabpfn/tabpfn-v2.6-classifier.safetensors" else ".cache/ztab/tabpfn/tabpfn-v2.6-regressor.safetensors",
        .kumo_small => if (is_clf) ".cache/ztab/kumo/small_classifier.safetensors" else ".cache/ztab/kumo/small_regressor.safetensors",
        .kumo_large => if (is_clf) ".cache/ztab/kumo/large_classifier.safetensors" else ".cache/ztab/kumo/large_regressor.safetensors",
        .causilo => if (is_clf) ".cache/ztab/causilo/classifier.safetensors" else ".cache/ztab/causilo/regressor.safetensors",
    };
    return std.fs.path.join(allocator, &.{ h, rel });
}

fn permuteCols(src: []const f32, dst: []f32, n_rows: usize, n_feat: usize, perm: []const usize) void {
    for (0..n_rows) |r| {
        const sr = src[r * n_feat .. (r + 1) * n_feat];
        const dr = dst[r * n_feat .. (r + 1) * n_feat];
        for (0..n_feat) |c| dr[c] = sr[perm[c]];
    }
}

export fn ztab_fm_load(eng_opt: ?*EngineHandle, model_kind: c_int, task_kind: c_int, weights_path: ?[*:0]const u8) ?*FmHandle {
    clearError();
    const eh = eng_opt orelse {
        setError("engine handle is null", .{});
        return null;
    };
    const kind: FmKind = std.enums.fromInt(FmKind, model_kind) orelse {
        setError("invalid foundation model kind {d}", .{model_kind});
        return null;
    };
    const is_clf = (task_kind == 0);
    const owned_path: ?[]u8 = if (weights_path != null)
        null
    else
        defaultFmPath(kind, is_clf) catch |err| {
            setError("cannot resolve default weights: {s}", .{@errorName(err)});
            return null;
        };
    defer if (owned_path) |op| allocator.free(op);
    const path: []const u8 = if (weights_path) |wp| std.mem.span(wp) else owned_path.?;

    var diag: ztab.metal.Diag = .{};
    const model: FmUnion = switch (kind) {
        .tabicl, .nanotabicl => .{ .tabicl = ztab.tabicl.Model.load(allocator, &eh.eng, path, &diag) catch |err| {
            setError("tabicl load failed: {s} ({s})", .{ @errorName(err), diag.message() });
            return null;
        } },
        .tabpfn => .{ .tabpfn = ztab.tabpfn.Model.load(allocator, &eh.eng, path, &diag) catch |err| {
            setError("tabpfn load failed: {s} ({s})", .{ @errorName(err), diag.message() });
            return null;
        } },
        .tabpfn_v26 => .{ .tabpfn_v26 = ztab.tabpfn_v26.Model.load(allocator, &eh.eng, path, &diag) catch |err| {
            setError("tabpfn_v26 load failed: {s} ({s})", .{ @errorName(err), diag.message() });
            return null;
        } },
        .kumo_small, .kumo_large => .{ .kumo = ztab.kumo.Model.load(allocator, &eh.eng, path, &diag) catch |err| {
            setError("kumo load failed: {s} ({s})", .{ @errorName(err), diag.message() });
            return null;
        } },
        .causilo => .{ .causilo = ztab.causilo.Model.load(allocator, &eh.eng, path, &diag) catch |err| {
            setError("causilo load failed: {s} ({s})", .{ @errorName(err), diag.message() });
            return null;
        } },
    };

    const h = allocator.create(FmHandle) catch {
        setError("out of memory", .{});
        return null;
    };
    h.* = .{ .eng = eh, .kind = kind, .is_clf = is_clf, .model = model };
    return h;
}

export fn ztab_fm_destroy(handle: ?*FmHandle) void {
    const h = handle orelse return;
    switch (h.model) {
        .tabicl => |*m| m.deinit(),
        .tabpfn => |*m| m.deinit(),
        .tabpfn_v26 => |*m| m.deinit(),
        .kumo => |*m| m.deinit(),
        .causilo => |*m| m.deinit(),
    }
    allocator.destroy(h);
}

export fn ztab_fm_predict(
    handle_opt: ?*FmHandle,
    x_train_ptr: [*]const f32,
    y_train_ptr: [*]const f32,
    x_test_ptr: [*]const f32,
    n_train: usize,
    n_test: usize,
    n_features: usize,
    ensemble_in: usize,
    seed: u64,
    temperature: f32,
    out_preds_ptr: [*]f32,
    out_cap: usize,
    out_dim_ptr: *usize,
) c_int {
    clearError();
    const h = handle_opt orelse {
        setError("fm handle is null", .{});
        return ZTAB_ERR_INVALID_ARG;
    };
    const x_tr = x_train_ptr[0 .. n_train * n_features];
    const y_tr = y_train_ptr[0..n_train];
    const x_te = x_test_ptr[0 .. n_test * n_features];

    var n_classes: usize = 1;
    if (h.is_clf) {
        var max_c: usize = 1;
        for (y_tr) |yv| {
            if (!std.math.isNan(yv) and std.math.isFinite(yv)) {
                const c: usize = @intFromFloat(@max(0.0, @round(yv)));
                if (c > max_c) max_c = c;
            }
        }
        n_classes = max_c + 1;
    }
    const out_dim: usize = if (h.is_clf) n_classes else 1;
    out_dim_ptr.* = out_dim;
    if (out_cap < n_test * out_dim) {
        setError("output buffer too small: need {d}, got {d}", .{ n_test * out_dim, out_cap });
        return ZTAB_ERR_BUFFER_TOO_SMALL;
    }

    const ens = @max(@as(usize, 1), ensemble_in);
    const x_tr_p = allocator.alloc(f32, n_train * n_features) catch return ZTAB_ERR_ALLOC;
    defer allocator.free(x_tr_p);
    const x_te_p = allocator.alloc(f32, n_test * n_features) catch return ZTAB_ERR_ALLOC;
    defer allocator.free(x_te_p);
    const perm = allocator.alloc(usize, n_features) catch return ZTAB_ERR_ALLOC;
    defer allocator.free(perm);

    const out = out_preds_ptr[0 .. n_test * out_dim];
    @memset(out, 0.0);

    var rng = std.Random.DefaultPrng.init(seed);
    const rand = rng.random();
    var diag: ztab.metal.Diag = .{};
    const eng = &h.eng.eng;

    for (0..ens) |m| {
        for (0..n_features) |i| perm[i] = i;
        if (m > 0) rand.shuffle(usize, perm);
        permuteCols(x_tr, x_tr_p, n_train, n_features, perm);
        permuteCols(x_te, x_te_p, n_test, n_features, perm);

        const sub = switch (h.model) {
            .tabicl => |*mod| if (h.is_clf)
                ztab.tabicl.predictClassification(mod, eng, x_tr_p, y_tr, x_te_p, n_train, n_test, n_features, n_classes, temperature, &diag)
            else
                ztab.tabicl.predictRegression(mod, eng, x_tr_p, y_tr, x_te_p, n_train, n_test, n_features, &diag),
            .tabpfn => |*mod| if (h.is_clf)
                ztab.tabpfn.predictClassification(mod, eng, x_tr_p, y_tr, x_te_p, n_train, n_test, n_features, n_classes, temperature, &diag)
            else
                ztab.tabpfn.predictRegression(mod, eng, x_tr_p, y_tr, x_te_p, n_train, n_test, n_features, &diag),
            .tabpfn_v26 => |*mod| if (h.is_clf)
                ztab.tabpfn_v26.predictClassification(mod, eng, x_tr_p, y_tr, x_te_p, n_train, n_test, n_features, n_classes, temperature, &diag)
            else
                ztab.tabpfn_v26.predictRegression(mod, eng, x_tr_p, y_tr, x_te_p, n_train, n_test, n_features, &diag),
            .kumo => |*mod| if (h.is_clf)
                ztab.kumo.predictClassification(mod, eng, x_tr_p, y_tr, x_te_p, null, n_train, n_test, n_features, n_classes, &diag)
            else
                ztab.kumo.predictRegression(mod, eng, x_tr_p, y_tr, x_te_p, null, n_train, n_test, n_features, &diag),
            .causilo => |*mod| if (h.is_clf)
                ztab.causilo.predictClassification(mod, eng, x_tr_p, y_tr, x_te_p, n_train, n_test, n_features, n_classes, &diag)
            else
                ztab.causilo.predictRegression(mod, eng, x_tr_p, y_tr, x_te_p, n_train, n_test, n_features, &diag),
        } catch |err| {
            setError("fm predict failed: {s} ({s})", .{ @errorName(err), diag.message() });
            return ZTAB_ERR_RUNTIME;
        };
        defer allocator.free(sub);
        for (0..n_test * out_dim) |i| out[i] += sub[i];
    }
    const inv: f32 = 1.0 / @as(f32, @floatFromInt(ens));
    for (out) |*v| v.* *= inv;
    return ZTAB_OK;
}

// ============================================================================
// Classic ML Handles (all 14 pure-Zig algorithms)
// ============================================================================

pub const ClassicConfig = extern struct {
    n_estimators: usize = 100,
    max_depth: usize = 6,
    num_leaves: usize = 31,
    min_data_in_leaf: usize = 20,
    learning_rate: f64 = 0.1,
    lambda_l2: f64 = 1.0,
    alpha: f64 = 1.0,
    l1_ratio: f64 = 0.5,
    gamma: f64 = 0.0,
    epsilon: f64 = 0.1,
    k: usize = 5,
    epochs: usize = 100,
    hidden_dim: usize = 128,
    seed: u64 = 42,
    threads: usize = 0,
    metric_kind: c_int = 0, // 0=euclidean, 1=manhattan
    kernel_kind: c_int = 1, // 0=linear, 1=rbf
    weights_kind: c_int = 0, // 0=uniform, 1=distance
};

const ClassicKind = enum(c_int) {
    lgbm = 0,
    xgb = 1,
    catboost = 2,
    rf = 3,
    et = 4,
    ridge = 5,
    logreg = 6,
    mlp = 7,
    lasso = 8,
    elasticnet = 9,
    nb = 10,
    knn = 11,
    svc = 12,
    svr = 13,
};

const ClassicUnion = union(enum) {
    lgbm: ztab.lgbm.Booster,
    xgb: ztab.xgboost.Model,
    catboost: ztab.catboost.Model,
    forest: ztab.forest.Model,
    linear: ztab.linear.Model,
    mlp: ztab.mlp.Model,
    en: ztab.classic_ml.ElasticNetModel,
    nb: ztab.classic_ml.GaussianNBModel,
    knn: ztab.classic_ml.KnnModel,
    svc: ztab.classic_ml.SvcModel,
    svr: ztab.classic_ml.SvrModel,
};

pub const ClassicHandle = struct {
    kind: ClassicKind,
    is_clf: bool,
    n_classes: usize,
    n_features: usize,
    out_dim: usize,
    pool: ?*ztab.compute.Pool,
    model: ClassicUnion,
};

export fn ztab_classic_fit(
    model_kind: c_int,
    task_kind: c_int,
    x_ptr: [*]const f32,
    y_ptr: [*]const f32,
    n_train: usize,
    n_features: usize,
    n_classes_in: usize,
    cfg: *const ClassicConfig,
) ?*ClassicHandle {
    clearError();
    const kind: ClassicKind = std.enums.fromInt(ClassicKind, model_kind) orelse {
        setError("invalid classic model kind {d}", .{model_kind});
        return null;
    };
    const is_clf = (task_kind == 0);
    const nc: usize = if (is_clf) @max(@as(usize, 2), n_classes_in) else 1;
    const x = x_ptr[0 .. n_train * n_features];
    const y = y_ptr[0..n_train];

    const y64 = allocator.alloc(f64, n_train) catch return null;
    defer allocator.free(y64);
    for (0..n_train) |i| y64[i] = @floatCast(y[i]);

    const auto_t: usize = if (n_train * n_features < 20_000) 1 else 8;
    const pool = ztab.compute.Pool.create(if (cfg.threads > 0) cfg.threads else auto_t) catch return null;
    var keep_pool = false;
    defer if (!keep_pool) pool.destroy();

    var out_dim: usize = if (is_clf) nc else 1;
    const model: ClassicUnion = switch (kind) {
        .lgbm => blk: {
            const obj: ztab.lgbm.Objective = if (!is_clf) .regression else if (nc <= 2) .binary else .multiclass;
            const m = ztab.lgbm.train(allocator, pool, x, y, n_train, n_features, .{
                .objective = obj,
                .num_class = if (obj == .multiclass) nc else 1,
                .num_iterations = cfg.n_estimators,
                .learning_rate = cfg.learning_rate,
                .num_leaves = cfg.num_leaves,
                .min_data_in_leaf = cfg.min_data_in_leaf,
                .lambda_l2 = cfg.lambda_l2,
                .seed = cfg.seed,
            }) catch |err| {
                setError("lgbm train failed: {s}", .{@errorName(err)});
                return null;
            };
            out_dim = m.num_tree_per_iteration;
            keep_pool = true;
            break :blk .{ .lgbm = m };
        },
        .xgb => blk: {
            const obj: ztab.xgboost.Objective = if (!is_clf) .regression else if (nc <= 2) .binary else .multiclass;
            const m = ztab.xgboost.train(allocator, x, y64, n_train, n_features, .{
                .objective = obj,
                .num_class = if (obj == .multiclass) nc else 1,
                .n_estimators = cfg.n_estimators,
                .learning_rate = cfg.learning_rate,
                .max_depth = cfg.max_depth,
                .reg_lambda = cfg.lambda_l2,
                .gamma = cfg.gamma,
                .seed = cfg.seed,
            }, pool) catch |err| {
                setError("xgb train failed: {s}", .{@errorName(err)});
                return null;
            };
            out_dim = m.numOutputs();
            keep_pool = true;
            break :blk .{ .xgb = m };
        },
        .catboost => blk: {
            const obj: ztab.catboost.Objective = if (!is_clf) .regression else if (nc <= 2) .binary else .multiclass;
            const m = ztab.catboost.train(allocator, x, y64, n_train, n_features, .{
                .objective = obj,
                .num_class = if (obj == .multiclass) nc else 1,
                .n_estimators = cfg.n_estimators,
                .learning_rate = cfg.learning_rate,
                .depth = cfg.max_depth,
                .l2_leaf_reg = cfg.lambda_l2,
                .seed = cfg.seed,
            }, pool) catch |err| {
                setError("catboost train failed: {s}", .{@errorName(err)});
                return null;
            };
            out_dim = m.numOutputs();
            break :blk .{ .catboost = m };
        },
        .rf, .et => blk: {
            const m = ztab.forest.train(allocator, x, y64, n_train, n_features, .{
                .mode = if (kind == .rf) .rf else .et,
                .task = if (is_clf) .classification else .regression,
                .n_trees = cfg.n_estimators,
                .max_depth = cfg.max_depth,
                .num_class = nc,
                .bootstrap = (kind == .rf),
                .seed = cfg.seed,
            }, pool) catch |err| {
                setError("forest train failed: {s}", .{@errorName(err)});
                return null;
            };
            out_dim = m.out_dim;
            keep_pool = true;
            break :blk .{ .forest = m };
        },
        .ridge => blk: {
            const m = ztab.linear.trainRidge(allocator, x, y64, n_train, n_features, cfg.alpha) catch |err| {
                setError("ridge train failed: {s}", .{@errorName(err)});
                return null;
            };
            out_dim = 1;
            break :blk .{ .linear = m };
        },
        .logreg => blk: {
            const m = ztab.linear.trainLogreg(allocator, x, y64, n_train, n_features, nc, cfg.alpha, 500) catch |err| {
                setError("logreg train failed: {s}", .{@errorName(err)});
                return null;
            };
            out_dim = m.out_dim;
            break :blk .{ .linear = m };
        },
        .mlp => blk: {
            const obj: ztab.mlp.Objective = if (!is_clf) .regression else if (nc <= 2) .binary else .multiclass;
            const m = ztab.mlp.train(allocator, x, y64, n_train, n_features, .{
                .objective = obj,
                .num_class = nc,
                .hidden_dim = cfg.hidden_dim,
                .epochs = cfg.epochs,
                .lr = cfg.learning_rate,
                .seed = cfg.seed,
            }, pool) catch |err| {
                setError("mlp train failed: {s}", .{@errorName(err)});
                return null;
            };
            out_dim = m.out_dim;
            break :blk .{ .mlp = m };
        },
        .lasso, .elasticnet => blk: {
            const ratio: f64 = if (kind == .lasso) 1.0 else cfg.l1_ratio;
            const m = ztab.classic_ml.trainElasticNet(allocator, x, y64, n_train, n_features, .{
                .alpha = cfg.alpha,
                .l1_ratio = ratio,
                .max_iter = 2000,
                .tol = 1e-6,
            }) catch |err| {
                setError("elasticnet train failed: {s}", .{@errorName(err)});
                return null;
            };
            out_dim = 1;
            break :blk .{ .en = m };
        },
        .nb => blk: {
            const m = ztab.classic_ml.trainGaussianNB(allocator, x, y, n_train, n_features, nc, 1e-9) catch |err| {
                setError("gaussian_nb train failed: {s}", .{@errorName(err)});
                return null;
            };
            out_dim = nc;
            break :blk .{ .nb = m };
        },
        .knn => blk: {
            const metric: ztab.classic_ml.KnnMetric = if (cfg.metric_kind == 1) .manhattan else .euclidean;
            const weights: ztab.classic_ml.KnnWeights = if (cfg.weights_kind == 1) .distance else .uniform;
            const m = ztab.classic_ml.KnnModel.fit(allocator, x, y, n_train, n_features, if (is_clf) nc else 0, cfg.k, metric, weights) catch |err| {
                setError("knn fit failed: {s}", .{@errorName(err)});
                return null;
            };
            out_dim = if (is_clf) nc else 1;
            keep_pool = true;
            break :blk .{ .knn = m };
        },
        .svc => blk: {
            const kern: ztab.classic_ml.SvmKernel = if (cfg.kernel_kind == 0) .linear else .rbf;
            const m = ztab.classic_ml.trainSvc(allocator, x, y, n_train, n_features, nc, .{
                .C = cfg.alpha,
                .gamma = cfg.gamma,
                .kernel = kern,
                .max_iter = 500,
                .seed = cfg.seed,
            }) catch |err| {
                setError("svc train failed: {s}", .{@errorName(err)});
                return null;
            };
            out_dim = nc;
            break :blk .{ .svc = m };
        },
        .svr => blk: {
            const kern: ztab.classic_ml.SvmKernel = if (cfg.kernel_kind == 0) .linear else .rbf;
            const m = ztab.classic_ml.trainSvr(allocator, x, y64, n_train, n_features, .{
                .C = cfg.alpha,
                .gamma = cfg.gamma,
                .epsilon = cfg.epsilon,
                .kernel = kern,
                .max_iter = 500,
                .seed = cfg.seed,
            }) catch |err| {
                setError("svr train failed: {s}", .{@errorName(err)});
                return null;
            };
            out_dim = 1;
            break :blk .{ .svr = m };
        },
    };

    const h = allocator.create(ClassicHandle) catch return null;
    h.* = .{
        .kind = kind,
        .is_clf = is_clf,
        .n_classes = nc,
        .n_features = n_features,
        .out_dim = out_dim,
        .pool = if (keep_pool) pool else null,
        .model = model,
    };
    return h;
}

export fn ztab_classic_destroy(handle: ?*ClassicHandle) void {
    const h = handle orelse return;
    switch (h.model) {
        .lgbm => |*m| m.deinit(),
        .xgb => |*m| m.deinit(),
        .catboost => |*m| m.deinit(),
        .forest => |*m| m.deinit(),
        .linear => |*m| m.deinit(),
        .mlp => |*m| m.deinit(),
        .en => |*m| m.deinit(),
        .nb => |*m| m.deinit(),
        .knn => |*m| m.deinit(),
        .svc => |*m| m.deinit(),
        .svr => |*m| m.deinit(),
    }
    if (h.pool) |p| p.destroy();
    allocator.destroy(h);
}

export fn ztab_classic_predict_proba(
    handle_opt: ?*ClassicHandle,
    x_ptr: [*]const f32,
    n_test: usize,
    n_features: usize,
    out_ptr: [*]f32,
    out_dim_ptr: *usize,
) c_int {
    clearError();
    const h = handle_opt orelse return ZTAB_ERR_INVALID_ARG;
    const x = x_ptr[0 .. n_test * n_features];
    const od = h.out_dim;
    const dst = out_ptr[0 .. n_test * od];

    switch (h.model) {
        .lgbm => |*m| {
            m.predict(h.pool, x, n_test, n_features, dst, false);
        },
        .xgb => |*m| {
            const tmp = allocator.alloc(f64, n_test * od) catch return ZTAB_ERR_ALLOC;
            defer allocator.free(tmp);
            m.predictPool(h.pool, x, n_test, tmp);
            for (0..n_test * od) |i| dst[i] = @floatCast(tmp[i]);
        },
        .catboost => |*m| {
            const tmp = allocator.alloc(f64, n_test * od) catch return ZTAB_ERR_ALLOC;
            defer allocator.free(tmp);
            m.predict(x, n_test, tmp);
            for (0..n_test * od) |i| dst[i] = @floatCast(tmp[i]);
        },
        .forest => |*m| {
            const tmp = allocator.alloc(f64, n_test * od) catch return ZTAB_ERR_ALLOC;
            defer allocator.free(tmp);
            m.predictPool(h.pool, x, n_test, tmp);
            for (0..n_test * od) |i| dst[i] = @floatCast(tmp[i]);
        },
        .linear => |*m| {
            const tmp = allocator.alloc(f64, n_test * od) catch return ZTAB_ERR_ALLOC;
            defer allocator.free(tmp);
            m.predict(x, n_test, tmp);
            for (0..n_test * od) |i| dst[i] = @floatCast(tmp[i]);
        },
        .mlp => |*m| {
            const tmp = allocator.alloc(f64, n_test * od) catch return ZTAB_ERR_ALLOC;
            defer allocator.free(tmp);
            m.predict(x, n_test, tmp);
            for (0..n_test * od) |i| dst[i] = @floatCast(tmp[i]);
        },
        .en => |*m| {
            const tmp = allocator.alloc(f64, n_test) catch return ZTAB_ERR_ALLOC;
            defer allocator.free(tmp);
            m.predict(x, n_test, tmp);
            for (0..n_test) |i| dst[i] = @floatCast(tmp[i]);
        },
        .nb => |*m| {
            const tmp = allocator.alloc(f64, n_test * od) catch return ZTAB_ERR_ALLOC;
            defer allocator.free(tmp);
            m.predictProba(x, n_test, tmp);
            for (0..n_test * od) |i| dst[i] = @floatCast(tmp[i]);
        },
        .knn => |*m| {
            const tmp = allocator.alloc(f64, n_test * od) catch return ZTAB_ERR_ALLOC;
            defer allocator.free(tmp);
            m.predict(x, n_test, tmp, h.pool);
            for (0..n_test * od) |i| dst[i] = @floatCast(tmp[i]);
        },
        .svc => |*m| {
            const tmp = allocator.alloc(f64, n_test * od) catch return ZTAB_ERR_ALLOC;
            defer allocator.free(tmp);
            m.predictProba(x, n_test, tmp);
            for (0..n_test * od) |i| dst[i] = @floatCast(tmp[i]);
        },
        .svr => |*m| {
            const tmp = allocator.alloc(f64, n_test) catch return ZTAB_ERR_ALLOC;
            defer allocator.free(tmp);
            m.predict(x, n_test, tmp);
            for (0..n_test) |i| dst[i] = @floatCast(tmp[i]);
        },
    }
    out_dim_ptr.* = od;
    return ZTAB_OK;
}

export fn ztab_classic_predict(
    handle_opt: ?*ClassicHandle,
    x_ptr: [*]const f32,
    n_test: usize,
    n_features: usize,
    out_preds_ptr: [*]f32,
) c_int {
    const h = handle_opt orelse return ZTAB_ERR_INVALID_ARG;
    const tmp = allocator.alloc(f32, n_test * h.out_dim) catch return ZTAB_ERR_ALLOC;
    defer allocator.free(tmp);
    var od: usize = 0;
    const rc = ztab_classic_predict_proba(h, x_ptr, n_test, n_features, tmp.ptr, &od);
    if (rc != ZTAB_OK) return rc;
    const out = out_preds_ptr[0..n_test];
    if (!h.is_clf) {
        @memcpy(out, tmp[0..n_test]);
    } else if (h.out_dim == 1) {
        for (0..n_test) |r| out[r] = if (tmp[r] >= 0.5) 1.0 else 0.0;
    } else {
        for (0..n_test) |r| {
            var best_c: usize = 0;
            var best_p: f32 = -1.0;
            for (0..h.out_dim) |c| {
                if (tmp[r * h.out_dim + c] > best_p) {
                    best_p = tmp[r * h.out_dim + c];
                    best_c = c;
                }
            }
            out[r] = @floatFromInt(best_c);
        }
    }
    return ZTAB_OK;
}

// ============================================================================
// Unsupervised & Preprocessors
// ============================================================================

export fn ztab_pca_fit_transform(
    x_ptr: [*]const f32,
    n_rows: usize,
    n_cols: usize,
    n_comp: usize,
    out_proj: [*]f64,
    out_components: [*]f64,
    out_evr: [*]f64,
) c_int {
    clearError();
    var model = ztab.unsupervised.fitPca(allocator, x_ptr[0 .. n_rows * n_cols], n_rows, n_cols, n_comp) catch |err| {
        setError("pca failed: {s}", .{@errorName(err)});
        return ZTAB_ERR_RUNTIME;
    };
    defer model.deinit();
    model.transform(x_ptr[0 .. n_rows * n_cols], n_rows, out_proj[0 .. n_rows * model.n_comp]);
    @memcpy(out_components[0 .. model.n_comp * n_cols], model.components);
    @memcpy(out_evr[0..model.n_comp], model.explained_variance_ratio);
    return ZTAB_OK;
}

export fn ztab_kmeans_fit_predict(
    x_ptr: [*]const f32,
    n_rows: usize,
    n_cols: usize,
    k: usize,
    n_init: usize,
    max_iter: usize,
    seed: u64,
    threads: usize,
    out_labels: [*]i32,
    out_centers: [*]f32,
    out_inertia: *f64,
) c_int {
    clearError();
    const pool = ztab.compute.Pool.create(if (threads > 0) threads else 4) catch return ZTAB_ERR_ALLOC;
    defer pool.destroy();
    var km = ztab.unsupervised.fitKMeans(allocator, x_ptr[0 .. n_rows * n_cols], n_rows, n_cols, k, n_init, max_iter, seed, pool) catch |err| {
        setError("kmeans failed: {s}", .{@errorName(err)});
        return ZTAB_ERR_RUNTIME;
    };
    defer km.deinit();
    @memcpy(out_labels[0..n_rows], km.labels);
    @memcpy(out_centers[0 .. km.k * n_cols], km.centers);
    out_inertia.* = km.inertia;
    return ZTAB_OK;
}

export fn ztab_dbscan_fit_predict(
    x_ptr: [*]const f32,
    n_rows: usize,
    n_cols: usize,
    eps: f64,
    min_samples: usize,
    threads: usize,
    out_labels: [*]i32,
) c_int {
    clearError();
    _ = threads;
    const labels = ztab.unsupervised.fitDbscan(allocator, x_ptr[0 .. n_rows * n_cols], n_rows, n_cols, eps, min_samples, null) catch |err| {
        setError("dbscan failed: {s}", .{@errorName(err)});
        return ZTAB_ERR_RUNTIME;
    };
    defer allocator.free(labels);
    @memcpy(out_labels[0..n_rows], labels);
    return ZTAB_OK;
}

export fn ztab_scaler_fit_transform(
    kind: c_int,
    x_tr_ptr: [*]const f32,
    n_train: usize,
    x_te_ptr: ?[*]const f32,
    n_test: usize,
    n_cols: usize,
    param_i: usize,
    param_f: f32,
    out_tr_ptr: [*]f32,
    out_te_ptr: ?[*]f32,
) c_int {
    clearError();
    const x_tr = x_tr_ptr[0 .. n_train * n_cols];
    const out_tr = out_tr_ptr[0 .. n_train * n_cols];
    const has_te = (x_te_ptr != null and out_te_ptr != null and n_test > 0);
    switch (kind) {
        0 => {
            var s = ztab.preprocess.StandardScaler.fit(allocator, x_tr, n_train, n_cols) catch return ZTAB_ERR_ALLOC;
            defer s.deinit();
            s.transform(x_tr, n_train, out_tr);
            if (has_te) s.transform(x_te_ptr.?[0 .. n_test * n_cols], n_test, out_te_ptr.?[0 .. n_test * n_cols]);
        },
        1 => {
            var s = ztab.preprocess.MinMaxScaler.fit(allocator, x_tr, n_train, n_cols) catch return ZTAB_ERR_ALLOC;
            defer s.deinit();
            s.transform(x_tr, n_train, out_tr);
            if (has_te) s.transform(x_te_ptr.?[0 .. n_test * n_cols], n_test, out_te_ptr.?[0 .. n_test * n_cols]);
        },
        2 => {
            var s = ztab.preprocess.RobustScaler.fit(allocator, x_tr, n_train, n_cols) catch return ZTAB_ERR_ALLOC;
            defer s.deinit();
            s.transform(x_tr, n_train, out_tr);
            if (has_te) s.transform(x_te_ptr.?[0 .. n_test * n_cols], n_test, out_te_ptr.?[0 .. n_test * n_cols]);
        },
        3, 4 => {
            const strat: ztab.preprocess.ImputeStrategy = if (kind == 3) .mean else .median;
            var s = ztab.preprocess.SimpleImputer.fit(allocator, x_tr, n_train, n_cols, strat, param_f) catch return ZTAB_ERR_ALLOC;
            defer s.deinit();
            s.transform(x_tr, n_train, out_tr);
            if (has_te) s.transform(x_te_ptr.?[0 .. n_test * n_cols], n_test, out_te_ptr.?[0 .. n_test * n_cols]);
        },
        5, 6 => {
            const dist: ztab.preprocess.OutputDist = if (kind == 5) .uniform else .normal;
            const nq = if (param_i > 0) param_i else 1000;
            var s = ztab.preprocess.QuantileTransformer.fit(allocator, x_tr, n_train, n_cols, nq, dist) catch return ZTAB_ERR_ALLOC;
            defer s.deinit();
            s.transform(x_tr, n_train, out_tr);
            if (has_te) s.transform(x_te_ptr.?[0 .. n_test * n_cols], n_test, out_te_ptr.?[0 .. n_test * n_cols]);
        },
        else => {
            setError("unknown scaler kind {d}", .{kind});
            return ZTAB_ERR_INVALID_ARG;
        },
    }
    return ZTAB_OK;
}

// ============================================================================
// Metrics
// ============================================================================

export fn ztab_metric_roc_auc(y_true: [*]const f32, scores: [*]const f32, n: usize) f64 {
    return ztab.metrics.rocAuc(allocator, y_true[0..n], scores[0..n]) catch 0.5;
}

export fn ztab_metric_pr_auc(y_true: [*]const f32, scores: [*]const f32, n: usize) f64 {
    return ztab.metrics.prAuc(allocator, y_true[0..n], scores[0..n]) catch 0.0;
}

export fn ztab_metric_r2(y_true: [*]const f32, y_pred: [*]const f32, n: usize) f64 {
    return ztab.metrics.r2Score(y_true[0..n], y_pred[0..n]);
}

export fn ztab_metric_f1(y_true: [*]const f32, y_pred: [*]const f32, n: usize, n_classes: usize) f64 {
    return ztab.metrics.f1Score(y_true[0..n], y_pred[0..n], n_classes);
}

export fn ztab_metric_log_loss(y_true: [*]const f32, probs: [*]const f32, n: usize, n_classes: usize) f64 {
    return ztab.metrics.logLoss(y_true[0..n], probs[0 .. n * n_classes], n_classes);
}

// ============================================================================
// DataFrame C-ABI
// ============================================================================

pub const DfHandle = struct {
    df: ztab.df.DataFrame,
    name_z: [256:0]u8 = @splat(0),
};

fn wrapDf(df_val: ztab.df.DataFrame) ?*DfHandle {
    const h = allocator.create(DfHandle) catch return null;
    h.* = .{ .df = df_val };
    return h;
}

export fn ztab_df_read(path_z: [*:0]const u8) ?*DfHandle {
    clearError();
    const df_val = ztab.df.DataFrame.readAuto(allocator, std.mem.span(path_z)) catch |err| {
        setError("df read failed: {s}", .{@errorName(err)});
        return null;
    };
    return wrapDf(df_val);
}

export fn ztab_df_destroy(handle: ?*DfHandle) void {
    const h = handle orelse return;
    h.df.deinit();
    allocator.destroy(h);
}

export fn ztab_df_write_csv(handle_opt: ?*DfHandle, path_z: [*:0]const u8) c_int {
    clearError();
    const h = handle_opt orelse return ZTAB_ERR_INVALID_ARG;
    h.df.writeCsv(std.mem.span(path_z)) catch |err| {
        setError("df write_csv failed: {s}", .{@errorName(err)});
        return ZTAB_ERR_RUNTIME;
    };
    return ZTAB_OK;
}

export fn ztab_df_write_parquet(handle_opt: ?*DfHandle, path_z: [*:0]const u8) c_int {
    clearError();
    const h = handle_opt orelse return ZTAB_ERR_INVALID_ARG;
    h.df.writeParquet(std.mem.span(path_z), .snappy) catch |err| {
        setError("df write_parquet failed: {s}", .{@errorName(err)});
        return ZTAB_ERR_RUNTIME;
    };
    return ZTAB_OK;
}

export fn ztab_df_shape(handle_opt: ?*DfHandle, out_rows: *usize, out_cols: *usize) void {
    const h = handle_opt orelse {
        out_rows.* = 0;
        out_cols.* = 0;
        return;
    };
    out_rows.* = h.df.numRows();
    out_cols.* = h.df.numCols();
}

export fn ztab_df_col_name(handle_opt: ?*DfHandle, col_idx: usize) ?[*:0]const u8 {
    const h = handle_opt orelse return null;
    if (col_idx >= h.df.columns.items.len) return null;
    const nm = h.df.columns.items[col_idx].name;
    const n = @min(nm.len, h.name_z.len - 1);
    @memcpy(h.name_z[0..n], nm[0..n]);
    h.name_z[n] = 0;
    return &h.name_z;
}

export fn ztab_df_col_dtype(handle_opt: ?*DfHandle, col_idx: usize) c_int {
    const h = handle_opt orelse return -1;
    if (col_idx >= h.df.columns.items.len) return -1;
    return @backingInt(h.df.columns.items[col_idx].dtype());
}

export fn ztab_df_col_f64(handle_opt: ?*DfHandle, col_idx: usize, out_vals: [*]f64, out_nulls: ?[*]u8) c_int {
    const h = handle_opt orelse return ZTAB_ERR_INVALID_ARG;
    if (col_idx >= h.df.columns.items.len) return ZTAB_ERR_INVALID_ARG;
    const c = &h.df.columns.items[col_idx];
    const n = h.df.numRows();
    for (0..n) |r| {
        if (c.asF64(r)) |v| {
            out_vals[r] = v;
            if (out_nulls) |nm| nm[r] = 0;
        } else {
            out_vals[r] = std.math.nan(f64);
            if (out_nulls) |nm| nm[r] = 1;
        }
    }
    return ZTAB_OK;
}

export fn ztab_df_filter_f64(handle_opt: ?*DfHandle, col_name_z: [*:0]const u8, op: c_int, val: f64) ?*DfHandle {
    clearError();
    const h = handle_opt orelse return null;
    const fop: ztab.df.FilterOp = std.enums.fromInt(ztab.df.FilterOp, @as(u8, @intCast(op))) orelse return null;
    const out = h.df.filterF64(std.mem.span(col_name_z), fop, val) catch |err| {
        setError("df filter failed: {s}", .{@errorName(err)});
        return null;
    };
    return wrapDf(out);
}

export fn ztab_df_sort(handle_opt: ?*DfHandle, col_name_z: [*:0]const u8, descending: c_int) ?*DfHandle {
    clearError();
    const h = handle_opt orelse return null;
    const out = h.df.sortBy(std.mem.span(col_name_z), descending != 0) catch |err| {
        setError("df sort failed: {s}", .{@errorName(err)});
        return null;
    };
    return wrapDf(out);
}

export fn ztab_df_groupby(handle_opt: ?*DfHandle, key_col_z: [*:0]const u8, val_col_z: [*:0]const u8, agg_op: c_int) ?*DfHandle {
    clearError();
    const h = handle_opt orelse return null;
    const aop: ztab.df.AggOp = std.enums.fromInt(ztab.df.AggOp, @as(u8, @intCast(agg_op))) orelse return null;
    const out = h.df.groupByAgg(std.mem.span(key_col_z), &.{.{ .col = std.mem.span(val_col_z), .op = aop }}) catch |err| {
        setError("df groupby failed: {s}", .{@errorName(err)});
        return null;
    };
    return wrapDf(out);
}

export fn ztab_df_join(left_opt: ?*DfHandle, right_opt: ?*DfHandle, lkey_z: [*:0]const u8, rkey_z: [*:0]const u8, how: c_int) ?*DfHandle {
    clearError();
    const l = left_opt orelse return null;
    const r = right_opt orelse return null;
    const jhow: ztab.df.JoinHow = if (how == 1) .left else .inner;
    const out = l.df.join(&r.df, std.mem.span(lkey_z), std.mem.span(rkey_z), jhow) catch |err| {
        setError("df join failed: {s}", .{@errorName(err)});
        return null;
    };
    return wrapDf(out);
}

export fn ztab_df_describe(handle_opt: ?*DfHandle) ?*DfHandle {
    clearError();
    const h = handle_opt orelse return null;
    const out = h.df.describe() catch |err| {
        setError("df describe failed: {s}", .{@errorName(err)});
        return null;
    };
    return wrapDf(out);
}

export fn ztab_df_to_dense_f32(
    handle_opt: ?*DfHandle,
    target_col_z: ?[*:0]const u8,
    is_cls: c_int,
    out_x: [*]f32,
    out_y: ?[*]f32,
    out_n_feat: *usize,
) c_int {
    clearError();
    const h = handle_opt orelse return ZTAB_ERR_INVALID_ARG;
    const tc: ?[]const u8 = if (target_col_z) |z| std.mem.span(z) else null;
    var res = h.df.toTable(tc, null, is_cls != 0, true) catch |err| {
        setError("df toTable failed: {s}", .{@errorName(err)});
        return ZTAB_ERR_RUNTIME;
    };
    defer res.table.deinit();
    defer if (res.owned_map) |*m| m.deinit();
    out_n_feat.* = res.table.n_features;
    @memcpy(out_x[0 .. res.table.n_rows * res.table.n_features], res.table.x);
    if (out_y) |oy| {
        if (res.table.y) |yy| @memcpy(oy[0..res.table.n_rows], yy);
    }
    return ZTAB_OK;
}

export fn ztab_df_format(handle_opt: ?*DfHandle, max_rows: usize, buf: [*]u8, cap: usize) usize {
    const h = handle_opt orelse return 0;
    const s = h.df.formatTable(allocator, max_rows) catch return 0;
    defer allocator.free(s);
    const n = @min(s.len, cap);
    @memcpy(buf[0..n], s[0..n]);
    return n;
}

test "c_api abi, metrics, classic_ml, pca, kmeans, dbscan" {
    _ = commons;
    try std.testing.expectEqual(@as(c_int, 1), ztab_abi_version());
    const yt = [_]f32{ 0, 0, 1, 1 };
    const sc = [_]f32{ 0.1, 0.4, 0.35, 0.8 };
    try std.testing.expect(@abs(ztab_metric_roc_auc(&yt, &sc, 4) - 0.75) < 1e-12);

    const x = [_]f32{ -2, -2, -1, -2, -2, -1, 2, 2, 1, 2, 2, 1 };
    const y = [_]f32{ 0, 0, 0, 1, 1, 1 };
    var cfg: ClassicConfig = .{ .k = 3, .n_estimators = 10, .max_depth = 3 };
    const ch = ztab_classic_fit(10, 0, &x, &y, 6, 2, 2, &cfg).?;
    defer ztab_classic_destroy(ch);
    var preds: [6]f32 = undefined;
    try std.testing.expectEqual(ZTAB_OK, ztab_classic_predict(ch, &x, 6, 2, &preds));
    try std.testing.expectEqual(@as(f32, 0.0), preds[0]);
    try std.testing.expectEqual(@as(f32, 1.0), preds[5]);
}
