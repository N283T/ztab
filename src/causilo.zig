//! Pure-Zig + Apple Metal / SIMD CPU implementation of Nums AI Causilo 1.5 (Clf & Reg).
//!
//! Loads native FP32 `.safetensors` directly via zero-copy mmap (no conversion needed!):
//!   1. `FeatureEmbedding`: context-fitted ECDF midranks, Fourier encodings (2*pi*val*freq and 2*pi*rank*rfreq),
//!      learned missing vector, and target embedding added to context prefix.
//!   2. 8 paired `ColumnLayer` (gather into 256 latents -> broadcast, H=4) + `RowLayer` (4 latents, H=8,
//!      final layer runs broadcast BEFORE gather) with SwiGLU FFNs, unit-RMS Q/K heads, and `BoundedQASSMax`
//!      (length limit 8.0, content limit 2.0).
//!   3. 24-layer `PredictionBlock` (W=1024, H=8, hd=128) + RMSNorm + 2-layer GELU Head (10 classes or 999 quantiles).

const std = @import("std");
const Allocator = std.mem.Allocator;
const compute = @import("compute.zig");
const metal = @import("metal.zig");
const st = @import("safetensors.zig");

const FLT_EPS: f32 = 1.1920928955078125e-7;
const NORM_EPS: f32 = 1e-5;
const LN8: f32 = 2.0794415416798357;
const INV_LN8: f32 = 0.4808983469629878;

const FOURIER_FREQS: usize = 16;
const ECDF_FREQS: usize = 4;
const ENCODED_DIM: usize = 2 * (FOURIER_FREQS + ECDF_FREQS) + 1; // 41
const COL_HEADS: usize = 4;
const ROW_HEADS: usize = 8;
const ROW_LATENTS: usize = 4;
const PRED_HEADS: usize = 8;

const LengthMlp = struct {
    w0: []f32, // [64, 1]
    b0: []f32, // [64]
    w2: []f32, // [W, 64]
    b2: []f32, // [W]

    fn deinit(self: LengthMlp, allocator: Allocator) void {
        allocator.free(self.w0);
        allocator.free(self.b0);
        allocator.free(self.w2);
        allocator.free(self.b2);
    }

    fn evalBoundedGain(self: LengthMlp, key_count: usize, out: []f32) void {
        const log_k: f32 = @log(@as(f32, @floatFromInt(@max(key_count, 1))));
        var hid: [64]f32 = undefined;
        for (0..64) |i| hid[i] = compute.geluScalar(self.w0[i] * log_k + self.b0[i]);
        for (0..out.len) |o| {
            var acc = self.b2[o];
            const wo = self.w2[o * 64 .. (o + 1) * 64];
            for (0..64) |i| acc += wo[i] * hid[i];
            out[o] = @exp(LN8 * std.math.tanh(acc * INV_LN8));
        }
    }
};

const BoundedScaling = struct {
    length: LengthMlp,
    content0: compute.Linear, // [64, hd]
    content2: compute.Linear, // [hd, 64]

    fn deinit(self: BoundedScaling, allocator: Allocator) void {
        self.length.deinit(allocator);
        self.content0.deinit();
        self.content2.deinit();
    }
};

const CausiloAttn = struct {
    q_proj: compute.Linear,
    kv_proj: compute.Linear, // fused [2W, W]
    out_proj: compute.Linear,
    scaling: ?BoundedScaling = null,

    fn deinit(self: CausiloAttn, allocator: Allocator) void {
        self.q_proj.deinit();
        self.kv_proj.deinit();
        self.out_proj.deinit();
        if (self.scaling) |sc| sc.deinit(allocator);
    }
};

const SwiGLU = struct {
    gate_val: compute.Linear, // fused [2*d_ff, W]
    output: compute.Linear, // [W, d_ff]

    fn deinit(self: SwiGLU) void {
        self.gate_val.deinit();
        self.output.deinit();
    }
};

const AttnLayer = struct {
    attn_norm: metal.Buffer,
    attn: CausiloAttn,
    ff_norm: metal.Buffer,
    ff: SwiGLU,

    fn deinit(self: AttnLayer, allocator: Allocator) void {
        self.attn_norm.deinit();
        self.attn.deinit(allocator);
        self.ff_norm.deinit();
        self.ff.deinit();
    }
};

const ColumnLayer = struct {
    latents: metal.Buffer, // [M_lat, W]
    gather: AttnLayer,
    broadcast: AttnLayer,

    fn deinit(self: ColumnLayer, allocator: Allocator) void {
        self.latents.deinit();
        self.gather.deinit(allocator);
        self.broadcast.deinit(allocator);
    }
};

const RowLayer = struct {
    gather_norm: metal.Buffer,
    gather: CausiloAttn,
    broadcast_norm: metal.Buffer,
    broadcast: CausiloAttn,
    ff_norm: metal.Buffer,
    ff: SwiGLU,

    fn deinit(self: RowLayer, allocator: Allocator) void {
        self.gather_norm.deinit();
        self.gather.deinit(allocator);
        self.broadcast_norm.deinit();
        self.broadcast.deinit(allocator);
        self.ff_norm.deinit();
        self.ff.deinit();
    }
};

pub const Config = struct {
    max_classes: usize = 10, // 0 for regression
    num_quantiles: usize = 999,
    width: usize = 256,
    col_latents: usize = 256,
    column_depth: usize = 8,
    prediction_depth: usize = 24,
};

pub const Model = struct {
    allocator: Allocator,
    cfg: Config,
    // Feature embedding (host frequencies/target + FP32 GPU projection/missing)
    freq: []f32, // [16]
    rank_freq: []f32, // [4]
    emb_proj: compute.Linear, // [W, 41] (FP32 GPU weight + bias)
    emb_missing_gpu: metal.Buffer, // [W]
    emb_target_w: []f32, // [W, C or 1]
    emb_target_b: []f32, // [W]
    // Column & row stacks
    col_layers: []ColumnLayer,
    row_latents: metal.Buffer, // [4, W]
    row_layers: []RowLayer,
    row_out_norm: metal.Buffer, // [W]
    // Prediction stack
    pred_target_w: []f32, // [pred_W, C or 1]
    pred_target_b: []f32, // [pred_W]
    pred_layers: []AttnLayer,
    head_norm: metal.Buffer, // [pred_W]
    head_hidden: compute.Linear, // [2*pred_W, pred_W]
    head_output: compute.Linear, // [out_dim, 2*pred_W]

    pub fn load(allocator: Allocator, eng: *compute.Engine, path: []const u8, diag: *metal.Diag) !Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        var cfg: Config = .{};
        const head_info = store.get("prediction.head.output.weight") orelse return error.InvalidCheckpoint;
        const emb_t_info = store.get("feature_embedding.target.projection.weight") orelse return error.InvalidCheckpoint;
        cfg.width = emb_t_info.shape[0];
        if (emb_t_info.shape[1] == 1) {
            cfg.max_classes = 0;
            cfg.num_quantiles = head_info.shape[0];
        } else {
            cfg.max_classes = emb_t_info.shape[1];
            cfg.num_quantiles = 0;
        }
        const cl_info = store.get("columns.layers.0.latents") orelse return error.InvalidCheckpoint;
        cfg.col_latents = cl_info.shape[0];

        var n_col: usize = 0;
        while (true) : (n_col += 1) {
            var b: [128]u8 = undefined;
            if (!store.has(std.fmt.bufPrint(&b, "columns.layers.{d}.latents", .{n_col}) catch unreachable)) break;
        }
        var n_pred: usize = 0;
        while (true) : (n_pred += 1) {
            var b: [128]u8 = undefined;
            if (!store.has(std.fmt.bufPrint(&b, "prediction.layers.{d}.attention_norm.weight", .{n_pred}) catch unreachable)) break;
        }
        cfg.column_depth = n_col;
        cfg.prediction_depth = n_pred;

        const freq = (try store.readF32Alloc(allocator, "feature_embedding.frequencies")).data;
        errdefer allocator.free(freq);
        const rank_freq = (try store.readF32Alloc(allocator, "feature_embedding.rank_frequencies")).data;
        errdefer allocator.free(rank_freq);
        const emb_proj_w_f32 = (try store.readF32Alloc(allocator, "feature_embedding.projection.weight")).data;
        defer allocator.free(emb_proj_w_f32);
        const emb_proj_w_gpu = try eng.makeWeightFromF32(emb_proj_w_f32, cfg.width, ENCODED_DIM, diag);
        errdefer emb_proj_w_gpu.deinit();
        const emb_proj_b_gpu = try eng.loadF32Tensor(&store, "feature_embedding.projection.bias", diag);
        errdefer emb_proj_b_gpu.deinit();
        const emb_missing_gpu = try eng.loadF32Tensor(&store, "feature_embedding.missing", diag);
        errdefer emb_missing_gpu.deinit();
        const emb_target_w = (try store.readF32Alloc(allocator, "feature_embedding.target.projection.weight")).data;
        errdefer allocator.free(emb_target_w);
        const emb_target_b = (try store.readF32Alloc(allocator, "feature_embedding.target.projection.bias")).data;
        errdefer allocator.free(emb_target_b);

        const col_layers = try allocator.alloc(ColumnLayer, cfg.column_depth);
        var cl_loaded: usize = 0;
        errdefer {
            for (col_layers[0..cl_loaded]) |l| l.deinit(allocator);
            allocator.free(col_layers);
        }
        for (0..cfg.column_depth) |i| {
            var b1: [160]u8 = undefined;
            var b2: [160]u8 = undefined;
            var b3: [160]u8 = undefined;
            const lat = try eng.loadF32Tensor(&store, std.fmt.bufPrint(&b1, "columns.layers.{d}.latents", .{i}) catch unreachable, diag);
            errdefer lat.deinit();
            const g = try loadAttnLayer(allocator, eng, &store, std.fmt.bufPrint(&b2, "columns.layers.{d}.gather", .{i}) catch unreachable, diag);
            errdefer g.deinit(allocator);
            const br = try loadAttnLayer(allocator, eng, &store, std.fmt.bufPrint(&b3, "columns.layers.{d}.broadcast", .{i}) catch unreachable, diag);
            col_layers[i] = .{ .latents = lat, .gather = g, .broadcast = br };
            cl_loaded += 1;
        }

        const row_latents = try eng.loadF32Tensor(&store, "row.latents", diag);
        errdefer row_latents.deinit();
        const row_out_norm = try eng.loadF32Tensor(&store, "row.output_norm.weight", diag);
        errdefer row_out_norm.deinit();

        const row_layers = try allocator.alloc(RowLayer, cfg.column_depth);
        var rl_loaded: usize = 0;
        errdefer {
            for (row_layers[0..rl_loaded]) |l| l.deinit(allocator);
            allocator.free(row_layers);
        }
        for (0..cfg.column_depth) |i| {
            var b1: [160]u8 = undefined;
            const pre = std.fmt.bufPrint(&b1, "row.layers.{d}", .{i}) catch unreachable;
            var k1: [192]u8 = undefined;
            const gn = try eng.loadF32Tensor(&store, std.fmt.bufPrint(&k1, "{s}.gather_norm.weight", .{pre}) catch unreachable, diag);
            errdefer gn.deinit();
            const ga = try loadCausiloAttn(allocator, eng, &store, std.fmt.bufPrint(&k1, "{s}.gather", .{pre}) catch unreachable, diag);
            errdefer ga.deinit(allocator);
            const bn = try eng.loadF32Tensor(&store, std.fmt.bufPrint(&k1, "{s}.broadcast_norm.weight", .{pre}) catch unreachable, diag);
            errdefer bn.deinit();
            const ba = try loadCausiloAttn(allocator, eng, &store, std.fmt.bufPrint(&k1, "{s}.broadcast", .{pre}) catch unreachable, diag);
            errdefer ba.deinit(allocator);
            const fn_w = try eng.loadF32Tensor(&store, std.fmt.bufPrint(&k1, "{s}.feedforward_norm.weight", .{pre}) catch unreachable, diag);
            errdefer fn_w.deinit();
            const ff = try loadSwiGLU(eng, &store, std.fmt.bufPrint(&k1, "{s}.feedforward", .{pre}) catch unreachable, diag);
            row_layers[i] = .{ .gather_norm = gn, .gather = ga, .broadcast_norm = bn, .broadcast = ba, .ff_norm = fn_w, .ff = ff };
            rl_loaded += 1;
        }

        const pred_target_w = (try store.readF32Alloc(allocator, "prediction.target.projection.weight")).data;
        errdefer allocator.free(pred_target_w);
        const pred_target_b = (try store.readF32Alloc(allocator, "prediction.target.projection.bias")).data;
        errdefer allocator.free(pred_target_b);

        const pred_layers = try allocator.alloc(AttnLayer, cfg.prediction_depth);
        var pl_loaded: usize = 0;
        errdefer {
            for (pred_layers[0..pl_loaded]) |l| l.deinit(allocator);
            allocator.free(pred_layers);
        }
        for (0..cfg.prediction_depth) |i| {
            var b1: [160]u8 = undefined;
            pred_layers[i] = try loadAttnLayer(allocator, eng, &store, std.fmt.bufPrint(&b1, "prediction.layers.{d}", .{i}) catch unreachable, diag);
            pl_loaded += 1;
        }

        const head_norm = try eng.loadF32Tensor(&store, "prediction.head.normalize.weight", diag);
        errdefer head_norm.deinit();
        const head_hidden = try eng.loadLinear(&store, "prediction.head.hidden.weight", "prediction.head.hidden.bias", diag);
        errdefer head_hidden.deinit();
        const head_output = try eng.loadLinear(&store, "prediction.head.output.weight", "prediction.head.output.bias", diag);

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .freq = freq,
            .rank_freq = rank_freq,
            .emb_proj = .{ .w = emb_proj_w_gpu, .b = emb_proj_b_gpu },
            .emb_missing_gpu = emb_missing_gpu,
            .emb_target_w = emb_target_w,
            .emb_target_b = emb_target_b,
            .col_layers = col_layers,
            .row_latents = row_latents,
            .row_layers = row_layers,
            .row_out_norm = row_out_norm,
            .pred_target_w = pred_target_w,
            .pred_target_b = pred_target_b,
            .pred_layers = pred_layers,
            .head_norm = head_norm,
            .head_hidden = head_hidden,
            .head_output = head_output,
        };
    }

    pub fn deinit(self: *Model) void {
        self.allocator.free(self.freq);
        self.allocator.free(self.rank_freq);
        self.emb_proj.deinit();
        self.emb_missing_gpu.deinit();
        self.allocator.free(self.emb_target_w);
        self.allocator.free(self.emb_target_b);
        for (self.col_layers) |l| l.deinit(self.allocator);
        self.allocator.free(self.col_layers);
        self.row_latents.deinit();
        for (self.row_layers) |l| l.deinit(self.allocator);
        self.allocator.free(self.row_layers);
        self.row_out_norm.deinit();
        self.allocator.free(self.pred_target_w);
        self.allocator.free(self.pred_target_b);
        for (self.pred_layers) |l| l.deinit(self.allocator);
        self.allocator.free(self.pred_layers);
        self.head_norm.deinit();
        self.head_hidden.deinit();
        self.head_output.deinit();
        self.* = undefined;
    }

    pub fn outDim(self: *const Model) usize {
        return if (self.cfg.max_classes > 0) self.cfg.max_classes else self.cfg.num_quantiles;
    }

    /// Raw forward pass matching Causilo 1.5 `ModelRunner._predict_direct`.
    pub fn forwardRaw(
        self: *const Model,
        eng: *compute.Engine,
        x_all: []const f32,
        y_train: []const f32,
        n_train: usize,
        n_test: usize,
        n_features: usize,
        diag: *metal.Diag,
    ) ![]f32 {
        const R = n_train + n_test;
        const C = n_features;
        const W = self.cfg.width;
        const M_col = self.cfg.col_latents;
        const pred_W = W * ROW_LATENTS;
        const two_pi: f32 = 2.0 * std.math.pi;

        // 1. Fit per-column sorted finite ECDF context on train rows (parallel across columns)
        const sorted_all = try self.allocator.alloc(f32, C * @max(n_train, 1));
        defer self.allocator.free(sorted_all);
        const ranks = try self.allocator.alloc(f32, R * C);
        defer self.allocator.free(ranks);

        {
            const RankCtx = struct {
                x_all: []const f32,
                sorted_all: []f32,
                ranks: []f32,
                n_train: usize,
                R: usize,
                C: usize,
                stride: usize,
            };
            eng.pool.parallelFor(C, 1, RankCtx{
                .x_all = x_all,
                .sorted_all = sorted_all,
                .ranks = ranks,
                .n_train = n_train,
                .R = R,
                .C = C,
                .stride = @max(n_train, 1),
            }, struct {
                fn run(ctx: RankCtx, c0: usize, c1: usize) void {
                    for (c0..c1) |c| {
                        const sb = ctx.sorted_all[c * ctx.stride .. (c + 1) * ctx.stride];
                        var nf: usize = 0;
                        for (0..ctx.n_train) |r| {
                            const v = ctx.x_all[r * ctx.C + c];
                            if (std.math.isFinite(v)) {
                                sb[nf] = v;
                                nf += 1;
                            }
                        }
                        std.sort.pdq(f32, sb[0..nf], {}, std.sort.asc(f32));
                        const sv = sb[0..nf];
                        for (0..ctx.R) |r| {
                            const q = ctx.x_all[r * ctx.C + c];
                            if (!std.math.isFinite(q) or nf == 0) {
                                ctx.ranks[r * ctx.C + c] = std.math.nan(f32);
                            } else {
                                var lo: usize = 0;
                                var hi: usize = nf;
                                while (lo < hi) {
                                    const mid = lo + ((hi - lo) >> 1);
                                    if (sv[mid] < q) lo = mid + 1 else hi = mid;
                                }
                                const left = lo;
                                lo = left;
                                hi = nf;
                                while (lo < hi) {
                                    const mid = lo + ((hi - lo) >> 1);
                                    if (sv[mid] <= q) lo = mid + 1 else hi = mid;
                                }
                                const right = lo;
                                ctx.ranks[r * ctx.C + c] = @as(f32, @floatFromInt(left + right)) * 0.5 / @as(f32, @floatFromInt(nf));
                            }
                        }
                    }
                }
            }.run);
        }

        // 2. FeatureEmbedding -> features [R, C, W] (parallel host encode + GPU GEMM + causiloEmbPost, zero extra sync!)
        const feat_buf = try eng.allocF32Uninit(R * C * W, diag);
        defer feat_buf.deinit();
        const rows_buf = try eng.allocF32Uninit(R * pred_W, diag);
        defer rows_buf.deinit();
        {
            const enc_buf = try eng.allocF32Uninit(R * C * ENCODED_DIM, diag);
            defer enc_buf.deinit();
            const nan_mask_buf = try eng.allocF32Uninit(R * C, diag);
            defer nan_mask_buf.deinit();
            const y_emb_buf = try eng.allocF32Uninit(@max(n_train, 1) * W, diag);
            defer y_emb_buf.deinit();
            if (n_train > 0) {
                self.evalTargetEmb(self.emb_target_w, self.emb_target_b, W, y_train[0..n_train], y_emb_buf.slice(f32)[0 .. n_train * W]);
            }

            const EncCtx = struct {
                x_all: []const f32,
                ranks: []const f32,
                freq: []const f32,
                rank_freq: []const f32,
                enc_dst: []f32,
                nan_dst: []f32,
                C: usize,
                two_pi: f32,
            };
            eng.pool.parallelFor(R, 8, EncCtx{
                .x_all = x_all,
                .ranks = ranks,
                .freq = self.freq,
                .rank_freq = self.rank_freq,
                .enc_dst = enc_buf.slice(f32),
                .nan_dst = nan_mask_buf.slice(f32),
                .C = C,
                .two_pi = two_pi,
            }, struct {
                fn run(ctx: EncCtx, r0: usize, r1: usize) void {
                    for (r0..r1) |r| {
                        for (0..ctx.C) |c| {
                            const rc = r * ctx.C + c;
                            const raw = ctx.x_all[rc];
                            const is_nan = std.math.isNan(raw);
                            ctx.nan_dst[rc] = if (is_nan) 1.0 else 0.0;
                            const val: f32 = if (std.math.isFinite(raw)) raw else 0.0;
                            const rk = ctx.ranks[rc];
                            const rk_fin = std.math.isFinite(rk);
                            const rk_v: f32 = if (rk_fin) rk else 0.0;
                            const enc = ctx.enc_dst[rc * ENCODED_DIM .. (rc + 1) * ENCODED_DIM];

                            for (0..FOURIER_FREQS) |i| {
                                if (is_nan) {
                                    enc[i] = 0.0;
                                    enc[FOURIER_FREQS + i] = 0.0;
                                } else {
                                    const ph = ctx.two_pi * val * ctx.freq[i];
                                    enc[i] = @sin(ph);
                                    enc[FOURIER_FREQS + i] = @cos(ph);
                                }
                            }
                            enc[2 * FOURIER_FREQS] = val;
                            const rbase = 2 * FOURIER_FREQS + 1;
                            for (0..ECDF_FREQS) |i| {
                                if (!rk_fin) {
                                    enc[rbase + i] = 0.0;
                                    enc[rbase + ECDF_FREQS + i] = 0.0;
                                } else {
                                    const ph = ctx.two_pi * rk_v * ctx.rank_freq[i];
                                    enc[rbase + i] = @sin(ph);
                                    enc[rbase + ECDF_FREQS + i] = @cos(ph);
                                }
                            }
                        }
                    }
                }
            }.run);

            try eng.linear(enc_buf, self.emb_proj, feat_buf, R * C, false, diag);
            try eng.causiloEmbPost(feat_buf, nan_mask_buf, self.emb_missing_gpu, y_emb_buf, R, C, W, n_train, diag);

            // 3. 8 Paired Column + Row Layers (same command buffer, zero extra sync, tight scratch!)
            const depth = self.cfg.column_depth;
            const RC = ROW_LATENTS + C;
            const max_nq_cr = @max(@max(C * M_col, C * R), R * RC);
            const max_nkv_cr = @max(@max(C * n_train, C * M_col), R * RC);
            const cr_sc = try CausiloScratch.init(eng, max_nq_cr, max_nkv_cr, W, @max(COL_HEADS, ROW_HEADS), W * 2, diag);
            defer cr_sc.deinit();

            const col_buf = try eng.allocF32Uninit(C * R * W, diag);
            defer col_buf.deinit();
            const col_ctx = try eng.allocF32Uninit(C * n_train * W, diag);
            defer col_ctx.deinit();
            const col_lat = try eng.allocF32Uninit(C * M_col * W, diag);
            defer col_lat.deinit();
            // Precompute ALL length_gain vectors on CPU upfront -> ZERO GPU syncs inside loop!
            const lg_col_g = try eng.allocF32Uninit(depth * W, diag);
            defer lg_col_g.deinit();
            const lg_row_g = try eng.allocF32Uninit(depth * W, diag);
            defer lg_row_g.deinit();
            const lg_row_b = try eng.allocF32Uninit(depth * W, diag);
            defer lg_row_b.deinit();
            for (0..depth) |li| {
                if (self.col_layers[li].gather.attn.scaling) |bs| {
                    bs.length.evalBoundedGain(n_train, lg_col_g.slice(f32)[li * W .. (li + 1) * W]);
                }
                if (self.row_layers[li].gather.scaling) |bs| {
                    bs.length.evalBoundedGain(RC, lg_row_g.slice(f32)[li * W .. (li + 1) * W]);
                }
                if (self.row_layers[li].broadcast.scaling) |bs| {
                    const b_k = if (li < depth - 1) ROW_LATENTS else RC;
                    bs.length.evalBoundedGain(b_k, lg_row_b.slice(f32)[li * W .. (li + 1) * W]);
                }
            }

            const lat_buf = try eng.allocF32Uninit(R * ROW_LATENTS * W, diag);
            defer lat_buf.deinit();
            // Zero-sync broadcast row.latents [4, W] -> [R, 4, W]
            try eng.broadcastRows(self.row_latents, lat_buf, R, ROW_LATENTS, W, diag);

            const q_lat_n = try eng.allocF32Uninit(R * ROW_LATENTS * W, diag);
            defer q_lat_n.deinit();
            const feat_n = try eng.allocF32Uninit(R * C * W, diag);
            defer feat_n.deinit();
            const kv_full = try eng.allocF32Uninit(R * RC * W, diag);
            defer kv_full.deinit();
            const combined = try eng.allocF32Uninit(R * RC * W, diag);
            defer combined.deinit();
            const q_comb_n = try eng.allocF32Uninit(R * RC * W, diag);
            defer q_comb_n.deinit();
            const kv_lat = try eng.allocF32Uninit(R * ROW_LATENTS * W, diag);
            defer kv_lat.deinit();
            const row_upd = try eng.allocF32Uninit(R * RC * W, diag);
            defer row_upd.deinit();

            for (0..depth) |li| {
                const cl = self.col_layers[li];
                const rl = self.row_layers[li];
                const g_lg = lg_col_g.sub(li * W * @sizeOf(f32), W * @sizeOf(f32));
                const rg_lg = lg_row_g.sub(li * W * @sizeOf(f32), W * @sizeOf(f32));
                const rb_lg = lg_row_b.sub(li * W * @sizeOf(f32), W * @sizeOf(f32));

                // --- Column Layer (ZERO sync!) ---
                try eng.transposeRce(feat_buf, col_buf, R, C, W, diag);
                try eng.slice3dPrefix(col_buf, col_ctx, C, R, n_train, W, diag);
                try eng.broadcastRows(cl.latents, col_lat, C, M_col, W, diag);
                try runAttnLayer(eng, cl.gather, col_lat, col_ctx, col_lat, C, M_col, n_train, W, COL_HEADS, g_lg, &cr_sc, diag);
                try runAttnLayer(eng, cl.broadcast, col_buf, col_lat, col_buf, C, R, M_col, W, COL_HEADS, null, &cr_sc, diag);
                try eng.transposeRce(col_buf, feat_buf, C, R, W, diag);

                // --- Row Layer (ZERO sync!) ---
                if (li < depth - 1) {
                    try eng.rmsNorm(lat_buf, rl.gather_norm, q_lat_n, R * ROW_LATENTS, W, NORM_EPS, diag);
                    try eng.rmsNorm(feat_buf, rl.gather_norm, feat_n, R * C, W, NORM_EPS, diag);
                    try eng.concat3dTokens(q_lat_n, feat_n, kv_full, R, ROW_LATENTS, C, W, diag);
                    try runCausiloAttn(eng, rl.gather, q_lat_n, kv_full, row_upd, R, ROW_LATENTS, RC, W, ROW_HEADS, rg_lg, false, &cr_sc, diag);
                    try eng.addScaled(lat_buf, row_upd, R * ROW_LATENTS * W, 1.0, diag);
                    try eng.concat3dTokens(lat_buf, feat_buf, combined, R, ROW_LATENTS, C, W, diag);

                    try eng.rmsNorm(combined, rl.broadcast_norm, q_comb_n, R * RC, W, NORM_EPS, diag);
                    try eng.slice3dPrefix(q_comb_n, kv_lat, R, RC, ROW_LATENTS, W, diag);
                    try runCausiloAttn(eng, rl.broadcast, q_comb_n, kv_lat, row_upd, R, RC, ROW_LATENTS, W, ROW_HEADS, rb_lg, false, &cr_sc, diag);
                    try eng.addScaled(combined, row_upd, R * RC * W, 1.0, diag);

                    try eng.split3dTokens(combined, lat_buf, feat_buf, R, ROW_LATENTS, C, W, diag);
                    try runSwiGLUResidual(eng, rl.ff_norm, rl.ff, lat_buf, R * ROW_LATENTS, W, &cr_sc, diag);
                } else {
                    // Final RowLayer: broadcast FIRST, then gather, then FFN on latents!
                    try eng.rmsNorm(lat_buf, rl.broadcast_norm, q_lat_n, R * ROW_LATENTS, W, NORM_EPS, diag);
                    try eng.rmsNorm(feat_buf, rl.broadcast_norm, feat_n, R * C, W, NORM_EPS, diag);
                    try eng.concat3dTokens(q_lat_n, feat_n, kv_full, R, ROW_LATENTS, C, W, diag);
                    try runCausiloAttn(eng, rl.broadcast, q_lat_n, kv_full, row_upd, R, ROW_LATENTS, RC, W, ROW_HEADS, rb_lg, false, &cr_sc, diag);
                    try eng.addScaled(lat_buf, row_upd, R * ROW_LATENTS * W, 1.0, diag);

                    try eng.rmsNorm(lat_buf, rl.gather_norm, q_lat_n, R * ROW_LATENTS, W, NORM_EPS, diag);
                    try eng.rmsNorm(feat_buf, rl.gather_norm, feat_n, R * C, W, NORM_EPS, diag);
                    try eng.concat3dTokens(q_lat_n, feat_n, kv_full, R, ROW_LATENTS, C, W, diag);
                    try runCausiloAttn(eng, rl.gather, q_lat_n, kv_full, row_upd, R, ROW_LATENTS, RC, W, ROW_HEADS, rg_lg, false, &cr_sc, diag);
                    try eng.addScaled(lat_buf, row_upd, R * ROW_LATENTS * W, 1.0, diag);

                    try runSwiGLUResidual(eng, rl.ff_norm, rl.ff, lat_buf, R * ROW_LATENTS, W, &cr_sc, diag);
                }
            }

            // Pool latents: RMSNorm(latents, row.output_norm.weight, eps=1e-5) -> [R, 4*W]
            try eng.rmsNorm(lat_buf, self.row_out_norm, rows_buf, R * ROW_LATENTS, W, NORM_EPS, diag);
            try eng.sync(diag);
        }

        // 4. PredictionBlock (24 layers, W=1024, H=8, hd=128)
        {
            const rb = rows_buf.slice(f32);
            const y_emb = try self.allocator.alloc(f32, n_train * pred_W);
            defer self.allocator.free(y_emb);
            self.evalTargetEmb(self.pred_target_w, self.pred_target_b, pred_W, y_train[0..n_train], y_emb);
            for (0..n_train * pred_W) |i| rb[i] += y_emb[i];
        }

        const out_dim = self.outDim();
        const result = try self.allocator.alloc(f32, n_test * out_dim);
        errdefer self.allocator.free(result);
        {
            const p_sc = try CausiloScratch.init(eng, R, n_train, pred_W, PRED_HEADS, pred_W * 2, diag);
            defer p_sc.deinit();

            const ctx_view = rows_buf.sub(0, n_train * pred_W * @sizeOf(f32));
            const tst_view = rows_buf.sub(n_train * pred_W * @sizeOf(f32), n_test * pred_W * @sizeOf(f32));
            const test_out = try eng.allocF32Uninit(n_test * pred_W, diag);
            defer test_out.deinit();

            const pdepth = self.cfg.prediction_depth;
            const lg_pred = try eng.allocF32Uninit(pdepth * pred_W, diag);
            defer lg_pred.deinit();
            for (0..pdepth) |li| {
                if (self.pred_layers[li].attn.scaling) |bs| {
                    bs.length.evalBoundedGain(n_train, lg_pred.slice(f32)[li * pred_W .. (li + 1) * pred_W]);
                }
            }
            for (0..pdepth - 1) |li| {
                const plg = lg_pred.sub(li * pred_W * @sizeOf(f32), pred_W * @sizeOf(f32));
                try runAttnLayer(eng, self.pred_layers[li], rows_buf, ctx_view, rows_buf, 1, R, n_train, pred_W, PRED_HEADS, plg, &p_sc, diag);
            }
            {
                const plg = lg_pred.sub((pdepth - 1) * pred_W * @sizeOf(f32), pred_W * @sizeOf(f32));
                try runAttnLayer(eng, self.pred_layers[pdepth - 1], tst_view, ctx_view, test_out, 1, n_test, n_train, pred_W, PRED_HEADS, plg, &p_sc, diag);
            }

            const t_norm = try eng.allocF32Uninit(n_test * pred_W, diag);
            defer t_norm.deinit();
            try eng.rmsNorm(test_out, self.head_norm, t_norm, n_test, pred_W, NORM_EPS, diag);

            const hid = try eng.allocF32Uninit(n_test * (pred_W * 2), diag);
            defer hid.deinit();
            try eng.linearGelu(t_norm, self.head_hidden, hid, n_test, diag);

            const out_buf = try eng.allocF32Uninit(n_test * out_dim, diag);
            defer out_buf.deinit();
            try eng.linear(hid, self.head_output, out_buf, n_test, false, diag);
            try eng.sync(diag);
            @memcpy(result, out_buf.slice(f32)[0 .. n_test * out_dim]);
        }

        return result;
    }

    fn evalTargetEmb(self: *const Model, w: []const f32, b: []const f32, d_out: usize, y_train: []const f32, out: []f32) void {
        if (self.cfg.max_classes > 0) {
            const C = self.cfg.max_classes;
            for (y_train, 0..) |yv, r| {
                const cls = @min(C - 1, @as(usize, @intFromFloat(@max(0.0, @round(yv)))));
                for (0..d_out) |d| out[r * d_out + d] = w[d * C + cls] + b[d];
            }
        } else {
            for (y_train, 0..) |yv, r| {
                for (0..d_out) |d| out[r * d_out + d] = yv * w[d] + b[d];
            }
        }
    }
};

pub fn standardizeFeatures(
    allocator: Allocator,
    x_train: []const f32,
    x_test: []const f32,
    n_train: usize,
    n_test: usize,
    n_features: usize,
) ![]f32 {
    const T = n_train + n_test;
    const out = try allocator.alloc(f32, T * n_features);
    for (0..n_features) |c| {
        var sum: f64 = 0.0;
        var cnt: usize = 0;
        for (0..n_train) |r| {
            const v = x_train[r * n_features + c];
            if (std.math.isFinite(v)) {
                sum += @floatCast(v);
                cnt += 1;
            }
        }
        const mean: f64 = if (cnt > 0) sum / @as(f64, @floatFromInt(cnt)) else 0.0;
        var vsum: f64 = 0.0;
        for (0..n_train) |r| {
            const v = x_train[r * n_features + c];
            if (std.math.isFinite(v)) {
                const d = @as(f64, @floatCast(v)) - mean;
                vsum += d * d;
            }
        }
        const sd: f64 = if (cnt > 1) @sqrt(vsum / @as(f64, @floatFromInt(cnt))) else 1.0;
        const inv: f64 = if (sd > 1e-8) 1.0 / sd else 1.0;
        for (0..T) |r| {
            const raw = if (r < n_train) x_train[r * n_features + c] else x_test[(r - n_train) * n_features + c];
            out[r * n_features + c] = if (!std.math.isFinite(raw)) raw else @floatCast(std.math.clamp((@as(f64, @floatCast(raw)) - mean) * inv, -100.0, 100.0));
        }
    }
    return out;
}

pub fn predictClassification(
    model: *const Model,
    eng: *compute.Engine,
    x_train: []const f32,
    y_train: []const f32,
    x_test: []const f32,
    n_train: usize,
    n_test: usize,
    n_features: usize,
    n_classes: usize,
    diag: *metal.Diag,
) ![]f32 {
    const x_all = try standardizeFeatures(model.allocator, x_train, x_test, n_train, n_test, n_features);
    defer model.allocator.free(x_all);
    const logits = try model.forwardRaw(eng, x_all, y_train, n_train, n_test, n_features, diag);
    defer model.allocator.free(logits);
    const out_dim = model.outDim();
    const C = @min(n_classes, out_dim);
    const probs = try model.allocator.alloc(f32, n_test * C);
    for (0..n_test) |r| {
        const row = logits[r * out_dim .. r * out_dim + C];
        var mx = row[0];
        for (1..C) |c| mx = @max(mx, row[c]);
        var s: f32 = 0.0;
        for (0..C) |c| {
            probs[r * C + c] = @exp(row[c] - mx);
            s += probs[r * C + c];
        }
        for (0..C) |c| probs[r * C + c] /= s;
    }
    return probs;
}

pub fn predictRegression(
    model: *const Model,
    eng: *compute.Engine,
    x_train: []const f32,
    y_train: []const f32,
    x_test: []const f32,
    n_train: usize,
    n_test: usize,
    n_features: usize,
    diag: *metal.Diag,
) ![]f32 {
    const x_all = try standardizeFeatures(model.allocator, x_train, x_test, n_train, n_test, n_features);
    defer model.allocator.free(x_all);
    var sum: f64 = 0.0;
    for (y_train[0..n_train]) |v| sum += @floatCast(v);
    const y_mean = sum / @as(f64, @floatFromInt(n_train));
    var vsum: f64 = 0.0;
    for (y_train[0..n_train]) |v| {
        const d = @as(f64, @floatCast(v)) - y_mean;
        vsum += d * d;
    }
    const y_std = @max(@sqrt(vsum / @as(f64, @floatFromInt(n_train))), 1e-8);
    const y_norm = try model.allocator.alloc(f32, n_train);
    defer model.allocator.free(y_norm);
    for (0..n_train) |i| y_norm[i] = @floatCast((@as(f64, @floatCast(y_train[i])) - y_mean) / y_std);
    const quantiles = try model.forwardRaw(eng, x_all, y_norm, n_train, n_test, n_features, diag);
    defer model.allocator.free(quantiles);
    const nq = model.outDim();
    const preds = try model.allocator.alloc(f32, n_test);
    for (0..n_test) |r| {
        const qrow = quantiles[r * nq .. (r + 1) * nq];
        var qs: f64 = 0.0;
        for (qrow) |qv| qs += @floatCast(qv);
        preds[r] = @floatCast((qs / @as(f64, @floatFromInt(nq))) * y_std + y_mean);
    }
    return preds;
}

// ============================================================================
// Internal Helpers & Loaders
// ============================================================================

const CausiloScratch = struct {
    q_norm: metal.Buffer, // Act
    kv_norm: metal.Buffer, // Act
    q: metal.Buffer, // FP32
    k: metal.Buffer, // FP32
    v: metal.Buffer, // FP32
    kv_tmp: metal.Buffer, // FP32 [2 * max_nkv * W]
    attn_out: metal.Buffer, // FP32
    tmp_upd: metal.Buffer, // FP32 [max_nq * W]
    ff_norm: metal.Buffer, // Act
    ff_gv: metal.Buffer, // Act [max_nq * 2 * d_ff]
    ff_prod: metal.Buffer, // Act [max_nq * d_ff]
    cnt_hid: metal.Buffer, // FP32
    cnt_out: metal.Buffer, // FP32

    fn init(eng: *compute.Engine, max_nq: usize, max_nkv: usize, W: usize, H: usize, d_ff: usize, diag: *metal.Diag) !CausiloScratch {
        const q_n = max_nq * W;
        const kv_n = max_nkv * W;
        return .{
            .q_norm = try eng.allocActUninit(q_n, diag),
            .kv_norm = try eng.allocActUninit(kv_n, diag),
            .q = try eng.allocF32Uninit(q_n, diag),
            .k = try eng.allocF32Uninit(kv_n, diag),
            .v = try eng.allocF32Uninit(kv_n, diag),
            .kv_tmp = try eng.allocF32Uninit(2 * kv_n, diag),
            .attn_out = try eng.allocF32Uninit(q_n, diag),
            .tmp_upd = try eng.allocF32Uninit(q_n, diag),
            .ff_norm = try eng.allocActUninit(q_n, diag),
            .ff_gv = try eng.allocActUninit(max_nq * 2 * d_ff, diag),
            .ff_prod = try eng.allocActUninit(max_nq * d_ff, diag),
            .cnt_hid = try eng.allocF32Uninit(max_nq * H * 64, diag),
            .cnt_out = try eng.allocF32Uninit(q_n, diag),
        };
    }

    fn deinit(self: CausiloScratch) void {
        self.q_norm.deinit();
        self.kv_norm.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.kv_tmp.deinit();
        self.attn_out.deinit();
        self.tmp_upd.deinit();
        self.ff_norm.deinit();
        self.ff_gv.deinit();
        self.ff_prod.deinit();
        self.cnt_hid.deinit();
        self.cnt_out.deinit();
    }
};

fn runCausiloAttn(
    eng: *compute.Engine,
    attn: CausiloAttn,
    q_normed: metal.Buffer,
    kv_normed: metal.Buffer,
    out: metal.Buffer,
    B: usize,
    Lq: usize,
    Lk: usize,
    W: usize,
    H: usize,
    len_gain_opt: ?metal.Buffer,
    act_in: bool,
    sc: *const CausiloScratch,
    diag: *metal.Diag,
) !void {
    const hd = W / H;
    const nq = B * Lq;
    const nkv = B * Lk;

    if (act_in) {
        try eng.linearActIn(q_normed, attn.q_proj, sc.q, nq, false, diag);
        try eng.linearActIn(kv_normed, attn.kv_proj, sc.kv_tmp, nkv, false, diag);
    } else {
        try eng.linear(q_normed, attn.q_proj, sc.q, nq, false, diag);
        try eng.linear(kv_normed, attn.kv_proj, sc.kv_tmp, nkv, false, diag);
    }
    // Theorem 2: fused split_kv + unit_rms (clamp mean_sq to FLT_EPS!) in 1 pass
    try eng.splitKvRopeRmsNorm(sc.kv_tmp, sc.k, sc.v, B, Lk, H, hd, false, 0.0, true, FLT_EPS, true, diag);
    try eng.qRopeRmsNormScale(sc.q, null, B, Lq, H, hd, false, 0.0, true, FLT_EPS, true, 0, diag);

    if (attn.scaling) |bs| {
        const n_ht = nq * H;
        try eng.linearGelu(sc.q, bs.content0, sc.cnt_hid, n_ht, diag);
        try eng.linear(sc.cnt_hid, bs.content2, sc.cnt_out, n_ht, false, diag);
        try eng.qassmaxApplyMode(sc.q, len_gain_opt.?, sc.cnt_out, nq, H, hd, 2, diag);
    }

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    try eng.sdpaBatched(sc.q, sc.k, sc.v, sc.attn_out, B, Lq, Lk, H, H, hd, scale, 0, diag);
    try eng.linear(sc.attn_out, attn.out_proj, out, nq, false, diag);
}

fn runSwiGLUResidual(
    eng: *compute.Engine,
    norm_w: metal.Buffer,
    ff: SwiGLU,
    x: metal.Buffer,
    rows: usize,
    W: usize,
    sc: *const CausiloScratch,
    diag: *metal.Diag,
) !void {
    const d_ff = ff.output.w.cols;
    try eng.rmsNormAct(x, norm_w, sc.ff_norm, rows, W, NORM_EPS, diag);
    try eng.linearActInOut(sc.ff_norm, ff.gate_val, sc.ff_gv, rows, diag);
    try eng.swigluSplitMulAct(sc.ff_gv, sc.ff_prod, rows, d_ff, diag);
    try eng.linearActIn(sc.ff_prod, ff.output, x, rows, true, diag);
}

fn runAttnLayer(
    eng: *compute.Engine,
    layer: AttnLayer,
    q_in: metal.Buffer,
    kv_in: metal.Buffer,
    out: metal.Buffer,
    B: usize,
    Lq: usize,
    Lk: usize,
    W: usize,
    H: usize,
    len_gain_opt: ?metal.Buffer,
    sc: *const CausiloScratch,
    diag: *metal.Diag,
) !void {
    const nq = B * Lq;
    const nkv = B * Lk;
    const d_ff = layer.ff.output.w.cols;
    try eng.rmsNormAct(q_in, layer.attn_norm, sc.q_norm, nq, W, NORM_EPS, diag);
    try eng.rmsNormAct(kv_in, layer.attn_norm, sc.kv_norm, nkv, W, NORM_EPS, diag);
    try runCausiloAttn(eng, layer.attn, sc.q_norm, sc.kv_norm, sc.tmp_upd, B, Lq, Lk, W, H, len_gain_opt, true, sc, diag);
    if (out.ptr != q_in.ptr) try eng.copyF32(q_in, out, nq * W, diag);
    try eng.addRmsNormAct(out, sc.tmp_upd, layer.ff_norm, sc.ff_norm, nq, W, NORM_EPS, diag);
    try eng.linearActInOut(sc.ff_norm, layer.ff.gate_val, sc.ff_gv, nq, diag);
    try eng.swigluSplitMulAct(sc.ff_gv, sc.ff_prod, nq, d_ff, diag);
    try eng.linearActIn(sc.ff_prod, layer.ff.output, out, nq, true, diag);
}

fn loadSwiGLU(eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !SwiGLU {
    var k1: [224]u8 = undefined;
    var k2: [224]u8 = undefined;
    const gwk = std.fmt.bufPrint(&k1, "{s}.gate.weight", .{prefix}) catch unreachable;
    const gbk = std.fmt.bufPrint(&k2, "{s}.gate.bias", .{prefix}) catch unreachable;
    const ginfo = store.get(gwk) orelse return error.TensorNotFound;
    const d_ff = ginfo.shape[0];
    const W = ginfo.shape[1];

    const gv_w = try std.heap.smp_allocator.alloc(f32, 2 * d_ff * W);
    defer std.heap.smp_allocator.free(gv_w);
    _ = try store.readF32Into(gwk, gv_w[0 .. d_ff * W]);
    const vwk = std.fmt.bufPrint(&k1, "{s}.value.weight", .{prefix}) catch unreachable;
    _ = try store.readF32Into(vwk, gv_w[d_ff * W .. 2 * d_ff * W]);
    const weight = try eng.makeWeightFromF32(gv_w, 2 * d_ff, W, diag);
    errdefer weight.deinit();

    var bias_buf: ?metal.Buffer = null;
    if (store.has(gbk)) {
        const bbuf = try eng.allocF32Uninit(2 * d_ff, diag);
        errdefer bbuf.deinit();
        _ = try store.readF32Into(gbk, bbuf.slice(f32)[0..d_ff]);
        const vbk = std.fmt.bufPrint(&k2, "{s}.value.bias", .{prefix}) catch unreachable;
        _ = try store.readF32Into(vbk, bbuf.slice(f32)[d_ff .. 2 * d_ff]);
        bias_buf = bbuf;
    }

    const output = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.output.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.output.bias", .{prefix}) catch unreachable,
        diag,
    );
    return .{ .gate_val = .{ .w = weight, .b = bias_buf }, .output = output };
}

fn loadCausiloAttn(allocator: Allocator, eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !CausiloAttn {
    var k1: [224]u8 = undefined;
    var k2: [224]u8 = undefined;

    const wk = std.fmt.bufPrint(&k1, "{s}.projection.weight", .{prefix}) catch unreachable;
    const bk = std.fmt.bufPrint(&k2, "{s}.projection.bias", .{prefix}) catch unreachable;
    const winfo = store.get(wk) orelse return error.TensorNotFound;
    const W = winfo.shape[1];
    const full_w = try std.heap.smp_allocator.alloc(f32, 3 * W * W);
    defer std.heap.smp_allocator.free(full_w);
    _ = try store.readF32Into(wk, full_w);

    var full_b: ?[]f32 = null;
    defer if (full_b) |fb| std.heap.smp_allocator.free(fb);
    if (store.has(bk)) {
        full_b = try std.heap.smp_allocator.alloc(f32, 3 * W);
        _ = try store.readF32Into(bk, full_b.?);
    }

    const wq = try eng.makeWeightFromF32(full_w[0 .. W * W], W, W, diag);
    errdefer wq.deinit();
    var bq: ?metal.Buffer = null;
    errdefer if (bq) |b| b.deinit();
    if (full_b) |fb| {
        const bbuf = try eng.allocF32Uninit(W, diag);
        @memcpy(bbuf.slice(f32)[0..W], fb[0..W]);
        bq = bbuf;
    }

    const wkv = try eng.makeWeightFromF32(full_w[W * W .. 3 * W * W], 2 * W, W, diag);
    errdefer wkv.deinit();
    var bkv: ?metal.Buffer = null;
    errdefer if (bkv) |b| b.deinit();
    if (full_b) |fb| {
        const bbuf = try eng.allocF32Uninit(2 * W, diag);
        @memcpy(bbuf.slice(f32)[0 .. 2 * W], fb[W .. 3 * W]);
        bkv = bbuf;
    }

    const out_proj = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.output.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.output.bias", .{prefix}) catch unreachable,
        diag,
    );
    errdefer out_proj.deinit();

    var scaling: ?BoundedScaling = null;
    const sc_probe = std.fmt.bufPrint(&k1, "{s}.scaling.length.0.weight", .{prefix}) catch unreachable;
    if (store.has(sc_probe)) {
        const lw0 = (try store.readF32Alloc(allocator, sc_probe)).data;
        errdefer allocator.free(lw0);
        const lb0 = (try store.readF32Alloc(allocator, std.fmt.bufPrint(&k2, "{s}.scaling.length.0.bias", .{prefix}) catch unreachable)).data;
        errdefer allocator.free(lb0);
        const lw2 = (try store.readF32Alloc(allocator, std.fmt.bufPrint(&k1, "{s}.scaling.length.2.weight", .{prefix}) catch unreachable)).data;
        errdefer allocator.free(lw2);
        const lb2 = (try store.readF32Alloc(allocator, std.fmt.bufPrint(&k2, "{s}.scaling.length.2.bias", .{prefix}) catch unreachable)).data;
        errdefer allocator.free(lb2);

        const c0 = try eng.loadLinear(
            store,
            std.fmt.bufPrint(&k1, "{s}.scaling.content.0.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k2, "{s}.scaling.content.0.bias", .{prefix}) catch unreachable,
            diag,
        );
        errdefer c0.deinit();
        const c2 = try eng.loadLinear(
            store,
            std.fmt.bufPrint(&k1, "{s}.scaling.content.2.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k2, "{s}.scaling.content.2.bias", .{prefix}) catch unreachable,
            diag,
        );
        scaling = .{
            .length = .{ .w0 = lw0, .b0 = lb0, .w2 = lw2, .b2 = lb2 },
            .content0 = c0,
            .content2 = c2,
        };
    }

    return .{
        .q_proj = .{ .w = wq, .b = bq },
        .kv_proj = .{ .w = wkv, .b = bkv },
        .out_proj = out_proj,
        .scaling = scaling,
    };
}

fn loadAttnLayer(allocator: Allocator, eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !AttnLayer {
    var k1: [224]u8 = undefined;
    const attn_norm = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.attention_norm.weight", .{prefix}) catch unreachable, diag);
    errdefer attn_norm.deinit();
    const attn = try loadCausiloAttn(allocator, eng, store, std.fmt.bufPrint(&k1, "{s}.attention", .{prefix}) catch unreachable, diag);
    errdefer attn.deinit(allocator);
    const ff_norm = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.feedforward_norm.weight", .{prefix}) catch unreachable, diag);
    errdefer ff_norm.deinit();
    const ff = try loadSwiGLU(eng, store, std.fmt.bufPrint(&k1, "{s}.feedforward", .{prefix}) catch unreachable, diag);
    return .{ .attn_norm = attn_norm, .attn = attn, .ff_norm = ff_norm, .ff = ff };
}
