//! Pure-Zig + Apple Metal / SIMD CPU implementation of NVIDIA Kumo-Tabular (`small` & `large`, Clf & Reg).
//!
//! Architecture (`nvidia/Kumo-Tabular`, `sdm/models/kumo/tabular/`):
//!   1. `CellEmbedding`: circular feature grouping (`shifts = [0, 1, 3]`), context `nanmean` imputation,
//!      learned numerical/categorical Fourier frequencies (no 2*pi factor), shared `[D, 64]` projections,
//!      missingness linear `nan_lin([G=3]->D)`, and target embedding addition on train rows.
//!   2. Interleaved `RowEmbedding`: `L_emb` pairs of
//!      - `InducedTransformerBlock` column-wise (`M_ind` inducing points, `LogScale(n_train)` on inducing block),
//!      - `RowBlock` row-wise (`K=4` readout tokens prepended, split-half RoPE `theta=100_000`, `GatedLogScale`).
//!      Final `RMSNorm` + flatten -> `[R, K * cell_D]` (`512` small, `1024` large).
//!   3. `ICLBlock`: target embedding on train rows, `L_icl` pre-RMSNorm Transformer blocks with Q/K RMSNorm (`1e-6`),
//!      `LogScale(n_train)`, and GQA KV-head slicing for query rows (`kv_heads_q=2` on `large`, full `8` on `small`).
//!      Final `RMSNorm` + 2-layer GELU MLP -> 10 class logits or 999 quantiles.

const std = @import("std");
const Allocator = std.mem.Allocator;
const compute = @import("compute.zig");
const metal = @import("metal.zig");
const st = @import("safetensors.zig");

const FLT_EPS: f32 = 1.1920928955078125e-7;
const QK_EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 100000.0;

pub const Config = struct {
    max_classes: usize = 10, // >0 = classification, 0 = regression
    num_quantiles: usize = 999,
    cell_channels: usize = 128,
    num_embedding_layers: usize = 4,
    num_embedding_heads: usize = 4,
    num_inducing_points: usize = 128,
    group_size: usize = 3,
    num_frequencies: usize = 32,
    num_readout_tokens: usize = 4,
    icl_channels: usize = 512,
    num_icl_layers: usize = 12,
    num_icl_heads: usize = 8,
    num_icl_kv_heads_for_query: usize = 8, // equal to num_icl_heads if no GQA
};

const GateMlp = struct {
    fc0: compute.Linear, // [64, hd]
    fc2: compute.Linear, // [hd, 64]

    fn deinit(self: GateMlp) void {
        self.fc0.deinit();
        self.fc2.deinit();
    }
};

const KumoBlock = struct {
    query_norm: ?metal.Buffer = null, // [D] (null when folded into qkv_proj)
    kv_norm: ?metal.Buffer = null, // [D] (null when folded into qkv_proj)
    qkv_proj: ?compute.Linear = null, // [3D, D] Lean Theorem 1 folded self-attn QKV
    q_proj: ?compute.Linear = null, // [D, D]
    kv_proj: ?compute.Linear = null, // [2D, D] fused KV
    out_proj: compute.Linear, // [D, D]
    head_scale: ?metal.Buffer = null, // [H] on GPU (LogScale / GatedLogScale)
    gate: ?GateMlp = null, // GatedLogScale only
    mlp_norm: metal.Buffer, // [D]
    mlp_fc1: compute.Linear, // [2D, D]
    mlp_fc2: compute.Linear, // [D, 2D]

    fn deinit(self: KumoBlock, allocator: Allocator) void {
        _ = allocator;
        if (self.query_norm) |b| b.deinit();
        if (self.kv_norm) |b| b.deinit();
        if (self.qkv_proj) |l| l.deinit();
        if (self.q_proj) |l| l.deinit();
        if (self.kv_proj) |l| l.deinit();
        self.out_proj.deinit();
        if (self.head_scale) |hs| hs.deinit();
        if (self.gate) |g| g.deinit();
        self.mlp_norm.deinit();
        self.mlp_fc1.deinit();
        self.mlp_fc2.deinit();
    }
};

const ColBlock = struct {
    inducing_points: metal.Buffer, // [M_ind, cell_D]
    inducing_block: KumoBlock,
    output_block: KumoBlock,

    fn deinit(self: ColBlock, allocator: Allocator) void {
        self.inducing_points.deinit();
        self.inducing_block.deinit(allocator);
        self.output_block.deinit(allocator);
    }
};

pub const Model = struct {
    allocator: Allocator,
    cfg: Config,
    // Cell embedding (kept on host for fast streaming + exact categorical/missing handling)
    num_freq: []f32, // [G, F]
    cat_freq: []f32, // [G, F]
    num_lin_w: compute.Weight, // [cell_D, 2F] (FP32 GPU weight)
    num_lin_b: []f32, // [cell_D]
    cat_lin_w: compute.Weight, // [cell_D, 2F] (FP32 GPU weight)
    cat_lin_b: []f32, // [cell_D]
    nan_lin_w: []f32, // [cell_D, G]
    row_y_w: []f32, // [max_classes, cell_D] for clf, or [cell_D, 1] for reg
    readout_token_gpu: metal.Buffer, // [K, cell_D]
    col_blocks: []ColBlock,
    row_blocks: []KumoBlock,
    row_norm: metal.Buffer, // [cell_D]
    // ICL block
    icl_y_w: []f32,
    icl_layers: []KumoBlock,
    icl_norm: metal.Buffer, // [icl_D]
    icl_head0: compute.Linear, // [2*icl_D, icl_D]
    icl_head2: compute.Linear, // [out_dim, 2*icl_D]

    pub fn load(allocator: Allocator, eng: *compute.Engine, path: []const u8, diag: *metal.Diag) !Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        var cfg: Config = .{};
        const nf_info = store.get("row_embedding.cell_embedding.num_freq") orelse return error.InvalidCheckpoint;
        cfg.group_size = nf_info.shape[0];
        cfg.num_frequencies = nf_info.shape[1];

        const ro_info = store.get("row_embedding.readout_token") orelse return error.InvalidCheckpoint;
        cfg.num_readout_tokens = ro_info.shape[0];
        cfg.cell_channels = ro_info.shape[1];

        const ind_info = store.get("row_embedding.col_blocks.0.inducing_points") orelse return error.InvalidCheckpoint;
        cfg.num_inducing_points = ind_info.shape[0];

        const head2_info = store.get("icl_block.head.2.weight") orelse return error.InvalidCheckpoint;
        if (store.has("row_embedding.y_emb.weight")) {
            cfg.max_classes = head2_info.shape[0];
            cfg.num_quantiles = 0;
        } else {
            cfg.max_classes = 0;
            cfg.num_quantiles = head2_info.shape[0];
        }

        cfg.icl_channels = head2_info.shape[1] / 2;

        // Count embedding and ICL layers
        var n_emb: usize = 0;
        while (true) : (n_emb += 1) {
            var b: [128]u8 = undefined;
            if (!store.has(std.fmt.bufPrint(&b, "row_embedding.col_blocks.{d}.inducing_points", .{n_emb}) catch unreachable)) break;
        }
        var n_icl: usize = 0;
        while (true) : (n_icl += 1) {
            var b: [128]u8 = undefined;
            if (!store.has(std.fmt.bufPrint(&b, "icl_block.layers.{d}.query_norm.weight", .{n_icl}) catch unreachable)) break;
        }
        cfg.num_embedding_layers = n_emb;
        cfg.num_icl_layers = n_icl;

        // Infer heads from LogScale head_scale shape
        if (store.get("row_embedding.col_blocks.0.inducing_block.attn.query_scaling.head_scale")) |hs| {
            cfg.num_embedding_heads = hs.shape[0];
        } else if (store.get("row_embedding.col_blocks.0.inducing_block.attn.sdpa.query_scaling.head_scale")) |hs| {
            cfg.num_embedding_heads = hs.shape[0];
        }
        if (store.get("icl_block.layers.0.attn.query_scaling.head_scale")) |hs| {
            cfg.num_icl_heads = hs.shape[0];
        } else if (store.get("icl_block.layers.0.attn.sdpa.query_scaling.head_scale")) |hs| {
            cfg.num_icl_heads = hs.shape[0];
        }
        cfg.num_icl_kv_heads_for_query = cfg.num_icl_heads;

        if (store.getMeta("config")) |cfg_json| {
            if (std.json.parseFromSlice(std.json.Value, allocator, cfg_json, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    if (parsed.value.object.get("num_icl_key_value_heads_for_query")) |v| {
                        if (v == .integer and v.integer > 0) cfg.num_icl_kv_heads_for_query = @intCast(v.integer);
                    }
                }
            } else |_| {}
        } else if (cfg.num_icl_heads == 16) {
            // Large model default GQA kv_heads_for_query = 2
            cfg.num_icl_kv_heads_for_query = 2;
        }

        const num_freq = (try store.readF32Alloc(allocator, "row_embedding.cell_embedding.num_freq")).data;
        errdefer allocator.free(num_freq);
        const cat_freq = (try store.readF32Alloc(allocator, "row_embedding.cell_embedding.cat_freq")).data;
        errdefer allocator.free(cat_freq);
        const num_lin_w_f32 = (try store.readF32Alloc(allocator, "row_embedding.cell_embedding.num_lin.weight")).data;
        defer allocator.free(num_lin_w_f32);
        const num_lin_w = try eng.makeWeightFromF32(num_lin_w_f32, cfg.cell_channels, 2 * cfg.num_frequencies, diag);
        errdefer num_lin_w.deinit();
        const num_lin_b = (try store.readF32Alloc(allocator, "row_embedding.cell_embedding.num_lin.bias")).data;
        errdefer allocator.free(num_lin_b);
        const cat_lin_w_f32 = (try store.readF32Alloc(allocator, "row_embedding.cell_embedding.cat_lin.weight")).data;
        defer allocator.free(cat_lin_w_f32);
        const cat_lin_w = try eng.makeWeightFromF32(cat_lin_w_f32, cfg.cell_channels, 2 * cfg.num_frequencies, diag);
        errdefer cat_lin_w.deinit();
        const cat_lin_b = (try store.readF32Alloc(allocator, "row_embedding.cell_embedding.cat_lin.bias")).data;
        errdefer allocator.free(cat_lin_b);
        const nan_lin_w = (try store.readF32Alloc(allocator, "row_embedding.cell_embedding.nan_lin.weight")).data;
        errdefer allocator.free(nan_lin_w);

        const row_y_key = if (cfg.max_classes > 0) "row_embedding.y_emb.weight" else "row_embedding.y_lin.weight";
        const row_y_w = (try store.readF32Alloc(allocator, row_y_key)).data;
        errdefer allocator.free(row_y_w);
        const readout_token_gpu = try eng.loadF32Tensor(&store, "row_embedding.readout_token", diag);
        errdefer readout_token_gpu.deinit();

        const col_blocks = try allocator.alloc(ColBlock, cfg.num_embedding_layers);
        var cb_loaded: usize = 0;
        errdefer {
            for (col_blocks[0..cb_loaded]) |b| b.deinit(allocator);
            allocator.free(col_blocks);
        }
        for (0..cfg.num_embedding_layers) |i| {
            var b1: [160]u8 = undefined;
            var b2: [160]u8 = undefined;
            var b3: [160]u8 = undefined;
            const ind_pts = try eng.loadF32Tensor(&store, std.fmt.bufPrint(&b1, "row_embedding.col_blocks.{d}.inducing_points", .{i}) catch unreachable, diag);
            errdefer ind_pts.deinit();
            const ind_blk = try loadKumoBlock(allocator, eng, &store, std.fmt.bufPrint(&b2, "row_embedding.col_blocks.{d}.inducing_block", .{i}) catch unreachable, false, diag);
            errdefer ind_blk.deinit(allocator);
            const out_blk = try loadKumoBlock(allocator, eng, &store, std.fmt.bufPrint(&b3, "row_embedding.col_blocks.{d}.output_block", .{i}) catch unreachable, false, diag);
            col_blocks[i] = .{ .inducing_points = ind_pts, .inducing_block = ind_blk, .output_block = out_blk };
            cb_loaded += 1;
        }

        const row_blocks = try allocator.alloc(KumoBlock, cfg.num_embedding_layers);
        var rb_loaded: usize = 0;
        errdefer {
            for (row_blocks[0..rb_loaded]) |b| b.deinit(allocator);
            allocator.free(row_blocks);
        }
        for (0..cfg.num_embedding_layers) |i| {
            var b1: [160]u8 = undefined;
            const fold_self = (i < cfg.num_embedding_layers - 1);
            row_blocks[i] = try loadKumoBlock(allocator, eng, &store, std.fmt.bufPrint(&b1, "row_embedding.row_blocks.{d}", .{i}) catch unreachable, fold_self, diag);
            rb_loaded += 1;
        }
        const row_norm = try eng.loadF32Tensor(&store, "row_embedding.norm.weight", diag);
        errdefer row_norm.deinit();

        const icl_y_key = if (cfg.max_classes > 0) "icl_block.y_emb.weight" else "icl_block.y_lin.weight";
        const icl_y_w = (try store.readF32Alloc(allocator, icl_y_key)).data;
        errdefer allocator.free(icl_y_w);

        const icl_layers = try allocator.alloc(KumoBlock, cfg.num_icl_layers);
        var il_loaded: usize = 0;
        errdefer {
            for (icl_layers[0..il_loaded]) |b| b.deinit(allocator);
            allocator.free(icl_layers);
        }
        for (0..cfg.num_icl_layers) |i| {
            var b1: [160]u8 = undefined;
            icl_layers[i] = try loadKumoBlock(allocator, eng, &store, std.fmt.bufPrint(&b1, "icl_block.layers.{d}", .{i}) catch unreachable, false, diag);
            il_loaded += 1;
        }
        const icl_norm = try eng.loadF32Tensor(&store, "icl_block.norm.weight", diag);
        errdefer icl_norm.deinit();
        const icl_head0 = try eng.loadLinear(&store, "icl_block.head.0.weight", "icl_block.head.0.bias", diag);
        errdefer icl_head0.deinit();
        const icl_head2 = try eng.loadLinear(&store, "icl_block.head.2.weight", "icl_block.head.2.bias", diag);

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .num_freq = num_freq,
            .cat_freq = cat_freq,
            .num_lin_w = num_lin_w,
            .num_lin_b = num_lin_b,
            .cat_lin_w = cat_lin_w,
            .cat_lin_b = cat_lin_b,
            .nan_lin_w = nan_lin_w,
            .row_y_w = row_y_w,
            .readout_token_gpu = readout_token_gpu,
            .col_blocks = col_blocks,
            .row_blocks = row_blocks,
            .row_norm = row_norm,
            .icl_y_w = icl_y_w,
            .icl_layers = icl_layers,
            .icl_norm = icl_norm,
            .icl_head0 = icl_head0,
            .icl_head2 = icl_head2,
        };
    }

    pub fn deinit(self: *Model) void {
        self.allocator.free(self.num_freq);
        self.allocator.free(self.cat_freq);
        self.num_lin_w.deinit();
        self.allocator.free(self.num_lin_b);
        self.cat_lin_w.deinit();
        self.allocator.free(self.cat_lin_b);
        self.allocator.free(self.nan_lin_w);
        self.allocator.free(self.row_y_w);
        self.readout_token_gpu.deinit();
        for (self.col_blocks) |b| b.deinit(self.allocator);
        self.allocator.free(self.col_blocks);
        for (self.row_blocks) |b| b.deinit(self.allocator);
        self.allocator.free(self.row_blocks);
        self.row_norm.deinit();
        self.allocator.free(self.icl_y_w);
        for (self.icl_layers) |b| b.deinit(self.allocator);
        self.allocator.free(self.icl_layers);
        self.icl_norm.deinit();
        self.icl_head0.deinit();
        self.icl_head2.deinit();
        self.* = undefined;
    }

    pub fn outDim(self: *const Model) usize {
        return if (self.cfg.max_classes > 0) self.cfg.max_classes else self.cfg.num_quantiles;
    }

    /// Raw forward pass matching `_KumoTabular.forward(x, y_train, categorical_mask)`.
    pub fn forwardRaw(
        self: *const Model,
        eng: *compute.Engine,
        x_all: []const f32,
        y_train: []const f32,
        cat_mask_opt: ?[]const bool,
        n_train: usize,
        n_test: usize,
        n_features: usize,
        diag: *metal.Diag,
    ) ![]f32 {
        const R = n_train + n_test;
        const C = n_features;
        const G = self.cfg.group_size;
        const F = self.cfg.num_frequencies;
        const F2 = 2 * F;
        const K = self.cfg.num_readout_tokens;
        const cell_D = self.cfg.cell_channels;
        const icl_D = self.cfg.icl_channels;
        const M_ind = self.cfg.num_inducing_points;
        const KC = K + C;

        // 1. Compute per-column context nanmean
        const impute_mean = try self.allocator.alloc(f32, C);
        defer self.allocator.free(impute_mean);
        for (0..C) |c| {
            var s: f64 = 0.0;
            var cnt: usize = 0;
            for (0..n_train) |r| {
                const v = x_all[r * C + c];
                if (!std.math.isNan(v)) {
                    s += @floatCast(v);
                    cnt += 1;
                }
            }
            impute_mean[c] = if (cnt > 0) @floatCast(s / @as(f64, @floatFromInt(cnt))) else 0.0;
        }

        // 2. Build CellEmbedding directly into buffer [R, K + C, cell_D] (parallel host Fourier + GPU GEMM, zero extra sync!)
        const buf = try eng.allocF32Uninit(R * KC * cell_D, diag);
        defer buf.deinit();
        const row_repr = try eng.allocF32Uninit(R * icl_D, diag);
        defer row_repr.deinit();
        {
            var has_cat = false;
            if (cat_mask_opt) |cm| {
                for (cm[0..C]) |flag| {
                    if (flag) {
                        has_cat = true;
                        break;
                    }
                }
            }

            const sum_num_buf = try eng.allocF32Uninit(R * C * F2, diag);
            defer sum_num_buf.deinit();
            const sum_cat_buf: ?metal.Buffer = if (has_cat) try eng.allocF32Uninit(R * C * F2, diag) else null;
            defer if (sum_cat_buf) |scb| scb.deinit();
            const cell_out = try eng.allocF32Uninit(R * C * cell_D, diag);
            defer cell_out.deinit();
            const ro_buf = try eng.allocF32Uninit(R * K * cell_D, diag);
            defer ro_buf.deinit();

            var shifts: [8]usize = undefined;
            for (0..G) |g| shifts[g] = (@as(usize, 1) << @intCast(g)) - 1;

            const EmbCtx = struct {
                self_m: *const Model,
                x_all: []const f32,
                y_train: []const f32,
                impute_mean: []const f32,
                cat_mask_opt: ?[]const bool,
                sum_num: []f32,
                sum_cat: ?[]f32,
                cell_out: []f32,
                shifts: [8]usize,
                n_train: usize,
                C: usize,
                G: usize,
                F: usize,
                F2: usize,
                cell_D: usize,
            };
            eng.pool.parallelFor(R, 8, EmbCtx{
                .self_m = self,
                .x_all = x_all,
                .y_train = y_train,
                .impute_mean = impute_mean,
                .cat_mask_opt = cat_mask_opt,
                .sum_num = sum_num_buf.slice(f32),
                .sum_cat = if (sum_cat_buf) |scb| scb.slice(f32) else null,
                .cell_out = cell_out.slice(f32),
                .shifts = shifts,
                .n_train = n_train,
                .C = C,
                .G = G,
                .F = F,
                .F2 = F2,
                .cell_D = cell_D,
            }, struct {
                fn run(ctx: EmbCtx, r0: usize, r1: usize) void {
                    const m = ctx.self_m;
                    for (r0..r1) |r| {
                        const is_tr = r < ctx.n_train;
                        var y_cls: usize = 0;
                        var y_val: f32 = 0.0;
                        if (is_tr) {
                            if (m.cfg.max_classes > 0) {
                                y_cls = @min(m.cfg.max_classes - 1, @as(usize, @intFromFloat(@max(0.0, @round(ctx.y_train[r])))));
                            } else {
                                y_val = ctx.y_train[r];
                            }
                        }

                        for (0..ctx.C) |c| {
                            const rc = r * ctx.C + c;
                            const sn = ctx.sum_num[rc * ctx.F2 .. (rc + 1) * ctx.F2];
                            @memset(sn, 0.0);
                            const sc_opt: ?[]f32 = if (ctx.sum_cat) |sc_all| sc_all[rc * ctx.F2 .. (rc + 1) * ctx.F2] else null;
                            if (sc_opt) |sc| @memset(sc, 0.0);

                            var num_cnt: usize = 0;
                            var cat_cnt: usize = 0;
                            var miss: [8]f32 = @splat(0.0);

                            for (0..ctx.G) |g| {
                                const sc_col = (c + ctx.shifts[g]) % ctx.C;
                                const raw = ctx.x_all[r * ctx.C + sc_col];
                                const is_nan = std.math.isNan(raw);
                                if (is_nan) miss[g] = 1.0;
                                const v: f32 = if (is_nan) ctx.impute_mean[sc_col] else raw;
                                const is_cat = if (ctx.cat_mask_opt) |cm| cm[sc_col] else false;
                                const freq = if (is_cat) m.cat_freq[g * ctx.F .. (g + 1) * ctx.F] else m.num_freq[g * ctx.F .. (g + 1) * ctx.F];
                                const acc = if (is_cat) sc_opt.? else sn;
                                if (is_cat) cat_cnt += 1 else num_cnt += 1;
                                for (0..ctx.F) |fi| {
                                    const ang = v * freq[fi];
                                    acc[fi] += @sin(ang);
                                    acc[ctx.F + fi] += @cos(ang);
                                }
                            }

                            const out_vec = ctx.cell_out[rc * ctx.cell_D .. (rc + 1) * ctx.cell_D];
                            const nc_f: f32 = @floatFromInt(num_cnt);
                            const cc_f: f32 = @floatFromInt(cat_cnt);
                            for (0..ctx.cell_D) |d| {
                                var val: f32 = nc_f * m.num_lin_b[d] + cc_f * m.cat_lin_b[d];
                                for (0..ctx.G) |g| {
                                    if (miss[g] != 0.0) val += m.nan_lin_w[d * ctx.G + g];
                                }
                                if (is_tr) {
                                    if (m.cfg.max_classes > 0) {
                                        val += m.row_y_w[y_cls * ctx.cell_D + d];
                                    } else {
                                        val += y_val * m.row_y_w[d];
                                    }
                                }
                                out_vec[d] = val;
                            }
                        }
                    }
                }
            }.run);

            try eng.gemm(sum_num_buf, self.num_lin_w, null, cell_out, R * C, true, diag);
            if (sum_cat_buf) |scb| {
                try eng.gemm(scb, self.cat_lin_w, null, cell_out, R * C, true, diag);
            }
            try eng.broadcastRows(self.readout_token_gpu, ro_buf, R, K, cell_D, diag);
            try eng.concat3dTokens(ro_buf, cell_out, buf, R, K, C, cell_D, diag);

            // 3. Interleaved Column + Row Encoder (same command buffer, zero sync, tight scratch!)
            const max_nq_emb = @max(@max(C * M_ind, C * R), R * KC);
            const max_nkv_emb = @max(@max(C * n_train, C * M_ind), R * KC);
            const emb_sc = try KumoScratch.init(eng, max_nq_emb, max_nkv_emb, cell_D, self.cfg.num_embedding_heads, cell_D * 2, false, true, diag);
            defer emb_sc.deinit();

            const col_buf = try eng.allocF32Uninit(C * R * cell_D, diag);
            defer col_buf.deinit();
            const ind_buf = try eng.allocF32Uninit(C * M_ind * cell_D, diag);
            defer ind_buf.deinit();
            const h_buf = try eng.allocF32Uninit(C * M_ind * cell_D, diag);
            defer h_buf.deinit();
            const kv_train = try eng.allocF32Uninit(C * n_train * cell_D, diag);
            defer kv_train.deinit();
            const readout_out = try eng.allocF32Uninit(R * K * cell_D, diag);
            defer readout_out.deinit();

            const n_layers = self.cfg.num_embedding_layers;
            for (0..n_layers) |li| {
                const cblk = self.col_blocks[li];
                const rblk = self.row_blocks[li];
                const is_last = (li == n_layers - 1);

                // Zero-sync GPU column extract + inducing_points broadcast
                try eng.extractKumoCol(buf, col_buf, kv_train, R, C, K, n_train, cell_D, diag);
                try eng.broadcastRows(cblk.inducing_points, ind_buf, C, M_ind, cell_D, diag);

                // Col inducing_block: Q = ind_buf [C, M_ind, D], KV = kv_train [C, n_train, D]
                try runKumoBlock(eng, cblk.inducing_block, ind_buf, kv_train, h_buf, C, M_ind, n_train, cell_D, self.cfg.num_embedding_heads, false, n_train, self.cfg.num_embedding_heads, &emb_sc, diag);
                // Col output_block: Q = col_buf [C, R, D], KV = h_buf [C, M_ind, D]
                try runKumoBlock(eng, cblk.output_block, col_buf, h_buf, col_buf, C, R, M_ind, cell_D, self.cfg.num_embedding_heads, false, M_ind, self.cfg.num_embedding_heads, &emb_sc, diag);

                // Zero-sync GPU scatter back to buf[:, K:K+C, :]
                try eng.scatterKumoCol(col_buf, buf, R, C, K, cell_D, diag);

                // Row block: if last, query only readout tokens [R, K, cell_D]
                if (is_last) {
                    try eng.slice3dPrefix(buf, readout_out, R, KC, K, cell_D, diag);
                    try runKumoBlock(eng, rblk, readout_out, buf, readout_out, R, K, KC, cell_D, self.cfg.num_embedding_heads, true, KC, self.cfg.num_embedding_heads, &emb_sc, diag);
                } else {
                    try runKumoBlock(eng, rblk, buf, null, buf, R, KC, KC, cell_D, self.cfg.num_embedding_heads, true, KC, self.cfg.num_embedding_heads, &emb_sc, diag);
                }
            }

            // Final row RMSNorm on [R * K, cell_D] -> flattened [R, K * cell_D] = [R, icl_D]
            try eng.rmsNorm(readout_out, self.row_norm, row_repr, R * K, cell_D, FLT_EPS, diag);
            try eng.sync(diag);
        }

        // 4. ICL Block
        {
            const rr = row_repr.slice(f32);
            for (0..n_train) |r| {
                const off = r * icl_D;
                if (self.cfg.max_classes > 0) {
                    const yc = @min(self.cfg.max_classes - 1, @as(usize, @intFromFloat(@max(0.0, @round(y_train[r])))));
                    for (0..icl_D) |d| rr[off + d] += self.icl_y_w[yc * icl_D + d];
                } else {
                    const yv = y_train[r];
                    for (0..icl_D) |d| rr[off + d] += yv * self.icl_y_w[d];
                }
            }
        }

        const out_dim = self.outDim();
        const result = try self.allocator.alloc(f32, n_test * out_dim);
        errdefer self.allocator.free(result);
        {
            const kv_heads_q = self.cfg.num_icl_kv_heads_for_query;
            const use_gqa = kv_heads_q < self.cfg.num_icl_heads;
            const icl_sc = try KumoScratch.init(eng, R, n_train, icl_D, self.cfg.num_icl_heads, icl_D * 2, use_gqa, false, diag);
            defer icl_sc.deinit();
            const n_icl = self.cfg.num_icl_layers;

            const test_in = row_repr.sub(n_train * icl_D * @sizeOf(f32), n_test * icl_D * @sizeOf(f32));
            const test_out = try eng.allocF32Uninit(n_test * icl_D, diag);
            defer test_out.deinit();

            for (0..n_icl) |li| {
                const blk = self.icl_layers[li];
                const is_last = (li == n_icl - 1);
                if (!use_gqa) {
                    if (is_last) {
                        const ctx_in = row_repr.sub(0, n_train * icl_D * @sizeOf(f32));
                        try runKumoBlock(eng, blk, test_in, ctx_in, test_out, 1, n_test, n_train, icl_D, self.cfg.num_icl_heads, false, n_train, self.cfg.num_icl_heads, &icl_sc, diag);
                    } else {
                        const ctx_in = row_repr.sub(0, n_train * icl_D * @sizeOf(f32));
                        try runKumoBlock(eng, blk, row_repr, ctx_in, row_repr, 1, R, n_train, icl_D, self.cfg.num_icl_heads, false, n_train, self.cfg.num_icl_heads, &icl_sc, diag);
                    }
                } else {
                    try runKumoIclGqaBlock(eng, blk, row_repr, test_out, n_train, n_test, icl_D, self.cfg.num_icl_heads, kv_heads_q, is_last, &icl_sc, diag);
                }
            }

            const t_norm = try eng.allocF32Uninit(n_test * icl_D, diag);
            defer t_norm.deinit();
            try eng.rmsNorm(test_out, self.icl_norm, t_norm, n_test, icl_D, FLT_EPS, diag);

            const hid = try eng.allocF32Uninit(n_test * (icl_D * 2), diag);
            defer hid.deinit();
            try eng.linearGelu(t_norm, self.icl_head0, hid, n_test, diag);

            const out_buf = try eng.allocF32Uninit(n_test * out_dim, diag);
            defer out_buf.deinit();
            try eng.linear(hid, self.icl_head2, out_buf, n_test, false, diag);
            try eng.sync(diag);
            @memcpy(result, out_buf.slice(f32)[0 .. n_test * out_dim]);
        }

        return result;
    }
};

/// Kumo default numerical preprocessing: train-only f64 standardize (eps=1e-6), clip(-100,100), log sigma-clip (4.0).
pub fn preprocessFeatures(
    allocator: Allocator,
    x_train: []const f32,
    x_test: []const f32,
    n_train: usize,
    n_test: usize,
    n_features: usize,
    cat_mask: ?[]const bool,
) ![]f32 {
    const T = n_train + n_test;
    const out = try allocator.alloc(f32, T * n_features);
    for (0..n_features) |c| {
        const is_cat = if (cat_mask) |cm| cm[c] else false;
        if (is_cat) {
            for (0..n_train) |r| out[r * n_features + c] = x_train[r * n_features + c];
            for (0..n_test) |r| out[(n_train + r) * n_features + c] = x_test[r * n_features + c];
            continue;
        }
        var sum: f64 = 0.0;
        var cnt: usize = 0;
        for (0..n_train) |r| {
            const v = x_train[r * n_features + c];
            if (!std.math.isNan(v) and std.math.isFinite(v)) {
                sum += @floatCast(v);
                cnt += 1;
            }
        }
        const mean: f64 = if (cnt > 0) sum / @as(f64, @floatFromInt(cnt)) else 0.0;
        var vsum: f64 = 0.0;
        for (0..n_train) |r| {
            const v = x_train[r * n_features + c];
            if (!std.math.isNan(v) and std.math.isFinite(v)) {
                const d = @as(f64, @floatCast(v)) - mean;
                vsum += d * d;
            }
        }
        const denom: f64 = (if (cnt > 1) @sqrt(vsum / @as(f64, @floatFromInt(cnt - 1))) else 1.0) + 1e-6;
        for (0..T) |r| {
            const raw = if (r < n_train) x_train[r * n_features + c] else x_test[(r - n_train) * n_features + c];
            if (std.math.isNan(raw) or !std.math.isFinite(raw)) {
                out[r * n_features + c] = std.math.nan(f32);
            } else {
                var z = std.math.clamp((@as(f64, @floatCast(raw)) - mean) / denom, -100.0, 100.0);
                // ClipSigma(threshold=4.0, method="log")
                if (@abs(z) > 4.0) {
                    const sgn: f64 = if (z < 0.0) -1.0 else 1.0;
                    z = sgn * (4.0 + @log(@abs(z) - 3.0));
                }
                out[r * n_features + c] = @floatCast(z);
            }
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
    cat_mask: ?[]const bool,
    n_train: usize,
    n_test: usize,
    n_features: usize,
    n_classes: usize,
    diag: *metal.Diag,
) ![]f32 {
    const x_all = try preprocessFeatures(model.allocator, x_train, x_test, n_train, n_test, n_features, cat_mask);
    defer model.allocator.free(x_all);

    const logits = try model.forwardRaw(eng, x_all, y_train, cat_mask, n_train, n_test, n_features, diag);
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
    cat_mask: ?[]const bool,
    n_train: usize,
    n_test: usize,
    n_features: usize,
    diag: *metal.Diag,
) ![]f32 {
    const x_all = try preprocessFeatures(model.allocator, x_train, x_test, n_train, n_test, n_features, cat_mask);
    defer model.allocator.free(x_all);

    var sum: f64 = 0.0;
    for (y_train[0..n_train]) |v| sum += @floatCast(v);
    const y_mean = sum / @as(f64, @floatFromInt(n_train));
    var vsum: f64 = 0.0;
    for (y_train[0..n_train]) |v| {
        const d = @as(f64, @floatCast(v)) - y_mean;
        vsum += d * d;
    }
    const y_std = @max(if (n_train > 1) @sqrt(vsum / @as(f64, @floatFromInt(n_train - 1))) else 1.0, 1e-8);
    const y_norm = try model.allocator.alloc(f32, n_train);
    defer model.allocator.free(y_norm);
    for (0..n_train) |i| y_norm[i] = @floatCast((@as(f64, @floatCast(y_train[i])) - y_mean) / y_std);

    const quantiles = try model.forwardRaw(eng, x_all, y_norm, cat_mask, n_train, n_test, n_features, diag);
    defer model.allocator.free(quantiles);

    const nq = model.outDim();
    const preds = try model.allocator.alloc(f32, n_test);
    for (0..n_test) |r| {
        const qrow = quantiles[r * nq .. (r + 1) * nq];
        var qsum: f64 = 0.0;
        for (qrow) |qv| qsum += @floatCast(qv);
        preds[r] = @floatCast((qsum / @as(f64, @floatFromInt(nq))) * y_std + y_mean);
    }
    return preds;
}

// ============================================================================
// Internal Block Loader & Forward Helpers
// ============================================================================

const KumoScratch = struct {
    q_norm: metal.Buffer, // Act (FP16 when --f16)
    kv_norm: metal.Buffer, // Act
    q: metal.Buffer, // FP32
    k: metal.Buffer, // FP32
    v: metal.Buffer, // FP32
    qkv_tmp: metal.Buffer, // FP32 [max(3*max_nq if need_qkv3, 2*max_nkv) * D]
    k_gqa: ?metal.Buffer, // FP32 (GQA only)
    v_gqa: ?metal.Buffer, // FP32 (GQA only)
    attn_out: metal.Buffer, // FP32
    proj_out: metal.Buffer, // FP32
    mlp_norm: metal.Buffer, // Act
    mlp_hid: metal.Buffer, // Act
    gate_hid: metal.Buffer, // FP32
    gate_out: metal.Buffer, // FP32

    fn init(eng: *compute.Engine, max_nq: usize, max_nkv: usize, D: usize, H: usize, d_ff: usize, need_gqa: bool, need_qkv3: bool, diag: *metal.Diag) !KumoScratch {
        const q_n = max_nq * D;
        const kv_n = max_nkv * D;
        const qkv_n = @max(if (need_qkv3) 3 * q_n else 0, 2 * kv_n);
        return .{
            .q_norm = try eng.allocActUninit(q_n, diag),
            .kv_norm = try eng.allocActUninit(kv_n, diag),
            .q = try eng.allocF32Uninit(q_n, diag),
            .k = try eng.allocF32Uninit(kv_n, diag),
            .v = try eng.allocF32Uninit(kv_n, diag),
            .qkv_tmp = try eng.allocF32Uninit(qkv_n, diag),
            .k_gqa = if (need_gqa) try eng.allocF32Uninit(kv_n, diag) else null,
            .v_gqa = if (need_gqa) try eng.allocF32Uninit(kv_n, diag) else null,
            .attn_out = try eng.allocF32Uninit(q_n, diag),
            .proj_out = try eng.allocF32Uninit(q_n, diag),
            .mlp_norm = try eng.allocActUninit(q_n, diag),
            .mlp_hid = try eng.allocActUninit(max_nq * d_ff, diag),
            .gate_hid = try eng.allocF32Uninit(max_nq * H * 64, diag),
            .gate_out = try eng.allocF32Uninit(q_n, diag),
        };
    }

    fn deinit(self: KumoScratch) void {
        self.q_norm.deinit();
        self.kv_norm.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.qkv_tmp.deinit();
        if (self.k_gqa) |b| b.deinit();
        if (self.v_gqa) |b| b.deinit();
        self.attn_out.deinit();
        self.proj_out.deinit();
        self.mlp_norm.deinit();
        self.mlp_hid.deinit();
        self.gate_hid.deinit();
        self.gate_out.deinit();
    }
};

fn runKumoBlock(
    eng: *compute.Engine,
    blk: KumoBlock,
    q_in: metal.Buffer,
    kv_in_opt: ?metal.Buffer,
    out: metal.Buffer,
    B: usize,
    Lq: usize,
    Lk: usize,
    D: usize,
    H: usize,
    use_rope: bool,
    key_len_for_scale: usize,
    Hkv: usize,
    sc: *const KumoScratch,
    diag: *metal.Diag,
) !void {
    const hd = D / H;
    const nq = B * Lq;
    const nkv = B * Lk;

    // 1. Pre-RMSNorm + Q/KV projection + Lean Theorem 1/2 fused post-ops
    const fused_un_gated_scale: ?metal.Buffer = if (blk.head_scale != null and blk.gate == null) blk.head_scale else null;
    if (kv_in_opt == null and blk.qkv_proj != null) {
        // Theorem 1: norm weights are pre-folded into qkv_proj -> 1 unweighted rmsNorm + 1 fused QKV GEMM
        try eng.rmsNormAct(q_in, null, sc.q_norm, nq, D, FLT_EPS, diag);
        try eng.linearActIn(sc.q_norm, blk.qkv_proj.?, sc.qkv_tmp, nq, false, diag);
        try eng.splitQkv(sc.qkv_tmp, sc.q, sc.k, sc.v, nq, D, diag);
        try eng.qRopeRmsNormScale(sc.k, null, B, Lk, Hkv, hd, use_rope, ROPE_THETA, true, QK_EPS, false, key_len_for_scale, diag);
        try eng.qRopeRmsNormScale(sc.q, fused_un_gated_scale, B, Lq, H, hd, use_rope, ROPE_THETA, true, QK_EPS, false, key_len_for_scale, diag);
    } else {
        try eng.rmsNormAct(q_in, blk.query_norm, sc.q_norm, nq, D, FLT_EPS, diag);
        try eng.linearActIn(sc.q_norm, blk.q_proj.?, sc.q, nq, false, diag);
        try eng.rmsNormAct(kv_in_opt orelse q_in, blk.kv_norm, sc.kv_norm, nkv, D, FLT_EPS, diag);
        try eng.linearActIn(sc.kv_norm, blk.kv_proj.?, sc.qkv_tmp, nkv, false, diag);
        // Theorem 2: fused split_kv + optional RoPE + head-wise QK-RMSNorm in 1 pass
        try eng.splitKvRopeRmsNorm(sc.qkv_tmp, sc.k, sc.v, B, Lk, Hkv, hd, use_rope, ROPE_THETA, true, QK_EPS, false, diag);
        try eng.qRopeRmsNormScale(sc.q, fused_un_gated_scale, B, Lq, H, hd, use_rope, ROPE_THETA, true, QK_EPS, false, key_len_for_scale, diag);
    }

    // 2. GatedLogScale only (un-gated LogScale was already fused into qRopeRmsNormScale!)
    if (blk.head_scale) |hs| {
        if (blk.gate) |g| {
            const n_heads_tot = nq * H;
            try eng.linearGelu(sc.q, g.fc0, sc.gate_hid, n_heads_tot, diag);
            try eng.linear(sc.gate_hid, g.fc2, sc.gate_out, n_heads_tot, false, diag);
            try eng.logScaleApply(sc.q, hs, sc.gate_out, nq, H, hd, key_len_for_scale, diag);
        }
    }

    // 5. SDPA + out_proj + fused Add+RMSNorm + FP16 AMP MLP
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    try eng.sdpaBatched(sc.q, sc.k, sc.v, sc.attn_out, B, Lq, Lk, H, Hkv, hd, scale, 0, diag);
    try eng.linear(sc.attn_out, blk.out_proj, sc.proj_out, nq, false, diag);
    if (out.ptr != q_in.ptr) try eng.copyF32(q_in, out, nq * D, diag);
    try eng.addRmsNormAct(out, sc.proj_out, blk.mlp_norm, sc.mlp_norm, nq, D, FLT_EPS, diag);
    try eng.linearActInOutGelu(sc.mlp_norm, blk.mlp_fc1, sc.mlp_hid, nq, diag);
    try eng.linearActIn(sc.mlp_hid, blk.mlp_fc2, out, nq, true, diag);
}

fn runKumoIclGqaBlock(
    eng: *compute.Engine,
    blk: KumoBlock,
    row_repr: metal.Buffer, // [R, D]
    test_out: metal.Buffer, // [n_test, D]
    n_train: usize,
    n_test: usize,
    D: usize,
    H: usize,
    kv_heads_q: usize,
    is_last: bool,
    sc: *const KumoScratch,
    diag: *metal.Diag,
) !void {
    const hd = D / H;
    const R = n_train + n_test;
    const ctx_buf = row_repr.sub(0, n_train * D * @sizeOf(f32));
    const tst_buf = row_repr.sub(n_train * D * @sizeOf(f32), n_test * D * @sizeOf(f32));

    // Project fused KV from key_value_norm(ctx) ONCE with all H heads (fused split + QK-RMSNorm)
    try eng.rmsNormAct(ctx_buf, blk.kv_norm, sc.kv_norm, n_train, D, FLT_EPS, diag);
    try eng.linearActIn(sc.kv_norm, blk.kv_proj.?, sc.qkv_tmp, n_train, false, diag);
    try eng.splitKvRopeRmsNorm(sc.qkv_tmp, sc.k, sc.v, 1, n_train, H, hd, false, 0.0, true, QK_EPS, false, diag);

    // Slice leading kv_heads_q heads for query rows (ZERO sync!)
    const gqa_w = kv_heads_q * hd;
    try eng.sliceKvHeads(sc.k, sc.k_gqa.?, n_train, D, gqa_w, diag);
    try eng.sliceKvHeads(sc.v, sc.v_gqa.?, n_train, D, gqa_w, diag);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    // Theorem 4 (kumo_gqa_batch_equiv): batch ctx+tst together for ALL row-wise ops; split ONLY SDPA!
    if (!is_last) {
        try eng.rmsNormAct(row_repr, blk.query_norm, sc.q_norm, R, D, FLT_EPS, diag);
        try eng.linearActIn(sc.q_norm, blk.q_proj.?, sc.q, R, false, diag);
        try eng.qRopeRmsNormScale(sc.q, blk.head_scale, 1, R, H, hd, false, 0.0, true, QK_EPS, false, n_train, diag);

        const q_ctx = sc.q.sub(0, n_train * D * @sizeOf(f32));
        const q_tst = sc.q.sub(n_train * D * @sizeOf(f32), n_test * D * @sizeOf(f32));
        const a_ctx = sc.attn_out.sub(0, n_train * D * @sizeOf(f32));
        const a_tst = sc.attn_out.sub(n_train * D * @sizeOf(f32), n_test * D * @sizeOf(f32));
        try eng.sdpaBatched(q_ctx, sc.k, sc.v, a_ctx, 1, n_train, n_train, H, H, hd, scale, 0, diag);
        try eng.sdpaBatched(q_tst, sc.k_gqa.?, sc.v_gqa.?, a_tst, 1, n_test, n_train, H, kv_heads_q, hd, scale, 0, diag);

        try eng.linear(sc.attn_out, blk.out_proj, sc.proj_out, R, false, diag);
        try eng.addRmsNormAct(row_repr, sc.proj_out, blk.mlp_norm, sc.mlp_norm, R, D, FLT_EPS, diag);
        try eng.linearActInOutGelu(sc.mlp_norm, blk.mlp_fc1, sc.mlp_hid, R, diag);
        try eng.linearActIn(sc.mlp_hid, blk.mlp_fc2, row_repr, R, true, diag);
    } else {
        try eng.rmsNormAct(tst_buf, blk.query_norm, sc.q_norm, n_test, D, FLT_EPS, diag);
        try eng.linearActIn(sc.q_norm, blk.q_proj.?, sc.q, n_test, false, diag);
        try eng.qRopeRmsNormScale(sc.q, blk.head_scale, 1, n_test, H, hd, false, 0.0, true, QK_EPS, false, n_train, diag);
        try eng.sdpaBatched(sc.q, sc.k_gqa.?, sc.v_gqa.?, sc.attn_out, 1, n_test, n_train, H, kv_heads_q, hd, scale, 0, diag);
        try eng.linear(sc.attn_out, blk.out_proj, sc.proj_out, n_test, false, diag);
        try eng.copyF32(tst_buf, test_out, n_test * D, diag);
        try eng.addRmsNormAct(test_out, sc.proj_out, blk.mlp_norm, sc.mlp_norm, n_test, D, FLT_EPS, diag);
        try eng.linearActInOutGelu(sc.mlp_norm, blk.mlp_fc1, sc.mlp_hid, n_test, diag);
        try eng.linearActIn(sc.mlp_hid, blk.mlp_fc2, test_out, n_test, true, diag);
    }
}

fn loadKumoBlock(allocator: Allocator, eng: *compute.Engine, store: *const st.Store, prefix: []const u8, fold_self_qkv: bool, diag: *metal.Diag) !KumoBlock {
    var k1: [192]u8 = undefined;
    var k2: [192]u8 = undefined;

    // Split or fold qkv_lin [3D, D] (Lean Theorem 1: fold distinct query_norm & kv_norm weights for self-attn!)
    const qkv_wk = std.fmt.bufPrint(&k1, "{s}.attn.qkv_lin.weight", .{prefix}) catch unreachable;
    const qkv_bk = std.fmt.bufPrint(&k2, "{s}.attn.qkv_lin.bias", .{prefix}) catch unreachable;
    const winfo = store.get(qkv_wk) orelse return error.TensorNotFound;
    const D = winfo.shape[1];
    const full_w = try std.heap.smp_allocator.alloc(f32, 3 * D * D);
    defer std.heap.smp_allocator.free(full_w);
    _ = try store.readF32Into(qkv_wk, full_w);

    var full_b: ?[]f32 = null;
    defer if (full_b) |fb| std.heap.smp_allocator.free(fb);
    if (store.has(qkv_bk)) {
        full_b = try std.heap.smp_allocator.alloc(f32, 3 * D);
        _ = try store.readF32Into(qkv_bk, full_b.?);
    }

    var query_norm: ?metal.Buffer = null;
    errdefer if (query_norm) |b| b.deinit();
    var kv_norm: ?metal.Buffer = null;
    errdefer if (kv_norm) |b| b.deinit();
    var qkv_proj: ?compute.Linear = null;
    errdefer if (qkv_proj) |l| l.deinit();
    var q_proj: ?compute.Linear = null;
    errdefer if (q_proj) |l| l.deinit();
    var kv_proj: ?compute.Linear = null;
    errdefer if (kv_proj) |l| l.deinit();

    if (fold_self_qkv) {
        const qn_host = try std.heap.smp_allocator.alloc(f32, D);
        defer std.heap.smp_allocator.free(qn_host);
        const kn_host = try std.heap.smp_allocator.alloc(f32, D);
        defer std.heap.smp_allocator.free(kn_host);
        _ = try store.readF32Into(std.fmt.bufPrint(&k1, "{s}.query_norm.weight", .{prefix}) catch unreachable, qn_host);
        _ = try store.readF32Into(std.fmt.bufPrint(&k2, "{s}.key_value_norm.weight", .{prefix}) catch unreachable, kn_host);
        for (0..D) |r| {
            for (0..D) |c| {
                full_w[r * D + c] = @floatCast(@as(f64, full_w[r * D + c]) * @as(f64, qn_host[c]));
            }
        }
        for (D..3 * D) |r| {
            for (0..D) |c| {
                full_w[r * D + c] = @floatCast(@as(f64, full_w[r * D + c]) * @as(f64, kn_host[c]));
            }
        }
        const wqkv = try eng.makeWeightFromF32(full_w, 3 * D, D, diag);
        errdefer wqkv.deinit();
        var bqkv: ?metal.Buffer = null;
        if (full_b) |fb| {
            const bbuf = try eng.allocF32Uninit(3 * D, diag);
            @memcpy(bbuf.slice(f32)[0 .. 3 * D], fb);
            bqkv = bbuf;
        }
        qkv_proj = .{ .w = wqkv, .b = bqkv };
    } else {
        query_norm = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.query_norm.weight", .{prefix}) catch unreachable, diag);
        kv_norm = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k2, "{s}.key_value_norm.weight", .{prefix}) catch unreachable, diag);

        const wq = try eng.makeWeightFromF32(full_w[0 .. D * D], D, D, diag);
        errdefer wq.deinit();
        var bq: ?metal.Buffer = null;
        if (full_b) |fb| {
            const bbuf = try eng.allocF32Uninit(D, diag);
            @memcpy(bbuf.slice(f32)[0..D], fb[0..D]);
            bq = bbuf;
        }
        errdefer if (bq) |b| b.deinit();
        q_proj = .{ .w = wq, .b = bq };

        const wkv = try eng.makeWeightFromF32(full_w[D * D .. 3 * D * D], 2 * D, D, diag);
        errdefer wkv.deinit();
        var bkv: ?metal.Buffer = null;
        if (full_b) |fb| {
            const bbuf = try eng.allocF32Uninit(2 * D, diag);
            @memcpy(bbuf.slice(f32)[0 .. 2 * D], fb[D .. 3 * D]);
            bkv = bbuf;
        }
        kv_proj = .{ .w = wkv, .b = bkv };
    }

    const out_proj = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.attn.out_lin.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.attn.out_lin.bias", .{prefix}) catch unreachable,
        diag,
    );
    errdefer out_proj.deinit();

    // Optional LogScale / GatedLogScale (check canonical and raw .sdpa. keys)
    var head_scale: ?metal.Buffer = null;
    errdefer if (head_scale) |hs| hs.deinit();
    var gate: ?GateMlp = null;
    errdefer if (gate) |g| g.deinit();

    const qs_pref_canon = std.fmt.bufPrint(&k1, "{s}.attn.query_scaling", .{prefix}) catch unreachable;
    var k_alt: [192]u8 = undefined;
    const qs_pref: ?[]const u8 = if (store.has(std.fmt.bufPrint(&k2, "{s}.head_scale", .{qs_pref_canon}) catch unreachable))
        qs_pref_canon
    else blk: {
        const alt = std.fmt.bufPrint(&k_alt, "{s}.attn.sdpa.query_scaling", .{prefix}) catch unreachable;
        break :blk if (store.has(std.fmt.bufPrint(&k2, "{s}.head_scale", .{alt}) catch unreachable)) alt else null;
    };

    if (qs_pref) |qp| {
        const hs_key = std.fmt.bufPrint(&k2, "{s}.head_scale", .{qp}) catch unreachable;
        head_scale = try eng.loadF32Tensor(store, hs_key, diag);
        _ = allocator;

        var g0w: [224]u8 = undefined;
        var g0b: [224]u8 = undefined;
        var g2w: [224]u8 = undefined;
        var g2b: [224]u8 = undefined;
        const g0w_k = std.fmt.bufPrint(&g0w, "{s}.gate.0.weight", .{qp}) catch unreachable;
        if (store.has(g0w_k)) {
            const fc0 = try eng.loadLinear(store, g0w_k, std.fmt.bufPrint(&g0b, "{s}.gate.0.bias", .{qp}) catch unreachable, diag);
            errdefer fc0.deinit();
            const fc2 = try eng.loadLinear(store, std.fmt.bufPrint(&g2w, "{s}.gate.2.weight", .{qp}) catch unreachable, std.fmt.bufPrint(&g2b, "{s}.gate.2.bias", .{qp}) catch unreachable, diag);
            gate = .{ .fc0 = fc0, .fc2 = fc2 };
        }
    }

    const mlp_norm = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.mlp.0.weight", .{prefix}) catch unreachable, diag);
    errdefer mlp_norm.deinit();
    const mlp_fc1 = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.mlp.1.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.mlp.1.bias", .{prefix}) catch unreachable,
        diag,
    );
    errdefer mlp_fc1.deinit();
    const mlp_fc2 = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.mlp.3.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.mlp.3.bias", .{prefix}) catch unreachable,
        diag,
    );

    return .{
        .query_norm = query_norm,
        .kv_norm = kv_norm,
        .qkv_proj = qkv_proj,
        .q_proj = q_proj,
        .kv_proj = kv_proj,
        .out_proj = out_proj,
        .head_scale = head_scale,
        .gate = gate,
        .mlp_norm = mlp_norm,
        .mlp_fc1 = mlp_fc1,
        .mlp_fc2 = mlp_fc2,
    };
}
