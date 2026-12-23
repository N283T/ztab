//! Pure-Zig + Apple Metal / SIMD CPU implementation of TabPFN v2.6 (Classifier & Regressor).
//!
//! Architecture (2D PerFeatureTransformer):
//!   0. Preprocessing: remove constant features, pad & group into `features_per_group=3`,
//!      NaN/Inf indicators (`-2, +2, +4`), train-mean imputation, TorchStandardScaler (ddof=1, clip [-100,100]),
//!      feature-group variance normalization (`sqrt(F / n_used)`), linear or 2-layer GELU MLP group embedder,
//!      pre-generated column positional embeddings (`[2000, 48] -> [192]`), target column embedding (`[2] -> [192]`),
//!      and prepend 64 learnable thinking rows.
//!   1. 24 Post-RMSNorm `TabPFNBlock` layers (`emsize=192, nhead=3, D=64, ff=384`):
//!      - Along-row self-attention across all `G + 1` columns + residual + RMSNorm
//!      - Along-column attention across all `R = 64 + n_train + n_test` rows
//!        (thinking+train rows use full 3-head MHA; test rows use MQA head-0 only!) + residual + RMSNorm
//!      - 2-layer GELU MLP (bias-free) + residual + RMSNorm
//!   2. `output_projection` (`192 -> 384 -> GELU -> 10` classes or `5000` bar-distribution buckets)
//!      evaluated on the target column of test rows `[64 + n_train .. R]`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const compute = @import("compute.zig");
const metal = @import("metal.zig");
const st = @import("safetensors.zig");

const RMS_EPS: f32 = std.math.floatEps(f32);

pub const Config = struct {
    max_num_classes: usize = 10, // >0 = multiclass, 0 = regression
    num_buckets: usize = 5000,
    emsize: usize = 192,
    nlayers: usize = 24,
    nhead: usize = 3,
    features_per_group: usize = 3,
    num_thinking_rows: usize = 64,
    is_mlp_encoder: bool = false,
};

const Block = struct {
    // Along-row (feature) attention
    row_q: compute.Linear,
    row_k: compute.Linear,
    row_v: compute.Linear,
    row_o: compute.Linear,
    ln_mha1: metal.Buffer,
    // Along-column (cell/sample) attention
    col_q: compute.Linear,
    col_k: compute.Linear,
    col_v: compute.Linear,
    col_o: compute.Linear,
    ln_mha2: metal.Buffer,
    // MLP
    mlp0: compute.Linear,
    mlp2: compute.Linear,
    ln_mlp: metal.Buffer,

    fn deinit(self: Block) void {
        self.row_q.deinit();
        self.row_k.deinit();
        self.row_v.deinit();
        self.row_o.deinit();
        self.ln_mha1.deinit();
        self.col_q.deinit();
        self.col_k.deinit();
        self.col_v.deinit();
        self.col_o.deinit();
        self.ln_mha2.deinit();
        self.mlp0.deinit();
        self.mlp2.deinit();
        self.ln_mlp.deinit();
    }
};

pub const Model = struct {
    allocator: Allocator,
    cfg: Config,
    // Feature group embedder: either single linear (enc0, enc2=null) or 2-layer GELU MLP (enc0 + enc2)
    feat_enc0: compute.Linear,
    feat_enc2: ?compute.Linear = null,
    // Pre-generated column embeddings [2000, 48] + projection [192, 48]
    pre_col_emb: []f32,
    pre_col_rows: usize,
    pre_col_dim: usize,
    col_pos_w: []f32, // [192, 48]
    col_pos_b: []f32, // [192]
    // Target embedder [192, 2] + bias [192]
    target_w: []f32,
    target_b: []f32,
    // Thinking rows [64, 192]
    thinking_rows: []f32,
    // 24 2D Transformer blocks
    blocks: []Block,
    // Output projection: Linear(192->384) + GELU + Linear(384->out_dim)
    out0: compute.Linear,
    out2: compute.Linear,
    // Regression borders [5001] (empty for classifier)
    reg_borders: []f32 = &.{},

    pub fn load(allocator: Allocator, eng: *compute.Engine, path: []const u8, diag: *metal.Diag) !Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        var cfg: Config = .{};
        if (store.getMeta("config")) |cfg_json| {
            if (std.json.parseFromSlice(std.json.Value, allocator, cfg_json, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    const obj = parsed.value.object;
                    if (obj.get("max_num_classes")) |v| if (v == .integer) {
                        cfg.max_num_classes = @intCast(v.integer);
                    };
                    if (obj.get("num_buckets")) |v| if (v == .integer) {
                        cfg.num_buckets = @intCast(v.integer);
                    };
                    if (obj.get("emsize")) |v| if (v == .integer) {
                        cfg.emsize = @intCast(v.integer);
                    };
                    if (obj.get("nlayers")) |v| if (v == .integer) {
                        cfg.nlayers = @intCast(v.integer);
                    };
                    if (obj.get("nhead")) |v| if (v == .integer) {
                        cfg.nhead = @intCast(v.integer);
                    };
                    if (obj.get("features_per_group")) |v| if (v == .integer) {
                        cfg.features_per_group = @intCast(v.integer);
                    };
                    if (obj.get("num_thinking_rows")) |v| if (v == .integer) {
                        cfg.num_thinking_rows = @intCast(v.integer);
                    };
                    if (obj.get("encoder_type")) |v| if (v == .string) {
                        cfg.is_mlp_encoder = std.mem.eql(u8, v.string, "mlp");
                    };
                }
            } else |_| {}
        }

        var feat_enc0: compute.Linear = undefined;
        var feat_enc2: ?compute.Linear = null;
        if (store.has("feature_group_embedder.0.weight")) {
            cfg.is_mlp_encoder = true;
            feat_enc0 = try eng.loadLinear(&store, "feature_group_embedder.0.weight", null, diag);
            errdefer feat_enc0.deinit();
            feat_enc2 = try eng.loadLinear(&store, "feature_group_embedder.2.weight", null, diag);
        } else {
            cfg.is_mlp_encoder = false;
            feat_enc0 = try eng.loadLinear(&store, "feature_group_embedder.weight", null, diag);
        }
        errdefer {
            feat_enc0.deinit();
            if (feat_enc2) |e2| e2.deinit();
        }

        const pce = try store.readF32Alloc(allocator, "pre_generated_column_embeddings");
        errdefer allocator.free(pce.data);
        const col_pos_w = (try store.readF32Alloc(allocator, "feature_positional_embedding_embeddings.weight")).data;
        errdefer allocator.free(col_pos_w);
        const col_pos_b = (try store.readF32Alloc(allocator, "feature_positional_embedding_embeddings.bias")).data;
        errdefer allocator.free(col_pos_b);

        const target_w = (try store.readF32Alloc(allocator, "target_embedder.weight")).data;
        errdefer allocator.free(target_w);
        const target_b = (try store.readF32Alloc(allocator, "target_embedder.bias")).data;
        errdefer allocator.free(target_b);

        const thinking_rows = (try store.readF32Alloc(allocator, "add_thinking_rows.row_token_values_TE")).data;
        errdefer allocator.free(thinking_rows);

        const blocks = try allocator.alloc(Block, cfg.nlayers);
        var loaded: usize = 0;
        errdefer {
            for (blocks[0..loaded]) |b| b.deinit();
            allocator.free(blocks);
        }
        for (0..cfg.nlayers) |i| {
            var k: [160]u8 = undefined;
            const rq = try eng.loadLinear(&store, std.fmt.bufPrint(&k, "blocks.{d}.per_sample_attention_between_features.q_projection.weight", .{i}) catch unreachable, null, diag);
            errdefer rq.deinit();
            const rk = try eng.loadLinear(&store, std.fmt.bufPrint(&k, "blocks.{d}.per_sample_attention_between_features.k_projection.weight", .{i}) catch unreachable, null, diag);
            errdefer rk.deinit();
            const rv = try eng.loadLinear(&store, std.fmt.bufPrint(&k, "blocks.{d}.per_sample_attention_between_features.v_projection.weight", .{i}) catch unreachable, null, diag);
            errdefer rv.deinit();
            const ro = try eng.loadLinear(&store, std.fmt.bufPrint(&k, "blocks.{d}.per_sample_attention_between_features.out_projection.weight", .{i}) catch unreachable, null, diag);
            errdefer ro.deinit();
            const ln1 = try eng.loadF32Tensor(&store, std.fmt.bufPrint(&k, "blocks.{d}.layernorm_mha1.weight", .{i}) catch unreachable, diag);
            errdefer ln1.deinit();

            const cq = try eng.loadLinear(&store, std.fmt.bufPrint(&k, "blocks.{d}.per_column_attention_between_cells.q_projection.weight", .{i}) catch unreachable, null, diag);
            errdefer cq.deinit();
            const ck = try eng.loadLinear(&store, std.fmt.bufPrint(&k, "blocks.{d}.per_column_attention_between_cells.k_projection.weight", .{i}) catch unreachable, null, diag);
            errdefer ck.deinit();
            const cv = try eng.loadLinear(&store, std.fmt.bufPrint(&k, "blocks.{d}.per_column_attention_between_cells.v_projection.weight", .{i}) catch unreachable, null, diag);
            errdefer cv.deinit();
            const co = try eng.loadLinear(&store, std.fmt.bufPrint(&k, "blocks.{d}.per_column_attention_between_cells.out_projection.weight", .{i}) catch unreachable, null, diag);
            errdefer co.deinit();
            const ln2 = try eng.loadF32Tensor(&store, std.fmt.bufPrint(&k, "blocks.{d}.layernorm_mha2.weight", .{i}) catch unreachable, diag);
            errdefer ln2.deinit();

            const m0 = try eng.loadLinear(&store, std.fmt.bufPrint(&k, "blocks.{d}.mlp.0.weight", .{i}) catch unreachable, null, diag);
            errdefer m0.deinit();
            const m2 = try eng.loadLinear(&store, std.fmt.bufPrint(&k, "blocks.{d}.mlp.2.weight", .{i}) catch unreachable, null, diag);
            errdefer m2.deinit();
            const ln3 = try eng.loadF32Tensor(&store, std.fmt.bufPrint(&k, "blocks.{d}.layernorm_mlp.weight", .{i}) catch unreachable, diag);

            blocks[i] = .{
                .row_q = rq,
                .row_k = rk,
                .row_v = rv,
                .row_o = ro,
                .ln_mha1 = ln1,
                .col_q = cq,
                .col_k = ck,
                .col_v = cv,
                .col_o = co,
                .ln_mha2 = ln2,
                .mlp0 = m0,
                .mlp2 = m2,
                .ln_mlp = ln3,
            };
            loaded += 1;
        }

        const out0 = try eng.loadLinear(&store, "output_projection.0.weight", "output_projection.0.bias", diag);
        errdefer out0.deinit();
        const out2 = try eng.loadLinear(&store, "output_projection.2.weight", "output_projection.2.bias", diag);
        errdefer out2.deinit();

        const reg_borders: []f32 = if (store.has("regression_borders"))
            (try store.readF32Alloc(allocator, "regression_borders")).data
        else
            &.{};

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .feat_enc0 = feat_enc0,
            .feat_enc2 = feat_enc2,
            .pre_col_emb = pce.data,
            .pre_col_rows = pce.info.shape[0],
            .pre_col_dim = pce.info.shape[1],
            .col_pos_w = col_pos_w,
            .col_pos_b = col_pos_b,
            .target_w = target_w,
            .target_b = target_b,
            .thinking_rows = thinking_rows,
            .blocks = blocks,
            .out0 = out0,
            .out2 = out2,
            .reg_borders = reg_borders,
        };
    }

    pub fn deinit(self: *Model) void {
        self.feat_enc0.deinit();
        if (self.feat_enc2) |e2| e2.deinit();
        self.allocator.free(self.pre_col_emb);
        self.allocator.free(self.col_pos_w);
        self.allocator.free(self.col_pos_b);
        self.allocator.free(self.target_w);
        self.allocator.free(self.target_b);
        self.allocator.free(self.thinking_rows);
        for (self.blocks) |b| b.deinit();
        self.allocator.free(self.blocks);
        self.out0.deinit();
        self.out2.deinit();
        if (self.reg_borders.len > 0) self.allocator.free(self.reg_borders);
        self.* = undefined;
    }

    pub fn outDim(self: *const Model) usize {
        return if (self.cfg.max_num_classes > 0) self.cfg.max_num_classes else self.cfg.num_buckets;
    }

    /// Run raw TabPFN v2.6 forward pass matching `TabPFNV2p6.forward(x_R1C, y_N1)`.
    pub fn forwardRaw(
        self: *const Model,
        eng: *compute.Engine,
        x_raw: []const f32,
        y_train: []const f32,
        n_train: usize,
        n_test: usize,
        n_features: usize,
        diag: *metal.Diag,
    ) ![]f32 {
        const Ri = n_train + n_test;
        const F = self.cfg.features_per_group;
        const E = self.cfg.emsize;
        const H = self.cfg.nhead;
        const D = E / H;
        const T_think = self.cfg.num_thinking_rows;

        // 1. Remove constant features (columns where all rows equal row 0)
        var kept_cols: std.ArrayList(usize) = .empty;
        defer kept_cols.deinit(self.allocator);
        for (0..n_features) |c| {
            const v0 = x_raw[c];
            var all_eq = (Ri > 1);
            if (Ri > 1) {
                for (1..Ri) |r| {
                    if (!(x_raw[r * n_features + c] == v0)) {
                        all_eq = false;
                        break;
                    }
                }
            }
            if (!all_eq) try kept_cols.append(self.allocator, c);
        }
        // Fallback if all columns were constant: keep col 0
        if (kept_cols.items.len == 0 and n_features > 0) try kept_cols.append(self.allocator, 0);

        const C_kept = kept_cols.items.len;
        const G = (C_kept + F - 1) / F;
        const C_pad = G * F;
        const C_tot = G + 1; // G feature groups + 1 target column
        const R = T_think + Ri;
        const N_eval = T_think + n_train;

        // 2. Build grouped features [Ri, G, 2*F]: standard-scaled & group-normalized values + NaN/Inf indicators
        const feat_in = try eng.allocF32Uninit(Ri * G * (2 * F), diag);
        defer feat_in.deinit();
        {
            const raw_pad = try self.allocator.alloc(f32, Ri * C_pad);
            defer self.allocator.free(raw_pad);
            const scaled = try self.allocator.alloc(f32, Ri * C_pad);
            defer self.allocator.free(scaled);
            const nan_ind = try self.allocator.alloc(f32, Ri * C_pad);
            defer self.allocator.free(nan_ind);

            for (0..Ri) |r| {
                for (0..C_pad) |cp| {
                    raw_pad[r * C_pad + cp] = if (cp < C_kept) x_raw[r * n_features + kept_cols.items[cp]] else 0.0;
                }
            }

            const eps_f32 = std.math.floatEps(f32);
            for (0..C_pad) |cp| {
                var sum: f64 = 0.0;
                var cnt: usize = 0;
                for (0..Ri) |r| {
                    const v = raw_pad[r * C_pad + cp];
                    if (std.math.isNan(v)) {
                        nan_ind[r * C_pad + cp] = -2.0;
                    } else if (std.math.isPositiveInf(v)) {
                        nan_ind[r * C_pad + cp] = 2.0;
                    } else if (std.math.isNegativeInf(v)) {
                        nan_ind[r * C_pad + cp] = 4.0;
                    } else {
                        nan_ind[r * C_pad + cp] = 0.0;
                        if (r < n_train) {
                            sum += @floatCast(v);
                            cnt += 1;
                        }
                    }
                }
                const mean: f32 = if (cnt > 0) @floatCast(sum / @as(f64, @floatFromInt(cnt))) else 0.0;
                // Impute non-finite with train mean
                for (0..Ri) |r| {
                    const v = raw_pad[r * C_pad + cp];
                    scaled[r * C_pad + cp] = if (std.math.isFinite(v)) v else mean;
                }
                // StandardScaler on train rows (ddof=1)
                const n_fit = if (n_train > 0) n_train else Ri;
                var fsum: f64 = 0.0;
                for (0..n_fit) |r| fsum += @floatCast(scaled[r * C_pad + cp]);
                const smean: f32 = @floatCast(fsum / @as(f64, @floatFromInt(n_fit)));
                var vsum: f64 = 0.0;
                for (0..n_fit) |r| {
                    const d = @as(f64, @floatCast(scaled[r * C_pad + cp])) - @as(f64, @floatCast(smean));
                    vsum += d * d;
                }
                var sstd: f32 = if (n_fit > 1) @floatCast(@sqrt(vsum / @as(f64, @floatFromInt(n_fit - 1)))) else 1.0;
                if (sstd == 0.0) sstd = 1.0;
                const denom = sstd + eps_f32;
                for (0..Ri) |r| {
                    scaled[r * C_pad + cp] = std.math.clamp((scaled[r * C_pad + cp] - smean) / denom, -100.0, 100.0);
                }
            }

            // Normalize feature groups (zero constant cols within each group & scale by sqrt(F / n_used))
            const fdst = feat_in.slice(f32);
            for (0..G) |g| {
                var non_const: [8]bool = undefined;
                var n_used: usize = 0;
                for (0..F) |fi| {
                    const cp = g * F + fi;
                    const v0 = scaled[cp];
                    var eq_cnt: usize = 0;
                    for (1..Ri) |r| {
                        if (scaled[r * C_pad + cp] == v0) eq_cnt += 1;
                    }
                    non_const[fi] = (eq_cnt != Ri - 1);
                    if (non_const[fi]) n_used += 1;
                }
                const scale: f32 = @sqrt(@as(f32, @floatFromInt(F)) / @as(f32, @floatFromInt(@max(n_used, 1))));
                for (0..Ri) |r| {
                    const off = (r * G + g) * (2 * F);
                    for (0..F) |fi| {
                        const cp = g * F + fi;
                        fdst[off + fi] = if (non_const[fi]) scaled[r * C_pad + cp] * scale else 0.0;
                        fdst[off + F + fi] = nan_ind[r * C_pad + cp];
                    }
                }
            }
        }

        // Embed feature groups -> [Ri, G, E]
        const feat_emb = try eng.allocF32Uninit(Ri * G * E, diag);
        defer feat_emb.deinit();
        if (self.feat_enc2) |enc2| {
            const hid = try eng.allocF32Uninit(Ri * G * self.feat_enc0.w.rows, diag);
            defer hid.deinit();
            try eng.linear(feat_in, self.feat_enc0, hid, Ri * G, false, diag);
            try eng.geluInplace(hid, Ri * G * self.feat_enc0.w.rows, diag);
            try eng.linear(hid, enc2, feat_emb, Ri * G, false, diag);
            try eng.sync(diag);
        } else {
            try eng.linear(feat_in, self.feat_enc0, feat_emb, Ri * G, false, diag);
            try eng.sync(diag);
        }

        // Compute column positional embeddings for G groups: pre_col_emb[0..G, 48] @ col_pos_w^T + col_pos_b
        const col_pos = try self.allocator.alloc(f32, G * E);
        defer self.allocator.free(col_pos);
        {
            const pdim = self.pre_col_dim;
            for (0..G) |g| {
                const src_g = self.pre_col_emb[(g % self.pre_col_rows) * pdim .. (g % self.pre_col_rows + 1) * pdim];
                for (0..E) |e| {
                    var acc: f32 = self.col_pos_b[e];
                    const wr = self.col_pos_w[e * pdim .. (e + 1) * pdim];
                    for (0..pdim) |k| acc += src_g[k] * wr[k];
                    col_pos[g * E + e] = acc;
                }
            }
        }

        // Compute target column embedding [Ri, E]
        const y_emb = try self.allocator.alloc(f32, Ri * E);
        defer self.allocator.free(y_emb);
        {
            var ysum: f64 = 0.0;
            var ycnt: usize = 0;
            for (0..n_train) |r| {
                if (std.math.isFinite(y_train[r])) {
                    ysum += @floatCast(y_train[r]);
                    ycnt += 1;
                }
            }
            const y_mean: f32 = if (ycnt > 0) @floatCast(ysum / @as(f64, @floatFromInt(ycnt))) else 0.0;
            const y_fill: f32 = if (self.cfg.max_num_classes > 0) @ceil(y_mean) else y_mean;

            for (0..Ri) |r| {
                const raw_y = if (r < n_train) y_train[r] else std.math.nan(f32);
                const y_ind: f32 = if (std.math.isNan(raw_y)) -2.0 else if (std.math.isPositiveInf(raw_y)) 2.0 else if (std.math.isNegativeInf(raw_y)) 4.0 else 0.0;
                const y_val: f32 = if (std.math.isFinite(raw_y)) raw_y else y_fill;
                for (0..E) |e| {
                    y_emb[r * E + e] = y_val * self.target_w[e * 2 + 0] + y_ind * self.target_w[e * 2 + 1] + self.target_b[e];
                }
            }
        }

        // Assemble full [R, C_tot, E] tensor with 64 thinking rows prepended!
        const x_rce = try eng.allocF32Uninit(R * C_tot * E, diag);
        defer x_rce.deinit();
        {
            const dst = x_rce.slice(f32);
            const fe = feat_emb.slice(f32);
            // Thinking rows [0..T_think]: same row_token_values_TE[t] across all C_tot columns
            for (0..T_think) |t| {
                const tr_vec = self.thinking_rows[t * E .. (t + 1) * E];
                for (0..C_tot) |c| {
                    @memcpy(dst[(t * C_tot + c) * E .. (t * C_tot + c + 1) * E], tr_vec);
                }
            }
            // Input rows [T_think..R]
            for (0..Ri) |r| {
                const dst_r = T_think + r;
                for (0..G) |g| {
                    const out_s = dst[(dst_r * C_tot + g) * E .. (dst_r * C_tot + g + 1) * E];
                    const in_s = fe[(r * G + g) * E .. (r * G + g + 1) * E];
                    const cp_s = col_pos[g * E .. (g + 1) * E];
                    for (0..E) |e| out_s[e] = in_s[e] + cp_s[e];
                }
                @memcpy(dst[(dst_r * C_tot + G) * E .. (dst_r * C_tot + G + 1) * E], y_emb[r * E .. (r + 1) * E]);
            }
        }

        // 3. Run 24 Post-RMSNorm 2D Transformer blocks with ZERO CPU-GPU syncs!
        {
            const n_cells = R * C_tot;
            const x_cre = try eng.allocF32Uninit(n_cells * E, diag);
            defer x_cre.deinit();
            const q_buf = try eng.allocF32Uninit(n_cells * E, diag);
            defer q_buf.deinit();
            const k_buf = try eng.allocF32Uninit(n_cells * E, diag);
            defer k_buf.deinit();
            const v_buf = try eng.allocF32Uninit(n_cells * E, diag);
            defer v_buf.deinit();
            const a_out = try eng.allocF32Uninit(n_cells * E, diag);
            defer a_out.deinit();
            const k_mqa = try eng.allocF32Uninit(C_tot * N_eval * D, diag);
            defer k_mqa.deinit();
            const v_mqa = try eng.allocF32Uninit(C_tot * N_eval * D, diag);
            defer v_mqa.deinit();
            const ff_hid = try eng.allocF32Uninit(n_cells * (E * 2), diag);
            defer ff_hid.deinit();

            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

            for (self.blocks) |blk| {
                // (a) Along-row attention between features: B=R, L=C_tot, H=3, D=64
                try eng.linear(x_rce, blk.row_q, q_buf, n_cells, false, diag);
                try eng.linear(x_rce, blk.row_k, k_buf, n_cells, false, diag);
                try eng.linear(x_rce, blk.row_v, v_buf, n_cells, false, diag);
                try eng.sdpaBatched(q_buf, k_buf, v_buf, a_out, R, C_tot, C_tot, H, H, D, scale, 0, diag);
                try eng.linear(a_out, blk.row_o, x_rce, n_cells, true, diag);
                try eng.rmsNorm(x_rce, blk.ln_mha1, x_rce, n_cells, E, RMS_EPS, diag);

                // (b) Transpose [R, C_tot, E] -> [C_tot, R, E] & Along-column attention between cells
                try eng.transposeRce(x_rce, x_cre, R, C_tot, E, diag);
                try eng.linear(x_cre, blk.col_q, q_buf, n_cells, false, diag);
                try eng.linear(x_cre, blk.col_k, k_buf, n_cells, false, diag);
                try eng.linear(x_cre, blk.col_v, v_buf, n_cells, false, diag);

                // Train+thinking rows [0..N_eval] attend to [0..N_eval] with full H=3 heads;
                // Test rows [N_eval..R] attend to [0..N_eval] with MQA head-0 ONLY!
                // Using sdpaBatched per-column? Wait: B=C_tot, so rows are strided by R per column!
                // Even cleaner: run full H=3 SDPA with k_limit=N_eval for ALL rows? NO, test rows use head-0 ONLY!
                // Since C_tot is small and batching is clean, run train rows [c, 0..N_eval] via sub-slice OR
                // run one MQA SDPA over all R rows into a_out, and overwrite train rows? Wait: sub-batching per c is only C_tot calls!
                // Actually, let's keep it 100% zero-sync with 2 clean batched calls:
                // 1) Extract train K/V [C_tot, N_eval, H*D] and test Q [C_tot, n_test, H*D], OR simply pass k_limit=N_eval!
                // Wait: in sdpa_batched, Q/K/V have shape [B, L, H, D] with stride L*H*D per batch!
                // For train rows: Q_tr is [C_tot, N_eval, H, D], K_tr is [C_tot, N_eval, H, D]!
                // Let's check: if we run per-column sub-buffers for train [0..N_eval] and test [N_eval..R],
                // that's just C_tot Metal dispatches (zero sync, same command encoder)!
                for (0..C_tot) |c| {
                    const col_base = c * R * E * @sizeOf(f32);
                    const tr_bytes = N_eval * E * @sizeOf(f32);
                    const q_tr = q_buf.sub(col_base, tr_bytes);
                    const k_tr = k_buf.sub(col_base, tr_bytes);
                    const v_tr = v_buf.sub(col_base, tr_bytes);
                    const o_tr = a_out.sub(col_base, tr_bytes);
                    try eng.sdpaBatched(q_tr, k_tr, v_tr, o_tr, 1, N_eval, N_eval, H, H, D, scale, 0, diag);

                    if (n_test > 0) {
                        const te_bytes = n_test * E * @sizeOf(f32);
                        const q_te = q_buf.sub(col_base + tr_bytes, te_bytes);
                        const o_te = a_out.sub(col_base + tr_bytes, te_bytes);
                        const km = k_mqa.sub(c * N_eval * D * @sizeOf(f32), N_eval * D * @sizeOf(f32));
                        const vm = v_mqa.sub(c * N_eval * D * @sizeOf(f32), N_eval * D * @sizeOf(f32));
                        try eng.sliceKvHeads(k_tr, km, N_eval, E, D, diag);
                        try eng.sliceKvHeads(v_tr, vm, N_eval, E, D, diag);
                        try eng.sdpaBatched(q_te, km, vm, o_te, 1, n_test, N_eval, H, 1, D, scale, 0, diag);
                    }
                }

                try eng.linear(a_out, blk.col_o, x_cre, n_cells, true, diag);
                try eng.rmsNorm(x_cre, blk.ln_mha2, x_cre, n_cells, E, RMS_EPS, diag);

                // (c) Transpose back [C_tot, R, E] -> [R, C_tot, E] & MLP + Post-RMSNorm
                try eng.transposeRce(x_cre, x_rce, C_tot, R, E, diag);
                try eng.linear(x_rce, blk.mlp0, ff_hid, n_cells, false, diag);
                try eng.geluInplace(ff_hid, n_cells * (E * 2), diag);
                try eng.linear(ff_hid, blk.mlp2, x_rce, n_cells, true, diag);
                try eng.rmsNorm(x_rce, blk.ln_mlp, x_rce, n_cells, E, RMS_EPS, diag);
            }
            try eng.sync(diag);
        }

        // 4. Extract target column (col = G) of test rows [N_eval..R] and run output_projection
        const test_y_emb = try eng.allocF32Uninit(n_test * E, diag);
        defer test_y_emb.deinit();
        {
            const src = x_rce.slice(f32);
            const dst = test_y_emb.slice(f32);
            for (0..n_test) |r| {
                const row_idx = N_eval + r;
                @memcpy(dst[r * E .. (r + 1) * E], src[(row_idx * C_tot + G) * E .. (row_idx * C_tot + G + 1) * E]);
            }
        }

        const hid_out = try eng.allocF32Uninit(n_test * (E * 2), diag);
        defer hid_out.deinit();
        const out_dim = self.outDim();
        const out_buf = try eng.allocF32Uninit(n_test * out_dim, diag);
        defer out_buf.deinit();
        try eng.linear(test_y_emb, self.out0, hid_out, n_test, false, diag);
        try eng.geluInplace(hid_out, n_test * (E * 2), diag);
        try eng.linear(hid_out, self.out2, out_buf, n_test, false, diag);
        try eng.sync(diag);

        const result = try self.allocator.alloc(f32, n_test * out_dim);
        @memcpy(result, out_buf.slice(f32)[0 .. n_test * out_dim]);
        return result;
    }
};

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
    temperature: f32,
    diag: *metal.Diag,
) ![]f32 {
    const T = n_train + n_test;
    const x_all = try model.allocator.alloc(f32, T * n_features);
    defer model.allocator.free(x_all);
    @memcpy(x_all[0 .. n_train * n_features], x_train[0 .. n_train * n_features]);
    @memcpy(x_all[n_train * n_features ..], x_test[0 .. n_test * n_features]);

    const logits = try model.forwardRaw(eng, x_all, y_train, n_train, n_test, n_features, diag);
    defer model.allocator.free(logits);

    const out_dim = model.outDim();
    const C = @min(n_classes, out_dim);
    const probs = try model.allocator.alloc(f32, n_test * C);
    for (0..n_test) |r| {
        const row = logits[r * out_dim .. r * out_dim + C];
        var mx = row[0] / temperature;
        for (1..C) |c| mx = @max(mx, row[c] / temperature);
        var sum: f32 = 0.0;
        for (0..C) |c| {
            probs[r * C + c] = @exp(row[c] / temperature - mx);
            sum += probs[r * C + c];
        }
        for (0..C) |c| probs[r * C + c] /= sum;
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
    const T = n_train + n_test;
    const x_all = try model.allocator.alloc(f32, T * n_features);
    defer model.allocator.free(x_all);
    @memcpy(x_all[0 .. n_train * n_features], x_train[0 .. n_train * n_features]);
    @memcpy(x_all[n_train * n_features ..], x_test[0 .. n_test * n_features]);

    var sum: f64 = 0.0;
    for (y_train[0..n_train]) |v| sum += @floatCast(v);
    const y_mean = sum / @as(f64, @floatFromInt(n_train));
    var vsum: f64 = 0.0;
    for (y_train[0..n_train]) |v| {
        const d = @as(f64, @floatCast(v)) - y_mean;
        vsum += d * d;
    }
    const y_std = if (n_train > 1) @max(@sqrt(vsum / @as(f64, @floatFromInt(n_train - 1))), 1e-8) else 1.0;
    const y_norm = try model.allocator.alloc(f32, n_train);
    defer model.allocator.free(y_norm);
    for (0..n_train) |i| y_norm[i] = @floatCast((@as(f64, @floatCast(y_train[i])) - y_mean) / y_std);

    const logits = try model.forwardRaw(eng, x_all, y_norm, n_train, n_test, n_features, diag);
    defer model.allocator.free(logits);

    const nb = model.cfg.num_buckets;
    const borders = model.reg_borders;
    const preds = try model.allocator.alloc(f32, n_test);
    for (0..n_test) |r| {
        const row = logits[r * nb .. (r + 1) * nb];
        var mx = row[0];
        for (1..nb) |b| mx = @max(mx, row[b]);
        var psum: f64 = 0.0;
        var wsum: f64 = 0.0;
        for (0..nb) |b| {
            const p: f64 = @exp(@as(f64, @floatCast(row[b] - mx)));
            const center: f64 = 0.5 * (@as(f64, @floatCast(borders[b])) + @as(f64, @floatCast(borders[b + 1])));
            psum += p;
            wsum += p * center;
        }
        const z_pred = wsum / psum;
        preds[r] = @floatCast(z_pred * y_std + y_mean);
    }
    return preds;
}
