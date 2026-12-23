//! Pure-Zig + Apple Metal / SIMD CPU implementation of TabICL v2 (Classifier & Regressor).
//!
//! Implements the exact 3-stage TabICL v2 architecture:
//!   1. `ColEmbedding`: circular feature grouping (`(g + 2^i) % H`, group_size=3),
//!      target-aware embedding (`OneHotAndLinear` for classification, `Linear(1->E)` for regression),
//!      3-block Induced Self-Attention (`SetTransformer`, 128 inducing points, QASSMax-MLP-elementwise).
//!   2. `RowInteraction`: prepend 4 learnable CLS tokens, 3-block RoPE Transformer
//!      (`base=100000`, non-interleaved split-half), last block queries only CLS tokens, `out_ln`, flatten -> 512.
//!   3. `ICLearning`: add target embedding to train rows, 12-block ICL Transformer with QASSMax
//!      (all rows attend only to `0..train_size`), `ln`, 2-layer GELU MLP decoder ->
//!      class logits (max_classes=10) or 999 quantiles (regression).

const std = @import("std");
const Allocator = std.mem.Allocator;
const compute = @import("compute.zig");
const metal = @import("metal.zig");
const st = @import("safetensors.zig");

pub const Config = struct {
    max_classes: usize = 10, // >0 = classification, 0 = regression
    num_quantiles: usize = 999,
    embed_dim: usize = 128,
    col_num_blocks: usize = 3,
    col_nhead: usize = 8,
    col_num_inds: usize = 128,
    col_feature_group_size: usize = 3,
    row_num_blocks: usize = 3,
    row_nhead: usize = 8,
    row_num_cls: usize = 4,
    row_rope_base: f32 = 100000.0,
    row_rope_interleaved: bool = false,
    icl_num_blocks: usize = 12,
    icl_nhead: usize = 8,
    ff_factor: usize = 2,
    bias_free_ln: bool = false,
    is_nano: bool = false,
};

const LayerNormWeights = struct {
    w: metal.Buffer,
    b: ?metal.Buffer = null,

    fn deinit(self: LayerNormWeights) void {
        self.w.deinit();
        if (self.b) |bb| bb.deinit();
    }
};

const QassmaxWeights = struct {
    base_fc1: compute.Linear, // [64, 1]
    base_fc2: compute.Linear, // [E, 64]
    query_fc1: compute.Linear, // [64, D]
    query_fc2: compute.Linear, // [D, 64]

    fn deinit(self: QassmaxWeights) void {
        self.base_fc1.deinit();
        self.base_fc2.deinit();
        self.query_fc1.deinit();
        self.query_fc2.deinit();
    }
};

const MhaBlock = struct {
    norm1: LayerNormWeights,
    norm2: LayerNormWeights,
    q_proj: compute.Linear,
    k_proj: compute.Linear,
    v_proj: compute.Linear,
    out_proj: compute.Linear,
    linear1: compute.Linear,
    linear2: compute.Linear,
    ssmax: ?QassmaxWeights = null,

    fn deinit(self: MhaBlock) void {
        self.norm1.deinit();
        self.norm2.deinit();
        self.q_proj.deinit();
        self.k_proj.deinit();
        self.v_proj.deinit();
        self.out_proj.deinit();
        self.linear1.deinit();
        self.linear2.deinit();
        if (self.ssmax) |s| s.deinit();
    }
};

const IsabBlock = struct {
    ind_vectors: metal.Buffer, // [num_inds, E]
    attn1: MhaBlock,
    attn2: MhaBlock,

    fn deinit(self: IsabBlock) void {
        self.ind_vectors.deinit();
        self.attn1.deinit();
        self.attn2.deinit();
    }
};

pub const Model = struct {
    allocator: Allocator,
    cfg: Config,
    // Stage 1: ColEmbedding
    col_in_linear: compute.Linear, // [E, group_size]
    col_y_w: []f32, // [E, max_classes or 1] kept on host for tiny O(T*E) injection
    col_y_b: []f32, // [E]
    col_blocks: []IsabBlock,
    // Stage 2: RowInteraction
    row_cls_tokens: metal.Buffer, // [num_cls, E]
    row_blocks: []MhaBlock,
    row_out_ln: LayerNormWeights,
    // Stage 3: ICLearning
    icl_y_w: []f32, // [D_icl, max_classes or 1]
    icl_y_b: []f32, // [D_icl]
    icl_blocks: []MhaBlock,
    icl_ln: LayerNormWeights,
    icl_dec0: compute.Linear, // [2*D_icl, D_icl]
    icl_dec2: compute.Linear, // [out_dim, 2*D_icl]

    pub fn load(allocator: Allocator, eng: *compute.Engine, path: []const u8, diag: *metal.Diag) !Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        if (store.has("x_embed.weight")) {
            return loadNano(allocator, eng, &store, diag);
        }

        var cfg: Config = .{};
        // Infer config directly from safetensors tensor shapes (works even without metadata)
        const in_info = store.get("col_embedder.in_linear.weight") orelse return error.InvalidCheckpoint;
        cfg.embed_dim = in_info.shape[0];
        cfg.col_feature_group_size = in_info.shape[1];

        const ind_info = store.get("col_embedder.tf_col.blocks.0.ind_vectors") orelse return error.InvalidCheckpoint;
        cfg.col_num_inds = ind_info.shape[0];

        const cls_info = store.get("row_interactor.cls_tokens") orelse return error.InvalidCheckpoint;
        cfg.row_num_cls = cls_info.shape[0];

        const dec2_info = store.get("icl_predictor.decoder.2.weight") orelse return error.InvalidCheckpoint;
        const y_info = store.get("col_embedder.y_encoder.weight") orelse return error.InvalidCheckpoint;
        if (y_info.shape[1] == 1) {
            cfg.max_classes = 0;
            cfg.num_quantiles = dec2_info.shape[0];
        } else {
            cfg.max_classes = y_info.shape[1];
            cfg.num_quantiles = 0;
        }
        cfg.bias_free_ln = !store.has("row_interactor.out_ln.bias");

        // Parse optional config metadata for nhead / rope_base / num_blocks
        if (store.getMeta("config")) |cfg_json| {
            if (std.json.parseFromSlice(std.json.Value, allocator, cfg_json, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    const obj = parsed.value.object;
                    if (obj.get("col_num_blocks")) |v| if (v == .integer) {
                        cfg.col_num_blocks = @intCast(v.integer);
                    };
                    if (obj.get("col_nhead")) |v| if (v == .integer) {
                        cfg.col_nhead = @intCast(v.integer);
                    };
                    if (obj.get("row_num_blocks")) |v| if (v == .integer) {
                        cfg.row_num_blocks = @intCast(v.integer);
                    };
                    if (obj.get("row_nhead")) |v| if (v == .integer) {
                        cfg.row_nhead = @intCast(v.integer);
                    };
                    if (obj.get("row_rope_base")) |v| {
                        if (v == .integer) cfg.row_rope_base = @floatFromInt(v.integer);
                        if (v == .float) cfg.row_rope_base = @floatCast(v.float);
                    }
                    if (obj.get("row_rope_interleaved")) |v| if (v == .bool) {
                        cfg.row_rope_interleaved = v.bool;
                    };
                    if (obj.get("icl_num_blocks")) |v| if (v == .integer) {
                        cfg.icl_num_blocks = @intCast(v.integer);
                    };
                    if (obj.get("icl_nhead")) |v| if (v == .integer) {
                        cfg.icl_nhead = @intCast(v.integer);
                    };
                }
            } else |_| {}
        }

        const col_in_linear = try eng.loadLinear(&store, "col_embedder.in_linear.weight", "col_embedder.in_linear.bias", diag);
        errdefer col_in_linear.deinit();

        const col_y_w = (try store.readF32Alloc(allocator, "col_embedder.y_encoder.weight")).data;
        errdefer allocator.free(col_y_w);
        const col_y_b = (try store.readF32Alloc(allocator, "col_embedder.y_encoder.bias")).data;
        errdefer allocator.free(col_y_b);

        const col_blocks = try allocator.alloc(IsabBlock, cfg.col_num_blocks);
        var col_loaded: usize = 0;
        errdefer {
            for (col_blocks[0..col_loaded]) |b| b.deinit();
            allocator.free(col_blocks);
        }
        for (0..cfg.col_num_blocks) |i| {
            var pbuf: [128]u8 = undefined;
            const ind_k = std.fmt.bufPrint(&pbuf, "col_embedder.tf_col.blocks.{d}.ind_vectors", .{i}) catch unreachable;
            const ind_vectors = try eng.loadF32Tensor(&store, ind_k, diag);
            errdefer ind_vectors.deinit();

            var a1buf: [128]u8 = undefined;
            const a1_pre = std.fmt.bufPrint(&a1buf, "col_embedder.tf_col.blocks.{d}.multihead_attn1", .{i}) catch unreachable;
            const attn1 = try loadMhaBlock(eng, &store, a1_pre, diag);
            errdefer attn1.deinit();

            var a2buf: [128]u8 = undefined;
            const a2_pre = std.fmt.bufPrint(&a2buf, "col_embedder.tf_col.blocks.{d}.multihead_attn2", .{i}) catch unreachable;
            const attn2 = try loadMhaBlock(eng, &store, a2_pre, diag);

            col_blocks[i] = .{ .ind_vectors = ind_vectors, .attn1 = attn1, .attn2 = attn2 };
            col_loaded += 1;
        }

        const row_cls_tokens = try eng.loadF32Tensor(&store, "row_interactor.cls_tokens", diag);
        errdefer row_cls_tokens.deinit();
        const row_out_ln = try loadLn(eng, &store, "row_interactor.out_ln", diag);
        errdefer row_out_ln.deinit();

        const row_blocks = try allocator.alloc(MhaBlock, cfg.row_num_blocks);
        var row_loaded: usize = 0;
        errdefer {
            for (row_blocks[0..row_loaded]) |b| b.deinit();
            allocator.free(row_blocks);
        }
        for (0..cfg.row_num_blocks) |i| {
            var rbuf: [128]u8 = undefined;
            const pre = std.fmt.bufPrint(&rbuf, "row_interactor.tf_row.blocks.{d}", .{i}) catch unreachable;
            row_blocks[i] = try loadMhaBlock(eng, &store, pre, diag);
            row_loaded += 1;
        }

        const icl_y_w = (try store.readF32Alloc(allocator, "icl_predictor.y_encoder.weight")).data;
        errdefer allocator.free(icl_y_w);
        const icl_y_b = (try store.readF32Alloc(allocator, "icl_predictor.y_encoder.bias")).data;
        errdefer allocator.free(icl_y_b);

        const icl_blocks = try allocator.alloc(MhaBlock, cfg.icl_num_blocks);
        var icl_loaded: usize = 0;
        errdefer {
            for (icl_blocks[0..icl_loaded]) |b| b.deinit();
            allocator.free(icl_blocks);
        }
        for (0..cfg.icl_num_blocks) |i| {
            var ibuf: [128]u8 = undefined;
            const pre = std.fmt.bufPrint(&ibuf, "icl_predictor.tf_icl.blocks.{d}", .{i}) catch unreachable;
            icl_blocks[i] = try loadMhaBlock(eng, &store, pre, diag);
            icl_loaded += 1;
        }

        const icl_ln = try loadLn(eng, &store, "icl_predictor.ln", diag);
        errdefer icl_ln.deinit();
        const icl_dec0 = try eng.loadLinear(&store, "icl_predictor.decoder.0.weight", "icl_predictor.decoder.0.bias", diag);
        errdefer icl_dec0.deinit();
        const icl_dec2 = try eng.loadLinear(&store, "icl_predictor.decoder.2.weight", "icl_predictor.decoder.2.bias", diag);

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .col_in_linear = col_in_linear,
            .col_y_w = col_y_w,
            .col_y_b = col_y_b,
            .col_blocks = col_blocks,
            .row_cls_tokens = row_cls_tokens,
            .row_blocks = row_blocks,
            .row_out_ln = row_out_ln,
            .icl_y_w = icl_y_w,
            .icl_y_b = icl_y_b,
            .icl_blocks = icl_blocks,
            .icl_ln = icl_ln,
            .icl_dec0 = icl_dec0,
            .icl_dec2 = icl_dec2,
        };
    }

    pub fn deinit(self: *Model) void {
        self.col_in_linear.deinit();
        self.allocator.free(self.col_y_w);
        self.allocator.free(self.col_y_b);
        for (self.col_blocks) |b| b.deinit();
        self.allocator.free(self.col_blocks);
        self.row_cls_tokens.deinit();
        for (self.row_blocks) |b| b.deinit();
        self.allocator.free(self.row_blocks);
        self.row_out_ln.deinit();
        self.allocator.free(self.icl_y_w);
        self.allocator.free(self.icl_y_b);
        for (self.icl_blocks) |b| b.deinit();
        self.allocator.free(self.icl_blocks);
        self.icl_ln.deinit();
        self.icl_dec0.deinit();
        self.icl_dec2.deinit();
        self.* = undefined;
    }

    pub fn outDim(self: *const Model) usize {
        return if (self.cfg.max_classes > 0) self.cfg.max_classes else self.cfg.num_quantiles;
    }

    /// Run raw TabICL v2 forward pass matching `tabicl._model.TabICL.forward(X, y_train, return_logits=True)`.
    ///
    /// - `x_all`: preprocessed features of shape `[T, H]` where `T = n_train + n_test`.
    /// - `y_train`: target values of shape `[n_train]` (contiguous class indices 0..C-1 or standardized floats).
    /// - Returns raw outputs of shape `[n_test, out_dim]` (caller owns returned slice).
    ///   For classification, slice first `num_classes` logits and apply `softmax(logits / 0.9)`.
    ///   For regression, returns 999 quantiles (mean gives standardized point prediction).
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
        const T = n_train + n_test;
        const H = n_features;
        const E = self.cfg.embed_dim;
        const G = H; // col_feature_group == "same"
        const gsz = self.cfg.col_feature_group_size;
        const n_cls = self.cfg.row_num_cls;
        const D_icl = n_cls * E;

        // ====================================================================
        // Stage 1: ColEmbedding (B = G feature groups, seq_len = T, dim = E)
        // ====================================================================
        const x_in = if (self.cfg.is_nano) blk: {
            const buf = try self.allocator.alloc(f32, T * H);
            for (0..H) |c| {
                var sum: f64 = 0.0;
                for (0..n_train) |r| sum += @floatCast(x_all[r * H + c]);
                const mean: f64 = sum / @as(f64, @floatFromInt(@max(@as(usize, 1), n_train)));
                var vsum: f64 = 0.0;
                for (0..n_train) |r| {
                    const d = @as(f64, @floatCast(x_all[r * H + c])) - mean;
                    vsum += d * d;
                }
                const sd: f64 = @sqrt(vsum / @as(f64, @floatFromInt(@max(@as(usize, 1), n_train))));
                const denom: f64 = sd + 1e-8;
                for (0..T) |r| buf[r * H + c] = @floatCast((@as(f64, @floatCast(x_all[r * H + c])) - mean) / denom);
            }
            break :blk buf;
        } else null;
        defer if (x_in) |b| self.allocator.free(b);
        const x_src: []const f32 = x_in orelse x_all;

        const grouped_buf = try eng.allocF32Uninit(G * T * gsz, diag);
        defer grouped_buf.deinit();
        {
            const dst = grouped_buf.slice(f32);
            for (0..G) |g| {
                // TabICL v2: (g + 2^k) % H; NanoTabICLv2: (g + 2^k - 1) % H
                var cols: [8]usize = undefined;
                for (0..gsz) |k| {
                    const shift = if (self.cfg.is_nano)
                        (@as(usize, 1) << @intCast(k)) - 1
                    else
                        (@as(usize, 1) << @intCast(k));
                    cols[k] = (g + shift) % H;
                }
                for (0..T) |r| {
                    const out_off = (g * T + r) * gsz;
                    for (0..gsz) |k| {
                        dst[out_off + k] = x_src[r * H + cols[k]];
                    }
                }
            }
        }

        const col_emb = try eng.allocF32Uninit(G * T * E, diag);
        defer col_emb.deinit();
        try eng.linear(grouped_buf, self.col_in_linear, col_emb, G * T, false, diag);
        try eng.sync(diag);

        // Add target-aware embedding to train rows [0..n_train] of every group
        {
            const ce = col_emb.slice(f32);
            const y_emb_row = try self.allocator.alloc(f32, n_train * E);
            defer self.allocator.free(y_emb_row);
            self.computeYEmb(self.col_y_w, self.col_y_b, E, y_train[0..n_train], y_emb_row);
            for (0..G) |g| {
                for (0..n_train) |r| {
                    const off = (g * T + r) * E;
                    const yoff = r * E;
                    for (0..E) |e| ce[off + e] += y_emb_row[yoff + e];
                }
            }
        }

        // Run 3 ISAB blocks over batch=G, seq=T (attn1: ind[128] -> src[:n_train]; attn2: src[T] -> hidden[128])
        {
            const num_inds = self.cfg.col_num_inds;
            const col_scratch = try MhaScratch.init(eng, G, @max(T, num_inds), @max(T, num_inds), num_inds, E, self.cfg.col_nhead, E * self.cfg.ff_factor, diag);
            defer col_scratch.deinit();
            col_scratch.ss_in.slice(f32)[0] = @log(@as(f32, @floatFromInt(@max(n_train, 1))));
            const ind_buf = try eng.allocF32Uninit(G * num_inds * E, diag);
            defer ind_buf.deinit();
            const hidden_buf = try eng.allocF32Uninit(G * num_inds * E, diag);
            defer hidden_buf.deinit();
            const src_train = try eng.allocF32Uninit(G * n_train * E, diag);
            defer src_train.deinit();

            for (self.col_blocks) |blk| {
                // Broadcast ind_vectors [num_inds, E] -> [G, num_inds, E] and copy train slice [G, n_train, E]
                try eng.sync(diag);
                {
                    const iv = blk.ind_vectors.slice(f32)[0 .. num_inds * E];
                    const idst = ind_buf.slice(f32);
                    for (0..G) |g| @memcpy(idst[g * num_inds * E .. (g + 1) * num_inds * E], iv);

                    const cs = col_emb.slice(f32);
                    const ts = src_train.slice(f32);
                    for (0..G) |g| {
                        @memcpy(ts[g * n_train * E .. (g + 1) * n_train * E], cs[g * T * E .. (g * T + n_train) * E]);
                    }
                }
                // attn1: Q = ind_buf [G, num_inds, E], KV = src_train [G, n_train, E] -> hidden_buf [G, num_inds, E]
                try runMhaBlock(
                    eng,
                    blk.attn1,
                    ind_buf,
                    src_train,
                    hidden_buf,
                    G,
                    num_inds,
                    n_train,
                    E,
                    self.cfg.col_nhead,
                    false,
                    0,
                    false,
                    0,
                    &col_scratch,
                    diag,
                );
                // attn2: Q = col_emb [G, T, E], KV = hidden_buf [G, num_inds, E] -> col_emb [G, T, E]
                try runMhaBlock(
                    eng,
                    blk.attn2,
                    col_emb,
                    hidden_buf,
                    col_emb,
                    G,
                    T,
                    num_inds,
                    E,
                    self.cfg.col_nhead,
                    false,
                    0,
                    false,
                    0,
                    &col_scratch,
                    diag,
                );
            }
            try eng.sync(diag);
        }

        // ====================================================================
        // Stage 2: RowInteraction (B = T rows, seq_len = n_cls + G, dim = E)
        // ====================================================================
        const L_row = n_cls + G;
        const row_in = try eng.allocF32Uninit(T * L_row * E, diag);
        defer row_in.deinit();
        {
            const cls_src = self.row_cls_tokens.slice(f32)[0 .. n_cls * E];
            const ce = col_emb.slice(f32);
            const rd = row_in.slice(f32);
            for (0..T) |r| {
                const rbase = r * L_row * E;
                @memcpy(rd[rbase .. rbase + n_cls * E], cls_src);
                for (0..G) |g| {
                    const src_off = (g * T + r) * E;
                    const dst_off = rbase + (n_cls + g) * E;
                    @memcpy(rd[dst_off .. dst_off + E], ce[src_off .. src_off + E]);
                }
            }
        }

        const row_repr = try eng.allocF32Uninit(T * D_icl, diag);
        defer row_repr.deinit();
        {
            const row_scratch = try MhaScratch.init(eng, T, L_row, L_row, 0, E, self.cfg.row_nhead, E * self.cfg.ff_factor, diag);
            defer row_scratch.deinit();

            // Blocks 0..row_num_blocks-2: full self-attention with RoPE
            for (self.row_blocks[0 .. self.cfg.row_num_blocks - 1]) |blk| {
                try runMhaBlock(
                    eng,
                    blk,
                    row_in,
                    null,
                    row_in,
                    T,
                    L_row,
                    L_row,
                    E,
                    self.cfg.row_nhead,
                    true,
                    self.cfg.row_rope_base,
                    self.cfg.row_rope_interleaved,
                    0,
                    &row_scratch,
                    diag,
                );
            }

            // Last block: Q = CLS tokens [T, n_cls, E], KV = full row_in [T, L_row, E] with RoPE!
            const cls_q = try eng.allocF32Uninit(T * n_cls * E, diag);
            defer cls_q.deinit();
            try eng.sync(diag);
            {
                const rs = row_in.slice(f32);
                const cq = cls_q.slice(f32);
                for (0..T) |r| {
                    @memcpy(cq[r * n_cls * E .. (r + 1) * n_cls * E], rs[r * L_row * E .. r * L_row * E + n_cls * E]);
                }
            }
            const last_blk = self.row_blocks[self.cfg.row_num_blocks - 1];
            try runMhaBlock(
                eng,
                last_blk,
                cls_q,
                row_in,
                cls_q,
                T,
                n_cls,
                L_row,
                E,
                self.cfg.row_nhead,
                true,
                self.cfg.row_rope_base,
                self.cfg.row_rope_interleaved,
                0,
                &row_scratch,
                diag,
            );
            // out_ln on each of the T * n_cls tokens -> flattened [T, n_cls * E] == row_repr!
            try eng.layerNorm(cls_q, self.row_out_ln.w, self.row_out_ln.b, row_repr, T * n_cls, E, 1e-5, diag);
            try eng.sync(diag);
        }

        // ====================================================================
        // Stage 3: ICLearning (B = 1, seq_len = T, dim = D_icl = 512)
        // ====================================================================
        {
            const rr = row_repr.slice(f32);
            const y_emb_icl = try self.allocator.alloc(f32, n_train * D_icl);
            defer self.allocator.free(y_emb_icl);
            self.computeYEmb(self.icl_y_w, self.icl_y_b, D_icl, y_train[0..n_train], y_emb_icl);
            for (0..n_train * D_icl) |i| rr[i] += y_emb_icl[i];
        }

        {
            const icl_scratch = try MhaScratch.init(eng, 1, T, T, T, D_icl, self.cfg.icl_nhead, D_icl * self.cfg.ff_factor, diag);
            defer icl_scratch.deinit();
            icl_scratch.ss_in.slice(f32)[0] = @log(@as(f32, @floatFromInt(@max(n_train, 1))));
            for (self.icl_blocks) |blk| {
                try runMhaBlock(
                    eng,
                    blk,
                    row_repr,
                    null,
                    row_repr,
                    1,
                    T,
                    n_train,
                    D_icl,
                    self.cfg.icl_nhead,
                    false,
                    0,
                    false,
                    n_train,
                    &icl_scratch,
                    diag,
                );
            }
            try eng.sync(diag);
        }

        // Final LN + 2-layer GELU MLP decoder on test rows [n_train..T]
        const test_in = row_repr.sub(n_train * D_icl * @sizeOf(f32), n_test * D_icl * @sizeOf(f32));
        const test_norm = try eng.allocF32Uninit(n_test * D_icl, diag);
        defer test_norm.deinit();
        try eng.layerNorm(test_in, self.icl_ln.w, self.icl_ln.b, test_norm, n_test, D_icl, 1e-5, diag);

        const dec_hid = try eng.allocF32Uninit(n_test * (D_icl * 2), diag);
        defer dec_hid.deinit();
        try eng.linear(test_norm, self.icl_dec0, dec_hid, n_test, false, diag);
        try eng.geluInplace(dec_hid, n_test * (D_icl * 2), diag);

        const out_dim = self.outDim();
        const out_buf = try eng.allocF32Uninit(n_test * out_dim, diag);
        defer out_buf.deinit();
        try eng.linear(dec_hid, self.icl_dec2, out_buf, n_test, false, diag);
        try eng.sync(diag);

        const result = try self.allocator.alloc(f32, n_test * out_dim);
        @memcpy(result, out_buf.slice(f32)[0 .. n_test * out_dim]);
        return result;
    }

    fn computeYEmb(self: *const Model, w: []const f32, b: []const f32, d_out: usize, y_train: []const f32, out: []f32) void {
        if (self.cfg.max_classes > 0) {
            const C = self.cfg.max_classes;
            for (y_train, 0..) |yv, r| {
                const cls: usize = @min(C - 1, @as(usize, @intFromFloat(@max(0.0, @round(yv)))));
                for (0..d_out) |d| {
                    out[r * d_out + d] = w[d * C + cls] + b[d];
                }
            }
        } else {
            for (y_train, 0..) |yv, r| {
                for (0..d_out) |d| {
                    out[r * d_out + d] = yv * w[d] + b[d];
                }
            }
        }
    }
};

// ============================================================================
// High-Level Tabular Preprocessing + Prediction Wrapper
// ============================================================================

/// Standardize features using train-split statistics (mean, std) + NaN -> 0 + clip [-100, 100],
/// matching TabICL's numeric preprocessing pipeline.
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
    for (0..n_features) |f| {
        var sum: f64 = 0.0;
        var cnt: usize = 0;
        for (0..n_train) |r| {
            const v = x_train[r * n_features + f];
            if (!std.math.isNan(v) and !std.math.isInf(v)) {
                sum += @floatCast(v);
                cnt += 1;
            }
        }
        const mean: f64 = if (cnt > 0) sum / @as(f64, @floatFromInt(cnt)) else 0.0;
        var vsum: f64 = 0.0;
        for (0..n_train) |r| {
            const v = x_train[r * n_features + f];
            if (!std.math.isNan(v) and !std.math.isInf(v)) {
                const d = @as(f64, @floatCast(v)) - mean;
                vsum += d * d;
            }
        }
        const std_val: f64 = if (cnt > 1) @sqrt(vsum / @as(f64, @floatFromInt(cnt))) else 1.0;
        const inv_std: f64 = if (std_val > 1e-8) 1.0 / std_val else 1.0;

        for (0..n_train) |r| {
            const v = x_train[r * n_features + f];
            const z: f64 = if (std.math.isNan(v) or std.math.isInf(v)) 0.0 else (@as(f64, @floatCast(v)) - mean) * inv_std;
            out[r * n_features + f] = @floatCast(std.math.clamp(z, -100.0, 100.0));
        }
        for (0..n_test) |r| {
            const v = x_test[r * n_features + f];
            const z: f64 = if (std.math.isNan(v) or std.math.isInf(v)) 0.0 else (@as(f64, @floatCast(v)) - mean) * inv_std;
            out[(n_train + r) * n_features + f] = @floatCast(std.math.clamp(z, -100.0, 100.0));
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
    temperature: f32,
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
    const x_all = try standardizeFeatures(model.allocator, x_train, x_test, n_train, n_test, n_features);
    defer model.allocator.free(x_all);

    // Standardize target y_train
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
        var qsum: f64 = 0.0;
        for (qrow) |qv| qsum += @floatCast(qv);
        const z_mean = qsum / @as(f64, @floatFromInt(nq));
        preds[r] = @floatCast(z_mean * y_std + y_mean);
    }
    return preds;
}

// ============================================================================
// Internal Block Loaders & Execution Helpers
// ============================================================================

const MhaScratch = struct {
    q_norm: metal.Buffer,
    kv_norm: metal.Buffer,
    q: metal.Buffer,
    k: metal.Buffer,
    v: metal.Buffer,
    attn_out: metal.Buffer,
    proj_out: metal.Buffer,
    ff_norm: metal.Buffer,
    ff_hid: metal.Buffer,
    // QASSMax buffers
    ss_in: metal.Buffer,
    ss_base_hid: metal.Buffer,
    ss_base_out: metal.Buffer,
    ss_q_hid: metal.Buffer,
    ss_q_out: metal.Buffer,

    fn init(eng: *compute.Engine, B: usize, max_lq: usize, max_lk: usize, max_ss_lq: usize, E: usize, nhead: usize, d_ff: usize, diag: *metal.Diag) !MhaScratch {
        const q_n = B * max_lq * E;
        const kv_n = B * max_lk * E;
        const ss_n = @max(@as(usize, 1), B * max_ss_lq);
        return .{
            .q_norm = try eng.allocF32Uninit(q_n, diag),
            .kv_norm = try eng.allocF32Uninit(kv_n, diag),
            .q = try eng.allocF32Uninit(q_n, diag),
            .k = try eng.allocF32Uninit(kv_n, diag),
            .v = try eng.allocF32Uninit(kv_n, diag),
            .attn_out = try eng.allocF32Uninit(q_n, diag),
            .proj_out = try eng.allocF32Uninit(q_n, diag),
            .ff_norm = try eng.allocF32Uninit(q_n, diag),
            .ff_hid = try eng.allocF32Uninit(B * max_lq * d_ff, diag),
            .ss_in = try eng.allocF32(1, diag),
            .ss_base_hid = try eng.allocF32Uninit(64, diag),
            .ss_base_out = try eng.allocF32Uninit(E, diag),
            .ss_q_hid = try eng.allocF32Uninit(ss_n * nhead * 64, diag),
            .ss_q_out = try eng.allocF32Uninit(ss_n * E, diag),
        };
    }

    fn deinit(self: MhaScratch) void {
        self.q_norm.deinit();
        self.kv_norm.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.attn_out.deinit();
        self.proj_out.deinit();
        self.ff_norm.deinit();
        self.ff_hid.deinit();
        self.ss_in.deinit();
        self.ss_base_hid.deinit();
        self.ss_base_out.deinit();
        self.ss_q_hid.deinit();
        self.ss_q_out.deinit();
    }
};

fn runMhaBlock(
    eng: *compute.Engine,
    blk: MhaBlock,
    q_in: metal.Buffer,
    kv_in_opt: ?metal.Buffer, // null -> self-attention (uses q_normed, optionally sliced to k_limit)
    out: metal.Buffer,
    B: usize,
    Lq: usize,
    Lk: usize,
    E: usize,
    nhead: usize,
    use_rope: bool,
    rope_base: f32,
    rope_interleaved: bool,
    k_limit: usize, // if > 0 in self-attention, K/V come from q_normed[0..k_limit] (and Lk == k_limit)
    sc: *const MhaScratch,
    diag: *metal.Diag,
) !void {
    const D = E / nhead;
    const nq = B * Lq;

    // 1. Pre-norm
    try eng.layerNorm(q_in, blk.norm1.w, blk.norm1.b, sc.q_norm, nq, E, 1e-5, diag);

    // 2. Q, K, V projections
    try eng.linear(sc.q_norm, blk.q_proj, sc.q, nq, false, diag);
    if (kv_in_opt) |kv_in| {
        const nkv = B * Lk;
        try eng.layerNorm(kv_in, blk.norm1.w, blk.norm1.b, sc.kv_norm, nkv, E, 1e-5, diag);
        try eng.linear(sc.kv_norm, blk.k_proj, sc.k, nkv, false, diag);
        try eng.linear(sc.kv_norm, blk.v_proj, sc.v, nkv, false, diag);
    } else if (k_limit > 0 and B == 1) {
        // Self-attention with train_size cut (ICL stage: B == 1, K/V only for first k_limit rows)
        try eng.linear(sc.q_norm, blk.k_proj, sc.k, k_limit, false, diag);
        try eng.linear(sc.q_norm, blk.v_proj, sc.v, k_limit, false, diag);
    } else {
        try eng.linear(sc.q_norm, blk.k_proj, sc.k, nq, false, diag);
        try eng.linear(sc.q_norm, blk.v_proj, sc.v, nq, false, diag);
    }

    // 3. Optional RoPE (RowInteraction)
    if (use_rope) {
        try eng.rope1d(sc.q, B, Lq, nhead, D, rope_base, rope_interleaved, diag);
        try eng.rope1d(sc.k, B, Lk, nhead, D, rope_base, rope_interleaved, diag);
    }

    // 4. Optional QASSMax scaling on Q (ss_in is pre-populated with log(Lk) before the block loop -> zero sync!)
    if (blk.ssmax) |ss| {
        try eng.linear(sc.ss_in, ss.base_fc1, sc.ss_base_hid, 1, false, diag);
        try eng.geluInplace(sc.ss_base_hid, 64, diag);
        try eng.linear(sc.ss_base_hid, ss.base_fc2, sc.ss_base_out, 1, false, diag);

        // query_mlp applied to each head vector [nq * nhead, D]
        const n_heads_total = nq * nhead;
        try eng.linear(sc.q, ss.query_fc1, sc.ss_q_hid, n_heads_total, false, diag);
        try eng.geluInplace(sc.ss_q_hid, n_heads_total * 64, diag);
        try eng.linear(sc.ss_q_hid, ss.query_fc2, sc.ss_q_out, n_heads_total, false, diag);

        try eng.qassmaxApply(sc.q, sc.ss_base_out, sc.ss_q_out, nq, nhead, D, diag);
    }

    // 5. Batched SDPA
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    try eng.sdpaBatched(sc.q, sc.k, sc.v, sc.attn_out, B, Lq, Lk, nhead, nhead, D, scale, 0, diag);

    // 6. Output projection + residual
    try eng.linear(sc.attn_out, blk.out_proj, sc.proj_out, nq, false, diag);
    if (out.ptr != q_in.ptr) {
        try eng.sync(diag);
        @memcpy(out.slice(f32)[0 .. nq * E], q_in.slice(f32)[0 .. nq * E]);
    }
    try eng.addScaled(out, sc.proj_out, nq * E, 1.0, diag);

    // 7. Pre-norm FFN (Linear1 -> GELU -> Linear2) + residual
    try eng.layerNorm(out, blk.norm2.w, blk.norm2.b, sc.ff_norm, nq, E, 1e-5, diag);
    try eng.linear(sc.ff_norm, blk.linear1, sc.ff_hid, nq, false, diag);
    try eng.geluInplace(sc.ff_hid, nq * blk.linear1.w.rows, diag);
    try eng.linear(sc.ff_hid, blk.linear2, out, nq, true, diag);
}

fn loadLn(eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !LayerNormWeights {
    var wbuf: [160]u8 = undefined;
    var bbuf: [160]u8 = undefined;
    const wk = std.fmt.bufPrint(&wbuf, "{s}.weight", .{prefix}) catch unreachable;
    const bk = std.fmt.bufPrint(&bbuf, "{s}.bias", .{prefix}) catch unreachable;
    const w = try eng.loadF32Tensor(store, wk, diag);
    errdefer w.deinit();
    const b: ?metal.Buffer = if (store.has(bk)) try eng.loadF32Tensor(store, bk, diag) else null;
    return .{ .w = w, .b = b };
}

fn loadSplitQkv(eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !struct { q: compute.Linear, k: compute.Linear, v: compute.Linear } {
    var wbuf: [160]u8 = undefined;
    var bbuf: [160]u8 = undefined;
    const wk = std.fmt.bufPrint(&wbuf, "{s}.attn.in_proj_weight", .{prefix}) catch unreachable;
    const bk = std.fmt.bufPrint(&bbuf, "{s}.attn.in_proj_bias", .{prefix}) catch unreachable;

    const winfo = store.get(wk) orelse return error.TensorNotFound;
    const E = winfo.shape[1];
    if (winfo.shape[0] != 3 * E) return error.ShapeMismatch;

    const full_w = try std.heap.smp_allocator.alloc(f32, 3 * E * E);
    defer std.heap.smp_allocator.free(full_w);
    _ = try store.readF32Into(wk, full_w);

    var full_b: ?[]f32 = null;
    defer if (full_b) |fb| std.heap.smp_allocator.free(fb);
    if (store.has(bk)) {
        full_b = try std.heap.smp_allocator.alloc(f32, 3 * E);
        _ = try store.readF32Into(bk, full_b.?);
    }

    var out: [3]compute.Linear = undefined;
    var loaded: usize = 0;
    errdefer for (out[0..loaded]) |l| l.deinit();

    for (0..3) |s| {
        const src_w = full_w[s * E * E .. (s + 1) * E * E];
        const weight = try eng.makeWeightFromF32(src_w, E, E, diag);
        errdefer weight.deinit();

        var bias_buf: ?metal.Buffer = null;
        if (full_b) |fb| {
            const bb = try eng.allocF32Uninit(E, diag);
            @memcpy(bb.slice(f32)[0..E], fb[s * E .. (s + 1) * E]);
            bias_buf = bb;
        }
        out[s] = .{ .w = weight, .b = bias_buf };
        loaded += 1;
    }

    return .{ .q = out[0], .k = out[1], .v = out[2] };
}

fn loadNano(allocator: Allocator, eng: *compute.Engine, store: *const st.Store, diag: *metal.Diag) !Model {
    var cfg: Config = .{ .is_nano = true };
    const in_info = store.get("x_embed.weight") orelse return error.InvalidCheckpoint;
    cfg.embed_dim = in_info.shape[0];
    cfg.col_feature_group_size = in_info.shape[1];

    const ind_info = store.get("col_blocks.0.inducing_vectors") orelse return error.InvalidCheckpoint;
    cfg.col_num_inds = ind_info.shape[ind_info.ndim - 2];

    const cls_info = store.get("row_cls_tokens") orelse return error.InvalidCheckpoint;
    cfg.row_num_cls = cls_info.shape[cls_info.ndim - 2];

    const dec2_info = store.get("out_mlp.2.weight") orelse return error.InvalidCheckpoint;
    const y_info = store.get("y_embed_in.weight") orelse return error.InvalidCheckpoint;
    if (y_info.shape[1] == 1) {
        cfg.max_classes = 0;
        cfg.num_quantiles = dec2_info.shape[0];
    } else {
        cfg.max_classes = y_info.shape[1];
        cfg.num_quantiles = 0;
    }

    // Count blocks dynamically
    var n_col: usize = 0;
    while (true) : (n_col += 1) {
        var b: [64]u8 = undefined;
        if (!store.has(std.fmt.bufPrint(&b, "col_blocks.{d}.inducing_vectors", .{n_col}) catch unreachable)) break;
    }
    var n_row: usize = 0;
    while (true) : (n_row += 1) {
        var b: [64]u8 = undefined;
        if (!store.has(std.fmt.bufPrint(&b, "row_blocks.{d}.in_proj_weight", .{n_row}) catch unreachable)) break;
    }
    var n_icl: usize = 0;
    while (true) : (n_icl += 1) {
        var b: [64]u8 = undefined;
        if (!store.has(std.fmt.bufPrint(&b, "icl_blocks.{d}.in_proj_weight", .{n_icl}) catch unreachable)) break;
    }
    cfg.col_num_blocks = n_col;
    cfg.row_num_blocks = n_row;
    cfg.icl_num_blocks = n_icl;

    if (store.getMeta("config")) |cfg_json| {
        if (std.json.parseFromSlice(std.json.Value, allocator, cfg_json, .{})) |parsed| {
            defer parsed.deinit();
            if (parsed.value == .object) {
                const obj = parsed.value.object;
                if (obj.get("col_nhead")) |v| if (v == .integer) {
                    cfg.col_nhead = @intCast(v.integer);
                };
                if (obj.get("row_nhead")) |v| if (v == .integer) {
                    cfg.row_nhead = @intCast(v.integer);
                };
                if (obj.get("icl_nhead")) |v| if (v == .integer) {
                    cfg.icl_nhead = @intCast(v.integer);
                };
            }
        } else |_| {}
    }

    const col_in_linear = try eng.loadLinear(store, "x_embed.weight", "x_embed.bias", diag);
    errdefer col_in_linear.deinit();
    const col_y_w = (try store.readF32Alloc(allocator, "y_embed_in.weight")).data;
    errdefer allocator.free(col_y_w);
    const col_y_b = (try store.readF32Alloc(allocator, "y_embed_in.bias")).data;
    errdefer allocator.free(col_y_b);

    const col_blocks = try allocator.alloc(IsabBlock, cfg.col_num_blocks);
    var col_loaded: usize = 0;
    errdefer {
        for (col_blocks[0..col_loaded]) |b| b.deinit();
        allocator.free(col_blocks);
    }
    for (0..cfg.col_num_blocks) |i| {
        var b1: [128]u8 = undefined;
        var b2: [128]u8 = undefined;
        var b3: [128]u8 = undefined;
        const ind_vectors = try eng.loadF32Tensor(store, std.fmt.bufPrint(&b1, "col_blocks.{d}.inducing_vectors", .{i}) catch unreachable, diag);
        errdefer ind_vectors.deinit();
        const attn1 = try loadNanoBlock(eng, store, std.fmt.bufPrint(&b2, "col_blocks.{d}.tfm1", .{i}) catch unreachable, diag);
        errdefer attn1.deinit();
        const attn2 = try loadNanoBlock(eng, store, std.fmt.bufPrint(&b3, "col_blocks.{d}.tfm2", .{i}) catch unreachable, diag);
        col_blocks[i] = .{ .ind_vectors = ind_vectors, .attn1 = attn1, .attn2 = attn2 };
        col_loaded += 1;
    }

    const row_cls_tokens = try eng.loadF32Tensor(store, "row_cls_tokens", diag);
    errdefer row_cls_tokens.deinit();
    const row_out_ln = try loadLn(eng, store, "row_ln", diag);
    errdefer row_out_ln.deinit();

    const row_blocks = try allocator.alloc(MhaBlock, cfg.row_num_blocks);
    var row_loaded: usize = 0;
    errdefer {
        for (row_blocks[0..row_loaded]) |b| b.deinit();
        allocator.free(row_blocks);
    }
    for (0..cfg.row_num_blocks) |i| {
        var b1: [128]u8 = undefined;
        row_blocks[i] = try loadNanoBlock(eng, store, std.fmt.bufPrint(&b1, "row_blocks.{d}", .{i}) catch unreachable, diag);
        row_loaded += 1;
    }

    const icl_y_w = (try store.readF32Alloc(allocator, "y_embed_icl.weight")).data;
    errdefer allocator.free(icl_y_w);
    const icl_y_b = (try store.readF32Alloc(allocator, "y_embed_icl.bias")).data;
    errdefer allocator.free(icl_y_b);

    const icl_blocks = try allocator.alloc(MhaBlock, cfg.icl_num_blocks);
    var icl_loaded: usize = 0;
    errdefer {
        for (icl_blocks[0..icl_loaded]) |b| b.deinit();
        allocator.free(icl_blocks);
    }
    for (0..cfg.icl_num_blocks) |i| {
        var b1: [128]u8 = undefined;
        icl_blocks[i] = try loadNanoBlock(eng, store, std.fmt.bufPrint(&b1, "icl_blocks.{d}", .{i}) catch unreachable, diag);
        icl_loaded += 1;
    }

    const icl_ln = try loadLn(eng, store, "out_ln", diag);
    errdefer icl_ln.deinit();
    const icl_dec0 = try eng.loadLinear(store, "out_mlp.0.weight", "out_mlp.0.bias", diag);
    errdefer icl_dec0.deinit();
    const icl_dec2 = try eng.loadLinear(store, "out_mlp.2.weight", "out_mlp.2.bias", diag);

    return .{
        .allocator = allocator,
        .cfg = cfg,
        .col_in_linear = col_in_linear,
        .col_y_w = col_y_w,
        .col_y_b = col_y_b,
        .col_blocks = col_blocks,
        .row_cls_tokens = row_cls_tokens,
        .row_blocks = row_blocks,
        .row_out_ln = row_out_ln,
        .icl_y_w = icl_y_w,
        .icl_y_b = icl_y_b,
        .icl_blocks = icl_blocks,
        .icl_ln = icl_ln,
        .icl_dec0 = icl_dec0,
        .icl_dec2 = icl_dec2,
    };
}

fn loadNanoSplitQkv(eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !struct { q: compute.Linear, k: compute.Linear, v: compute.Linear } {
    var wbuf: [160]u8 = undefined;
    var bbuf: [160]u8 = undefined;
    const wk = std.fmt.bufPrint(&wbuf, "{s}.in_proj_weight", .{prefix}) catch unreachable;
    const bk = std.fmt.bufPrint(&bbuf, "{s}.in_proj_bias", .{prefix}) catch unreachable;
    const winfo = store.get(wk) orelse return error.TensorNotFound;
    const E = winfo.shape[1];
    if (winfo.shape[0] != 3 * E) return error.ShapeMismatch;

    const full_w = try std.heap.smp_allocator.alloc(f32, 3 * E * E);
    defer std.heap.smp_allocator.free(full_w);
    _ = try store.readF32Into(wk, full_w);

    var full_b: ?[]f32 = null;
    defer if (full_b) |fb| std.heap.smp_allocator.free(fb);
    if (store.has(bk)) {
        full_b = try std.heap.smp_allocator.alloc(f32, 3 * E);
        _ = try store.readF32Into(bk, full_b.?);
    }

    var out: [3]compute.Linear = undefined;
    var loaded: usize = 0;
    errdefer for (out[0..loaded]) |l| l.deinit();
    for (0..3) |s| {
        const weight = try eng.makeWeightFromF32(full_w[s * E * E .. (s + 1) * E * E], E, E, diag);
        errdefer weight.deinit();
        var bias_buf: ?metal.Buffer = null;
        if (full_b) |fb| {
            const bb = try eng.allocF32Uninit(E, diag);
            @memcpy(bb.slice(f32)[0..E], fb[s * E .. (s + 1) * E]);
            bias_buf = bb;
        }
        out[s] = .{ .w = weight, .b = bias_buf };
        loaded += 1;
    }
    return .{ .q = out[0], .k = out[1], .v = out[2] };
}

fn loadNanoBlock(eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !MhaBlock {
    var k1: [160]u8 = undefined;
    var k2: [160]u8 = undefined;

    const norm1 = try loadLn(eng, store, std.fmt.bufPrint(&k1, "{s}.ln_attn", .{prefix}) catch unreachable, diag);
    errdefer norm1.deinit();
    const norm2 = try loadLn(eng, store, std.fmt.bufPrint(&k1, "{s}.ln_mlp", .{prefix}) catch unreachable, diag);
    errdefer norm2.deinit();

    const qkv = try loadNanoSplitQkv(eng, store, prefix, diag);
    errdefer {
        qkv.q.deinit();
        qkv.k.deinit();
        qkv.v.deinit();
    }

    const out_proj = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.out_proj.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.out_proj.bias", .{prefix}) catch unreachable,
        diag,
    );
    errdefer out_proj.deinit();

    const linear1 = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.mlp.0.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.mlp.0.bias", .{prefix}) catch unreachable,
        diag,
    );
    errdefer linear1.deinit();

    const linear2 = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.mlp.2.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.mlp.2.bias", .{prefix}) catch unreachable,
        diag,
    );
    errdefer linear2.deinit();

    var ssmax: ?QassmaxWeights = null;
    const ss_probe = std.fmt.bufPrint(&k1, "{s}.ssmax_layer.base_mlp.0.weight", .{prefix}) catch unreachable;
    if (store.has(ss_probe)) {
        const base_fc1 = try eng.loadLinear(
            store,
            std.fmt.bufPrint(&k1, "{s}.ssmax_layer.base_mlp.0.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k2, "{s}.ssmax_layer.base_mlp.0.bias", .{prefix}) catch unreachable,
            diag,
        );
        errdefer base_fc1.deinit();
        const base_fc2 = try eng.loadLinear(
            store,
            std.fmt.bufPrint(&k1, "{s}.ssmax_layer.base_mlp.2.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k2, "{s}.ssmax_layer.base_mlp.2.bias", .{prefix}) catch unreachable,
            diag,
        );
        errdefer base_fc2.deinit();
        const query_fc1 = try eng.loadLinear(
            store,
            std.fmt.bufPrint(&k1, "{s}.ssmax_layer.query_mlp.0.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k2, "{s}.ssmax_layer.query_mlp.0.bias", .{prefix}) catch unreachable,
            diag,
        );
        errdefer query_fc1.deinit();
        const query_fc2 = try eng.loadLinear(
            store,
            std.fmt.bufPrint(&k1, "{s}.ssmax_layer.query_mlp.2.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k2, "{s}.ssmax_layer.query_mlp.2.bias", .{prefix}) catch unreachable,
            diag,
        );
        ssmax = .{ .base_fc1 = base_fc1, .base_fc2 = base_fc2, .query_fc1 = query_fc1, .query_fc2 = query_fc2 };
    }

    return .{
        .norm1 = norm1,
        .norm2 = norm2,
        .q_proj = qkv.q,
        .k_proj = qkv.k,
        .v_proj = qkv.v,
        .out_proj = out_proj,
        .linear1 = linear1,
        .linear2 = linear2,
        .ssmax = ssmax,
    };
}

fn loadMhaBlock(eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !MhaBlock {
    var k1: [160]u8 = undefined;
    var k2: [160]u8 = undefined;

    const norm1 = try loadLn(eng, store, std.fmt.bufPrint(&k1, "{s}.norm1", .{prefix}) catch unreachable, diag);
    errdefer norm1.deinit();
    const norm2 = try loadLn(eng, store, std.fmt.bufPrint(&k1, "{s}.norm2", .{prefix}) catch unreachable, diag);
    errdefer norm2.deinit();

    const qkv = try loadSplitQkv(eng, store, prefix, diag);
    errdefer {
        qkv.q.deinit();
        qkv.k.deinit();
        qkv.v.deinit();
    }

    const out_proj = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.attn.out_proj.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.attn.out_proj.bias", .{prefix}) catch unreachable,
        diag,
    );
    errdefer out_proj.deinit();

    const linear1 = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.linear1.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.linear1.bias", .{prefix}) catch unreachable,
        diag,
    );
    errdefer linear1.deinit();

    const linear2 = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.linear2.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.linear2.bias", .{prefix}) catch unreachable,
        diag,
    );
    errdefer linear2.deinit();

    var ssmax: ?QassmaxWeights = null;
    const ss_probe = std.fmt.bufPrint(&k1, "{s}.attn.ssmax_layer.base_mlp.0.weight", .{prefix}) catch unreachable;
    if (store.has(ss_probe)) {
        const base_fc1 = try eng.loadLinear(
            store,
            std.fmt.bufPrint(&k1, "{s}.attn.ssmax_layer.base_mlp.0.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k2, "{s}.attn.ssmax_layer.base_mlp.0.bias", .{prefix}) catch unreachable,
            diag,
        );
        errdefer base_fc1.deinit();
        const base_fc2 = try eng.loadLinear(
            store,
            std.fmt.bufPrint(&k1, "{s}.attn.ssmax_layer.base_mlp.2.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k2, "{s}.attn.ssmax_layer.base_mlp.2.bias", .{prefix}) catch unreachable,
            diag,
        );
        errdefer base_fc2.deinit();
        const query_fc1 = try eng.loadLinear(
            store,
            std.fmt.bufPrint(&k1, "{s}.attn.ssmax_layer.query_mlp.0.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k2, "{s}.attn.ssmax_layer.query_mlp.0.bias", .{prefix}) catch unreachable,
            diag,
        );
        errdefer query_fc1.deinit();
        const query_fc2 = try eng.loadLinear(
            store,
            std.fmt.bufPrint(&k1, "{s}.attn.ssmax_layer.query_mlp.2.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k2, "{s}.attn.ssmax_layer.query_mlp.2.bias", .{prefix}) catch unreachable,
            diag,
        );
        ssmax = .{ .base_fc1 = base_fc1, .base_fc2 = base_fc2, .query_fc1 = query_fc1, .query_fc2 = query_fc2 };
    }

    return .{
        .norm1 = norm1,
        .norm2 = norm2,
        .q_proj = qkv.q,
        .k_proj = qkv.k,
        .v_proj = qkv.v,
        .out_proj = out_proj,
        .linear1 = linear1,
        .linear2 = linear2,
        .ssmax = ssmax,
    };
}
