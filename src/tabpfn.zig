//! Pure-Zig + Apple Metal / SIMD CPU implementation of TabPFN v3.5 (Unified Classifier & Regressor).
//!
//! Directly reads official `tabpfn-v3.5-*.safetensors` via zero-copy `mmap` with zero conversion
//! and zero Python/PyTorch runtime dependencies.
//!
//! Architecture (4 stages):
//!   0. Raw preprocessing (NaN/Inf indicators, mean imputation, midrank ECDF, TorchStandardScaler),
//!      circular feature grouping (`(c + 2^i) % C`, group_size=3), and `FourierPlusMetadataFeatureGroupEmbedder`.
//!   1. `FeatureDistributionEmbedder`: 3 ISAB blocks (128 inducing points, RMSNorm, QK-Norm, QASSMax).
//!   2. `ColumnAggregator`: prepend 8 CLS tokens, 3 RoPE Transformer blocks (base=100000, split-half,
//!      QK-Norm), last block CLS-only cross-attention readout, `out_ln`, flatten -> 1024.
//!   3. `ICLTransformer`: 24 pre-RMSNorm blocks (D=1024, H=16, QK-Norm, QASSMax, MQA test KV heads = 1).
//!   4. Unified `MultiTaskHeads`:
//!      - Classification: `mlp_classification` + 6-head `ManyClassDecoder` (up to 160 classes, QASSMax).
//!      - Regression: `mlp_regression` + 5000-bucket bar distribution projection (`regression_borders`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const compute = @import("compute.zig");
const metal = @import("metal.zig");
const st = @import("safetensors.zig");

const RMS_EPS: f32 = std.math.floatEps(f32);
const LN_EPS: f32 = 1e-5;

pub const TaskType = enum {
    multiclass,
    regression,
};

pub const Config = struct {
    embed_dim: usize = 128,
    feature_group_size: usize = 3,
    fourier_num_freq: usize = 32,
    ecdf_num_freq: usize = 4,
    ecdf_num_buckets: usize = 8192,
    dist_num_blocks: usize = 3,
    dist_num_heads: usize = 8,
    dist_num_inds: usize = 128,
    agg_num_blocks: usize = 3,
    agg_num_heads: usize = 8,
    agg_num_cls: usize = 8,
    agg_rope_base: f32 = 100000.0,
    icl_num_blocks: usize = 24,
    icl_num_heads: usize = 16,
    icl_num_kv_heads_test: usize = 1,
    decoder_num_heads: usize = 6,
    decoder_head_dim: usize = 64,
    max_num_classes: usize = 160,
    num_buckets: usize = 5000,
    ff_factor: usize = 2,
};

const LnWeights = struct {
    w: metal.Buffer,
    b: metal.Buffer,

    fn deinit(self: LnWeights) void {
        self.w.deinit();
        self.b.deinit();
    }
};

const QassmaxWeights = struct {
    base_fc1: compute.Linear,
    base_fc2: compute.Linear,
    query_fc1: compute.Linear,
    query_fc2: compute.Linear,

    fn deinit(self: QassmaxWeights) void {
        self.base_fc1.deinit();
        self.base_fc2.deinit();
        self.query_fc1.deinit();
        self.query_fc2.deinit();
    }
};

const CrossAttnBlock = struct {
    ln_q: metal.Buffer,
    ln_kv: metal.Buffer,
    ln2: metal.Buffer,
    q_proj: compute.Linear,
    kv_proj: compute.Linear, // fused [2E, E]
    out_proj: compute.Linear,
    q_norm: metal.Buffer,
    k_norm: metal.Buffer,
    mlp0: compute.Linear,
    mlp2: compute.Linear,
    ssmax: ?QassmaxWeights = null,

    fn deinit(self: CrossAttnBlock) void {
        self.ln_q.deinit();
        self.ln_kv.deinit();
        self.ln2.deinit();
        self.q_proj.deinit();
        self.kv_proj.deinit();
        self.out_proj.deinit();
        self.q_norm.deinit();
        self.k_norm.deinit();
        self.mlp0.deinit();
        self.mlp2.deinit();
        if (self.ssmax) |s| s.deinit();
    }
};

const DistLayer = struct {
    ind_vectors: metal.Buffer, // [128, 128]
    blk1: CrossAttnBlock,
    blk2: CrossAttnBlock,

    fn deinit(self: DistLayer) void {
        self.ind_vectors.deinit();
        self.blk1.deinit();
        self.blk2.deinit();
    }
};

const AggBlock = struct {
    ln: metal.Buffer,
    ln_mlp: metal.Buffer,
    qkv_proj: ?compute.Linear = null, // fused [3E, E] for self-attn blocks
    q_proj: ?compute.Linear = null, // [E, E] for final CLS cross-attn block
    kv_proj: ?compute.Linear = null, // fused [2E, E] for final CLS cross-attn block
    out_proj: compute.Linear,
    q_norm: metal.Buffer,
    k_norm: metal.Buffer,
    mlp0: compute.Linear,
    mlp2: compute.Linear,

    fn deinit(self: AggBlock) void {
        self.ln.deinit();
        self.ln_mlp.deinit();
        if (self.qkv_proj) |l| l.deinit();
        if (self.q_proj) |l| l.deinit();
        if (self.kv_proj) |l| l.deinit();
        self.out_proj.deinit();
        self.q_norm.deinit();
        self.k_norm.deinit();
        self.mlp0.deinit();
        self.mlp2.deinit();
    }
};

const IclBlock = struct {
    ln: metal.Buffer,
    ln_mlp: metal.Buffer,
    q_proj: compute.Linear,
    kv_proj: compute.Linear, // fused [2E, E]
    out_proj: compute.Linear,
    q_norm: metal.Buffer,
    k_norm: metal.Buffer,
    ssmax: QassmaxWeights,
    mlp0: compute.Linear,
    mlp2: compute.Linear,

    fn deinit(self: IclBlock) void {
        self.ln.deinit();
        self.ln_mlp.deinit();
        self.q_proj.deinit();
        self.kv_proj.deinit();
        self.out_proj.deinit();
        self.q_norm.deinit();
        self.k_norm.deinit();
        self.ssmax.deinit();
        self.mlp0.deinit();
        self.mlp2.deinit();
    }
};

const PreHeadMlp = struct {
    norm: metal.Buffer,
    mlp0: compute.Linear,
    mlp2: compute.Linear,

    fn deinit(self: PreHeadMlp) void {
        self.norm.deinit();
        self.mlp0.deinit();
        self.mlp2.deinit();
    }
};

pub const Model = struct {
    allocator: Allocator,
    cfg: Config,
    // Stage 0: x_embed
    x_fourier_freq: []f32, // [3, 32]
    x_fourier_lin: compute.Linear, // [128, 64]
    x_meta_lin: compute.Linear, // [128, 30]
    x_ln: LnWeights, // [128]
    // Col y_encoder
    col_y_cls_emb: []f32, // [160, 128]
    col_y_reg_w: []f32, // [128]
    col_y_reg_b: []f32, // [128]
    col_y_ln_w: []f32, // [128]
    col_y_ln_b: []f32, // [128]
    // Stage 1: distribution embedder
    dist_layers: []DistLayer,
    // Stage 2: column aggregator
    agg_cls_tokens: metal.Buffer, // [8, 128]
    agg_blocks: []AggBlock,
    agg_out_ln: metal.Buffer, // [128]
    // Stage 3: ICL y_encoder + 24 blocks + output_norm
    icl_y_cls_emb: []f32, // [160, 1024]
    icl_y_reg_w: []f32, // [1024]
    icl_y_reg_b: []f32, // [1024]
    icl_y_ln_w: []f32, // [1024]
    icl_y_ln_b: []f32, // [1024]
    icl_blocks: []IclBlock,
    output_norm: metal.Buffer, // [1024]
    // Stage 4: MultiTaskHeads
    mlp_cls: PreHeadMlp,
    mlp_reg: PreHeadMlp,
    dec_q_proj: compute.Linear, // [384, 1024] with bias
    dec_k_proj: compute.Linear, // [384, 1024] with bias
    dec_ssmax: ?QassmaxWeights,
    reg_out_proj: compute.Linear, // [5000, 1024] with bias
    reg_borders: []f32, // [5001]

    pub fn load(allocator: Allocator, eng: *compute.Engine, path: []const u8, diag: *metal.Diag) !Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        var cfg: Config = .{};
        if (store.getMeta("config")) |cfg_json| {
            if (std.json.parseFromSlice(std.json.Value, allocator, cfg_json, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    const obj = parsed.value.object;
                    if (obj.get("embed_dim")) |v| if (v == .integer) {
                        cfg.embed_dim = @intCast(v.integer);
                    };
                    if (obj.get("feature_group_size")) |v| if (v == .integer) {
                        cfg.feature_group_size = @intCast(v.integer);
                    };
                    if (obj.get("fourier_encoding_num_frequencies")) |v| if (v == .integer) {
                        cfg.fourier_num_freq = @intCast(v.integer);
                    };
                    if (obj.get("cell_ecdf_num_frequencies")) |v| if (v == .integer) {
                        cfg.ecdf_num_freq = @intCast(v.integer);
                    };
                    if (obj.get("cell_ecdf_num_buckets")) |v| if (v == .integer) {
                        cfg.ecdf_num_buckets = @intCast(v.integer);
                    };
                    if (obj.get("dist_embed_num_blocks")) |v| if (v == .integer) {
                        cfg.dist_num_blocks = @intCast(v.integer);
                    };
                    if (obj.get("dist_embed_num_heads")) |v| if (v == .integer) {
                        cfg.dist_num_heads = @intCast(v.integer);
                    };
                    if (obj.get("dist_embed_num_inducing_points")) |v| if (v == .integer) {
                        cfg.dist_num_inds = @intCast(v.integer);
                    };
                    if (obj.get("feat_agg_num_blocks")) |v| if (v == .integer) {
                        cfg.agg_num_blocks = @intCast(v.integer);
                    };
                    if (obj.get("feat_agg_num_heads")) |v| if (v == .integer) {
                        cfg.agg_num_heads = @intCast(v.integer);
                    };
                    if (obj.get("feat_agg_num_cls_tokens")) |v| if (v == .integer) {
                        cfg.agg_num_cls = @intCast(v.integer);
                    };
                    if (obj.get("feat_agg_rope_base")) |v| {
                        if (v == .integer) cfg.agg_rope_base = @floatFromInt(v.integer);
                        if (v == .float) cfg.agg_rope_base = @floatCast(v.float);
                    }
                    if (obj.get("nlayers")) |v| if (v == .integer) {
                        cfg.icl_num_blocks = @intCast(v.integer);
                    };
                    if (obj.get("icl_num_heads")) |v| if (v == .integer) {
                        cfg.icl_num_heads = @intCast(v.integer);
                    };
                    if (obj.get("icl_num_kv_heads_test")) |v| if (v == .integer) {
                        cfg.icl_num_kv_heads_test = @intCast(v.integer);
                    };
                    if (obj.get("decoder_num_heads")) |v| if (v == .integer) {
                        cfg.decoder_num_heads = @intCast(v.integer);
                    };
                    if (obj.get("decoder_head_dim")) |v| if (v == .integer) {
                        cfg.decoder_head_dim = @intCast(v.integer);
                    };
                    if (obj.get("max_num_classes")) |v| if (v == .integer) {
                        cfg.max_num_classes = @intCast(v.integer);
                    };
                    if (obj.get("num_buckets")) |v| if (v == .integer) {
                        cfg.num_buckets = @intCast(v.integer);
                    };
                    if (obj.get("ff_factor")) |v| if (v == .integer) {
                        cfg.ff_factor = @intCast(v.integer);
                    };
                }
            } else |_| {}
        }

        const x_fourier_freq = (try store.readF32Alloc(allocator, "x_embed.fourier.frequencies")).data;
        errdefer allocator.free(x_fourier_freq);
        const x_fourier_lin = try eng.loadLinear(&store, "x_embed.fourier.in_linear.weight", null, diag);
        errdefer x_fourier_lin.deinit();
        // Keep metadata_linear in FP32 to match TabPFN v3.5's explicit fp32 metadata projection!
        const x_meta_lin: compute.Linear = blk: {
            const info = store.get("x_embed.metadata_linear.weight") orelse return error.TensorNotFound;
            const buf = try eng.loadF32Tensor(&store, "x_embed.metadata_linear.weight", diag);
            break :blk .{ .w = .{ .buf = buf, .dtype = .f32, .rows = info.shape[0], .cols = info.shape[1] }, .b = null };
        };
        errdefer x_meta_lin.deinit();
        const x_ln = try loadLn(eng, &store, "x_embed.layernorm", diag);
        errdefer x_ln.deinit();

        const col_y_cls_emb = (try store.readF32Alloc(allocator, "col_y_encoder.multiclass.embedding.weight")).data;
        errdefer allocator.free(col_y_cls_emb);
        const col_y_reg_w = (try store.readF32Alloc(allocator, "col_y_encoder.regression.weight")).data;
        errdefer allocator.free(col_y_reg_w);
        const col_y_reg_b = (try store.readF32Alloc(allocator, "col_y_encoder.regression.bias")).data;
        errdefer allocator.free(col_y_reg_b);
        const col_y_ln_w = (try store.readF32Alloc(allocator, "col_y_layernorm.weight")).data;
        errdefer allocator.free(col_y_ln_w);
        const col_y_ln_b = (try store.readF32Alloc(allocator, "col_y_layernorm.bias")).data;
        errdefer allocator.free(col_y_ln_b);

        const dist_layers = try allocator.alloc(DistLayer, cfg.dist_num_blocks);
        var dist_loaded: usize = 0;
        errdefer {
            for (dist_layers[0..dist_loaded]) |l| l.deinit();
            allocator.free(dist_layers);
        }
        for (0..cfg.dist_num_blocks) |i| {
            var kb: [160]u8 = undefined;
            const iv = try eng.loadF32Tensor(&store, std.fmt.bufPrint(&kb, "feature_distribution_embedder.layers.{d}.inducing_vectors", .{i}) catch unreachable, diag);
            errdefer iv.deinit();
            const b1 = try loadCrossAttnBlock(eng, &store, std.fmt.bufPrint(&kb, "feature_distribution_embedder.layers.{d}.cross_attn_block1", .{i}) catch unreachable, diag);
            errdefer b1.deinit();
            const b2 = try loadCrossAttnBlock(eng, &store, std.fmt.bufPrint(&kb, "feature_distribution_embedder.layers.{d}.cross_attn_block2", .{i}) catch unreachable, diag);
            dist_layers[i] = .{ .ind_vectors = iv, .blk1 = b1, .blk2 = b2 };
            dist_loaded += 1;
        }

        const agg_cls_tokens = try eng.loadF32Tensor(&store, "column_aggregator.cls_tokens", diag);
        errdefer agg_cls_tokens.deinit();
        const agg_out_ln = try eng.loadF32Tensor(&store, "column_aggregator.out_ln.weight", diag);
        errdefer agg_out_ln.deinit();
        const agg_blocks = try allocator.alloc(AggBlock, cfg.agg_num_blocks);
        var agg_loaded: usize = 0;
        errdefer {
            for (agg_blocks[0..agg_loaded]) |b| b.deinit();
            allocator.free(agg_blocks);
        }
        for (0..cfg.agg_num_blocks) |i| {
            var kb: [160]u8 = undefined;
            const is_self = (i < cfg.agg_num_blocks - 1);
            agg_blocks[i] = try loadAggBlock(eng, &store, std.fmt.bufPrint(&kb, "column_aggregator.blocks.{d}", .{i}) catch unreachable, is_self, diag);
            agg_loaded += 1;
        }

        const icl_y_cls_emb = (try store.readF32Alloc(allocator, "icl_y_encoder.multiclass.embedding.weight")).data;
        errdefer allocator.free(icl_y_cls_emb);
        const icl_y_reg_w = (try store.readF32Alloc(allocator, "icl_y_encoder.regression.weight")).data;
        errdefer allocator.free(icl_y_reg_w);
        const icl_y_reg_b = (try store.readF32Alloc(allocator, "icl_y_encoder.regression.bias")).data;
        errdefer allocator.free(icl_y_reg_b);
        const icl_y_ln_w = (try store.readF32Alloc(allocator, "icl_y_layernorm.weight")).data;
        errdefer allocator.free(icl_y_ln_w);
        const icl_y_ln_b = (try store.readF32Alloc(allocator, "icl_y_layernorm.bias")).data;
        errdefer allocator.free(icl_y_ln_b);

        const icl_blocks = try allocator.alloc(IclBlock, cfg.icl_num_blocks);
        var icl_loaded: usize = 0;
        errdefer {
            for (icl_blocks[0..icl_loaded]) |b| b.deinit();
            allocator.free(icl_blocks);
        }
        for (0..cfg.icl_num_blocks) |i| {
            var kb: [160]u8 = undefined;
            icl_blocks[i] = try loadIclBlock(eng, &store, std.fmt.bufPrint(&kb, "icl_blocks.{d}", .{i}) catch unreachable, diag);
            icl_loaded += 1;
        }
        const output_norm = try eng.loadF32Tensor(&store, "output_norm.weight", diag);
        errdefer output_norm.deinit();

        const mlp_cls = try loadPreHeadMlp(eng, &store, "heads.mlp_classification", diag);
        errdefer mlp_cls.deinit();
        const mlp_reg = try loadPreHeadMlp(eng, &store, "heads.mlp_regression", diag);
        errdefer mlp_reg.deinit();
        const dec_q_proj = try eng.loadLinear(&store, "heads.many_class_decoder.q_projection.weight", "heads.many_class_decoder.q_projection.bias", diag);
        errdefer dec_q_proj.deinit();
        const dec_k_proj = try eng.loadLinear(&store, "heads.many_class_decoder.k_projection.weight", "heads.many_class_decoder.k_projection.bias", diag);
        errdefer dec_k_proj.deinit();
        const dec_ssmax: ?QassmaxWeights = if (store.has("heads.many_class_decoder.softmax_scaling_layer.base_mlp.0.weight"))
            try loadQassmax(eng, &store, "heads.many_class_decoder.softmax_scaling_layer", diag)
        else
            null;
        errdefer if (dec_ssmax) |s| s.deinit();
        const reg_out_proj = try eng.loadLinear(&store, "heads.output_projection.weight", "heads.output_projection.bias", diag);
        errdefer reg_out_proj.deinit();
        const reg_borders = (try store.readF32Alloc(allocator, "heads.regression_borders")).data;

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .x_fourier_freq = x_fourier_freq,
            .x_fourier_lin = x_fourier_lin,
            .x_meta_lin = x_meta_lin,
            .x_ln = x_ln,
            .col_y_cls_emb = col_y_cls_emb,
            .col_y_reg_w = col_y_reg_w,
            .col_y_reg_b = col_y_reg_b,
            .col_y_ln_w = col_y_ln_w,
            .col_y_ln_b = col_y_ln_b,
            .dist_layers = dist_layers,
            .agg_cls_tokens = agg_cls_tokens,
            .agg_blocks = agg_blocks,
            .agg_out_ln = agg_out_ln,
            .icl_y_cls_emb = icl_y_cls_emb,
            .icl_y_reg_w = icl_y_reg_w,
            .icl_y_reg_b = icl_y_reg_b,
            .icl_y_ln_w = icl_y_ln_w,
            .icl_y_ln_b = icl_y_ln_b,
            .icl_blocks = icl_blocks,
            .output_norm = output_norm,
            .mlp_cls = mlp_cls,
            .mlp_reg = mlp_reg,
            .dec_q_proj = dec_q_proj,
            .dec_k_proj = dec_k_proj,
            .dec_ssmax = dec_ssmax,
            .reg_out_proj = reg_out_proj,
            .reg_borders = reg_borders,
        };
    }

    pub fn deinit(self: *Model) void {
        self.allocator.free(self.x_fourier_freq);
        self.x_fourier_lin.deinit();
        self.x_meta_lin.deinit();
        self.x_ln.deinit();
        self.allocator.free(self.col_y_cls_emb);
        self.allocator.free(self.col_y_reg_w);
        self.allocator.free(self.col_y_reg_b);
        self.allocator.free(self.col_y_ln_w);
        self.allocator.free(self.col_y_ln_b);
        for (self.dist_layers) |l| l.deinit();
        self.allocator.free(self.dist_layers);
        self.agg_cls_tokens.deinit();
        for (self.agg_blocks) |b| b.deinit();
        self.allocator.free(self.agg_blocks);
        self.agg_out_ln.deinit();
        self.allocator.free(self.icl_y_cls_emb);
        self.allocator.free(self.icl_y_reg_w);
        self.allocator.free(self.icl_y_reg_b);
        self.allocator.free(self.icl_y_ln_w);
        self.allocator.free(self.icl_y_ln_b);
        for (self.icl_blocks) |b| b.deinit();
        self.allocator.free(self.icl_blocks);
        self.output_norm.deinit();
        self.mlp_cls.deinit();
        self.mlp_reg.deinit();
        self.dec_q_proj.deinit();
        self.dec_k_proj.deinit();
        if (self.dec_ssmax) |s| s.deinit();
        self.reg_out_proj.deinit();
        self.allocator.free(self.reg_borders);
        self.* = undefined;
    }

    pub fn outDim(self: *const Model, task: TaskType) usize {
        return switch (task) {
            .multiclass => self.cfg.max_num_classes,
            .regression => self.cfg.num_buckets,
        };
    }

    /// Run raw TabPFN v3.5 forward pass matching `TabPFNV3p5.forward(x_R1C, y_N1, task_type=...)`.
    ///
    /// - `x_raw`: raw (unscaled, may contain NaN/Inf) features `[T, C]` where `T = n_train + n_test`.
    /// - `y_train`: target values `[n_train]` (contiguous ints 0..K-1 for multiclass; standardized floats for regression).
    /// - Returns raw logits `[n_test, max_num_classes]` (multiclass) or `[n_test, num_buckets]` (regression).
    pub fn forwardRaw(
        self: *const Model,
        eng: *compute.Engine,
        x_raw: []const f32,
        y_train: []const f32,
        n_train: usize,
        n_test: usize,
        n_features: usize,
        task: TaskType,
        diag: *metal.Diag,
    ) ![]f32 {
        const T = n_train + n_test;
        const C = n_features;
        const E = self.cfg.embed_dim;
        const gsz = self.cfg.feature_group_size;
        const n_freq = self.cfg.fourier_num_freq;
        const n_ecdf_freq = self.cfg.ecdf_num_freq;
        const n_cls = self.cfg.agg_num_cls;
        const D_icl = n_cls * E;

        // ====================================================================
        // Stage 0: Preprocess (NaN/Inf ind, mean imputation, ECDF, StandardScaler)
        //          + circular grouping + FourierPlusMetadataFeatureGroupEmbedder
        // ====================================================================
        const x_scaled = try self.allocator.alloc(f32, T * C);
        defer self.allocator.free(x_scaled);
        const nan_ind = try self.allocator.alloc(f32, T * C);
        defer self.allocator.free(nan_ind);
        const ecdf_ranks = try self.allocator.alloc(f32, T * C);
        defer self.allocator.free(ecdf_ranks);

        try preprocessRaw(self.allocator, x_raw, n_train, T, C, x_scaled, nan_ind, ecdf_ranks);

        // Compute Fourier features [C * T, 2*n_freq] and metadata [C * T, 30] in column-major layout [C, T, ...]
        // so output `col_emb` is directly laid out as [C, T, E] for Stage 1!
        const meta_dim = gsz * 2 + gsz * 2 * n_ecdf_freq; // 6 + 24 = 30
        const fourier_in = try eng.allocF32Uninit(C * T * (2 * n_freq), diag);
        defer fourier_in.deinit();
        const meta_in = try eng.allocF32Uninit(C * T * meta_dim, diag);
        defer meta_in.deinit();

        {
            const fdst = fourier_in.slice(f32);
            const mdst = meta_in.slice(f32);
            const Ctx = struct {
                x_scaled: []const f32,
                nan_ind: []const f32,
                ecdf_ranks: []const f32,
                freqs: []const f32,
                fdst: []f32,
                mdst: []f32,
                T: usize,
                C: usize,
                gsz: usize,
                n_freq: usize,
                n_ecdf_freq: usize,
                meta_dim: usize,
            };
            eng.pool.parallelFor(C, 1, Ctx{
                .x_scaled = x_scaled,
                .nan_ind = nan_ind,
                .ecdf_ranks = ecdf_ranks,
                .freqs = self.x_fourier_freq,
                .fdst = fdst,
                .mdst = mdst,
                .T = T,
                .C = C,
                .gsz = gsz,
                .n_freq = n_freq,
                .n_ecdf_freq = n_ecdf_freq,
                .meta_dim = meta_dim,
            }, struct {
                fn run(ctx: Ctx, c_start: usize, c_end: usize) void {
                    const pi_f: f32 = std.math.pi;
                    for (c_start..c_end) |c| {
                        var cols: [8]usize = undefined;
                        for (0..ctx.gsz) |g| cols[g] = (c + (@as(usize, 1) << @intCast(g))) % ctx.C;
                        for (0..ctx.T) |r| {
                            const foff = (c * ctx.T + r) * (2 * ctx.n_freq);
                            @memset(ctx.fdst[foff .. foff + 2 * ctx.n_freq], 0.0);
                            for (0..ctx.gsz) |g| {
                                const val = ctx.x_scaled[r * ctx.C + cols[g]];
                                for (0..ctx.n_freq) |fi| {
                                    const proj = val * ctx.freqs[g * ctx.n_freq + fi];
                                    ctx.fdst[foff + fi] += @sin(proj);
                                    ctx.fdst[foff + ctx.n_freq + fi] += @cos(proj);
                                }
                            }

                            const moff = (c * ctx.T + r) * ctx.meta_dim;
                            for (0..ctx.gsz) |g| ctx.mdst[moff + g] = ctx.x_scaled[r * ctx.C + cols[g]];
                            for (0..ctx.gsz) |g| ctx.mdst[moff + ctx.gsz + g] = ctx.nan_ind[r * ctx.C + cols[g]];
                            var eoff = moff + 2 * ctx.gsz;
                            for (0..ctx.gsz) |g| {
                                const u = ctx.ecdf_ranks[r * ctx.C + cols[g]];
                                for (0..ctx.n_ecdf_freq) |k| {
                                    const ph = u * pi_f * @as(f32, @floatFromInt(k + 1));
                                    ctx.mdst[eoff + k] = @sin(ph);
                                    ctx.mdst[eoff + ctx.n_ecdf_freq + k] = @cos(ph);
                                }
                                eoff += 2 * ctx.n_ecdf_freq;
                            }
                        }
                    }
                }
            }.run);
        }

        const col_emb = try eng.allocF32Uninit(C * T * E, diag);
        defer col_emb.deinit();
        {
            const tmp_emb = try eng.allocF32Uninit(C * T * E, diag);
            defer tmp_emb.deinit();
            try eng.linear(fourier_in, self.x_fourier_lin, tmp_emb, C * T, false, diag);
            try eng.linear(meta_in, self.x_meta_lin, tmp_emb, C * T, true, diag);
            try eng.layerNorm(tmp_emb, self.x_ln.w, self.x_ln.b, col_emb, C * T, E, LN_EPS, diag);
            try eng.sync(diag);
        }

        // Clean y_train (impute NaN/Inf with train mean; ceil for multiclass)
        const y_clean = try self.allocator.alloc(f32, n_train);
        defer self.allocator.free(y_clean);
        imputeTarget(y_train[0..n_train], task, y_clean);

        // Add col_y_layernorm(col_y_encoder(y_clean)) to train rows [0..n_train] of all C columns
        {
            const y_emb = try self.allocator.alloc(f32, n_train * E);
            defer self.allocator.free(y_emb);
            self.computeTargetEmb(y_clean, task, false, y_emb);
            const ce = col_emb.slice(f32);
            for (0..C) |c| {
                for (0..n_train) |r| {
                    const off = (c * T + r) * E;
                    const yoff = r * E;
                    for (0..E) |e| ce[off + e] += y_emb[yoff + e];
                }
            }
        }

        // ====================================================================
        // Stage 1: FeatureDistributionEmbedder (3 ISAB blocks, B=C, seq=T, E=128)
        // ====================================================================
        {
            const num_inds = self.cfg.dist_num_inds;
            const d_sc = try BlockScratch.init(eng, C, @max(T, num_inds), @max(T, num_inds), num_inds, E, self.cfg.dist_num_heads, E * self.cfg.ff_factor, false, diag);
            defer d_sc.deinit();
            d_sc.ss_in.slice(f32)[0] = @log(@as(f32, @floatFromInt(@max(n_train, 1))));
            const ind_buf = try eng.allocF32Uninit(C * num_inds * E, diag);
            defer ind_buf.deinit();
            const hidden_buf = try eng.allocF32Uninit(C * num_inds * E, diag);
            defer hidden_buf.deinit();
            const src_train = try eng.allocF32Uninit(C * n_train * E, diag);
            defer src_train.deinit();

            for (self.dist_layers) |layer| {
                try eng.broadcastRows(layer.ind_vectors, ind_buf, C, num_inds, E, diag);
                try eng.slice3dPrefix(col_emb, src_train, C, T, n_train, E, diag);
                try runCrossAttnBlock(eng, layer.blk1, ind_buf, src_train, hidden_buf, C, num_inds, n_train, E, self.cfg.dist_num_heads, &d_sc, diag);
                try runCrossAttnBlock(eng, layer.blk2, col_emb, hidden_buf, col_emb, C, T, num_inds, E, self.cfg.dist_num_heads, &d_sc, diag);
            }
            try eng.sync(diag);
        }

        // ====================================================================
        // Stage 2: ColumnAggregator (B=T, seq=n_cls+C, E=128, RoPE + QK-Norm)
        // ====================================================================
        const L_agg = n_cls + C;
        const agg_in = try eng.allocF32Uninit(T * L_agg * E, diag);
        defer agg_in.deinit();
        {
            const cls_src = self.agg_cls_tokens.slice(f32)[0 .. n_cls * E];
            const ce = col_emb.slice(f32);
            const ad = agg_in.slice(f32);
            for (0..T) |r| {
                const rbase = r * L_agg * E;
                @memcpy(ad[rbase .. rbase + n_cls * E], cls_src);
                for (0..C) |c| {
                    const src_off = (c * T + r) * E;
                    const dst_off = rbase + (n_cls + c) * E;
                    @memcpy(ad[dst_off .. dst_off + E], ce[src_off .. src_off + E]);
                }
            }
        }

        const icl_x = try eng.allocF32Uninit(T * D_icl, diag);
        defer icl_x.deinit();
        {
            const a_sc = try BlockScratch.init(eng, T, L_agg, L_agg, 0, E, self.cfg.agg_num_heads, E * self.cfg.ff_factor, true, diag);
            defer a_sc.deinit();

            for (self.agg_blocks[0 .. self.cfg.agg_num_blocks - 1]) |blk| {
                try runAggBlock(eng, blk, agg_in, null, agg_in, T, L_agg, L_agg, E, self.cfg.agg_num_heads, self.cfg.agg_rope_base, &a_sc, diag);
            }

            // Last block: Q = CLS [T, n_cls, E], KV = full agg_in [T, L_agg, E]
            const cls_q = try eng.allocF32Uninit(T * n_cls * E, diag);
            defer cls_q.deinit();
            try eng.slice3dPrefix(agg_in, cls_q, T, L_agg, n_cls, E, diag);
            try runAggBlock(eng, self.agg_blocks[self.cfg.agg_num_blocks - 1], cls_q, agg_in, cls_q, T, n_cls, L_agg, E, self.cfg.agg_num_heads, self.cfg.agg_rope_base, &a_sc, diag);
            try eng.rmsNorm(cls_q, self.agg_out_ln, icl_x, T * n_cls, E, RMS_EPS, diag);
            try eng.sync(diag);
        }

        // ====================================================================
        // Stage 3: ICL Transformer (24 blocks, B=1, seq=T, D_icl=1024, H=16, test Hkv=1)
        // ====================================================================
        {
            const y_icl = try self.allocator.alloc(f32, n_train * D_icl);
            defer self.allocator.free(y_icl);
            self.computeTargetEmb(y_clean, task, true, y_icl);
            const ix = icl_x.slice(f32);
            for (0..n_train * D_icl) |i| ix[i] += y_icl[i];
        }

        {
            const H_icl = self.cfg.icl_num_heads;
            const D_h = D_icl / H_icl;
            const H_kv_test = self.cfg.icl_num_kv_heads_test;
            const i_sc = try BlockScratch.init(eng, 1, T, n_train, T, D_icl, H_icl, D_icl * self.cfg.ff_factor, false, diag);
            defer i_sc.deinit();
            i_sc.ss_in.slice(f32)[0] = @log(@as(f32, @floatFromInt(@max(n_train, 1))));
            const k_test_kv = try eng.allocF32Uninit(n_train * H_kv_test * D_h, diag);
            defer k_test_kv.deinit();
            const v_test_kv = try eng.allocF32Uninit(n_train * H_kv_test * D_h, diag);
            defer v_test_kv.deinit();

            for (self.icl_blocks) |blk| {
                try runIclBlock(eng, blk, icl_x, T, n_train, D_icl, H_icl, H_kv_test, k_test_kv, v_test_kv, &i_sc, diag);
            }
            try eng.rmsNorm(icl_x, self.output_norm, icl_x, T, D_icl, RMS_EPS, diag);
            try eng.sync(diag);
        }

        // ====================================================================
        // Stage 4: Unified MultiTaskHeads
        // ====================================================================
        const out_dim = self.outDim(task);
        const result = try self.allocator.alloc(f32, n_test * out_dim);

        if (task == .regression) {
            const test_emb = icl_x.sub(n_train * D_icl * @sizeOf(f32), n_test * D_icl * @sizeOf(f32));
            const h_buf = try eng.allocF32Uninit(n_test * D_icl, diag);
            defer h_buf.deinit();
            try runPreHeadMlp(eng, self.mlp_reg, test_emb, h_buf, n_test, D_icl, D_icl * self.cfg.ff_factor, diag);

            const logits_buf = try eng.allocF32Uninit(n_test * out_dim, diag);
            defer logits_buf.deinit();
            try eng.linear(h_buf, self.reg_out_proj, logits_buf, n_test, false, diag);
            try eng.sync(diag);

            const ls = logits_buf.slice(f32)[0 .. n_test * out_dim];
            for (0..n_test * out_dim) |i| result[i] = if (std.math.isNan(ls[i])) 0.0 else ls[i];
        } else {
            // Multiclass: ManyClassDecoder
            const all_h = try eng.allocF32Uninit(T * D_icl, diag);
            defer all_h.deinit();
            try runPreHeadMlp(eng, self.mlp_cls, icl_x, all_h, T, D_icl, D_icl * self.cfg.ff_factor, diag);

            const H_dec = self.cfg.decoder_num_heads;
            const D_dec = self.cfg.decoder_head_dim;
            const E_dec = H_dec * D_dec;

            const k_dec = try eng.allocF32Uninit(n_train * E_dec, diag);
            defer k_dec.deinit();
            const q_dec = try eng.allocF32Uninit(n_test * E_dec, diag);
            defer q_dec.deinit();

            const train_h = all_h.sub(0, n_train * D_icl * @sizeOf(f32));
            const test_h = all_h.sub(n_train * D_icl * @sizeOf(f32), n_test * D_icl * @sizeOf(f32));
            try eng.linear(train_h, self.dec_k_proj, k_dec, n_train, false, diag);
            try eng.linear(test_h, self.dec_q_proj, q_dec, n_test, false, diag);

            if (self.dec_ssmax) |ss| {
                const ss_in = try eng.allocF32(1, diag);
                defer ss_in.deinit();
                const ss_bh = try eng.allocF32Uninit(64, diag);
                defer ss_bh.deinit();
                const ss_bo = try eng.allocF32Uninit(E_dec, diag);
                defer ss_bo.deinit();
                const ss_qh = try eng.allocF32Uninit(n_test * H_dec * 64, diag);
                defer ss_qh.deinit();
                const ss_qo = try eng.allocF32Uninit(n_test * E_dec, diag);
                defer ss_qo.deinit();

                ss_in.slice(f32)[0] = @log(@as(f32, @floatFromInt(@max(n_train, 1))));
                try eng.linearGelu(ss_in, ss.base_fc1, ss_bh, 1, diag);
                try eng.linear(ss_bh, ss.base_fc2, ss_bo, 1, false, diag);

                try eng.linearGelu(q_dec, ss.query_fc1, ss_qh, n_test * H_dec, diag);
                try eng.linear(ss_qh, ss.query_fc2, ss_qo, n_test * H_dec, false, diag);
                try eng.qassmaxApply(q_dec, ss_bo, ss_qo, n_test, H_dec, D_dec, diag);
                try eng.sync(diag);
            }

            // Determine num_present_classes from y_train (raw finite targets)
            var max_cls: i64 = 0;
            for (y_train[0..n_train]) |yv| {
                if (!std.math.isNan(yv) and !std.math.isInf(yv)) {
                    const ci: i64 = @intFromFloat(yv);
                    if (ci > max_cls) max_cls = ci;
                }
            }
            const num_present: usize = @min(self.cfg.max_num_classes, @as(usize, @intCast(max_cls + 1)));

            // Run _class_attention in chunks of D_dec=64 classes using GQA sdpaBatched (Hq=6, Hkv=1, D=64)!
            @memset(result, 0.0);
            const v_chunk = try eng.allocF32Uninit(n_train * D_dec, diag);
            defer v_chunk.deinit();
            const o_chunk = try eng.allocF32Uninit(n_test * H_dec * D_dec, diag);
            defer o_chunk.deinit();
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D_dec)));

            var first_cls: usize = 0;
            while (first_cls < num_present) : (first_cls += D_dec) {
                const chunk_c = @min(D_dec, num_present - first_cls);
                const vs = v_chunk.slice(f32)[0 .. n_train * D_dec];
                @memset(vs, 0.0);
                for (0..n_train) |r| {
                    const yv = y_train[r];
                    if (std.math.isNan(yv) or std.math.isInf(yv)) continue;
                    const ci: isize = @intFromFloat(yv);
                    if (ci >= @as(isize, @intCast(first_cls)) and ci < @as(isize, @intCast(first_cls + chunk_c))) {
                        vs[r * D_dec + @as(usize, @intCast(ci)) - first_cls] = 1.0;
                    }
                }
                // Wait: K_dec has H_dec=6 heads, while V_chunk is identical across all 6 heads!
                // Expand V_chunk to [n_train, H_dec, D_dec] so Hq=Hkv=6 matches K_dec's 6 heads.
                const v_exp = try eng.allocF32Uninit(n_train * H_dec * D_dec, diag);
                defer v_exp.deinit();
                {
                    const ve = v_exp.slice(f32);
                    for (0..n_train) |r| {
                        const src_row = vs[r * D_dec .. (r + 1) * D_dec];
                        for (0..H_dec) |h| {
                            @memcpy(ve[(r * H_dec + h) * D_dec .. (r * H_dec + h + 1) * D_dec], src_row);
                        }
                    }
                }
                try eng.sdpaBatched(q_dec, k_dec, v_exp, o_chunk, 1, n_test, n_train, H_dec, H_dec, D_dec, scale, 0, diag);
                try eng.sync(diag);

                const os = o_chunk.slice(f32);
                const inv_h: f32 = 1.0 / @as(f32, @floatFromInt(H_dec));
                for (0..n_test) |r| {
                    for (0..chunk_c) |c| {
                        var avg: f32 = 0.0;
                        for (0..H_dec) |h| avg += os[(r * H_dec + h) * D_dec + c];
                        result[r * out_dim + first_cls + c] = avg * inv_h;
                    }
                }
            }

            // Convert averaged attention probabilities to logits: log(max(p, 1e-5) + 3e-5)
            for (0..n_test * out_dim) |i| {
                const p = @max(result[i], @as(f32, 1e-5)) + 3e-5;
                const lg = @log(p);
                result[i] = if (std.math.isNan(lg)) 0.0 else lg;
            }
        }

        return result;
    }

    fn computeTargetEmb(self: *const Model, y_clean: []const f32, task: TaskType, is_icl: bool, out: []f32) void {
        const D = if (is_icl) self.cfg.agg_num_cls * self.cfg.embed_dim else self.cfg.embed_dim;
        const cls_emb = if (is_icl) self.icl_y_cls_emb else self.col_y_cls_emb;
        const reg_w = if (is_icl) self.icl_y_reg_w else self.col_y_reg_w;
        const reg_b = if (is_icl) self.icl_y_reg_b else self.col_y_reg_b;
        const ln_w = if (is_icl) self.icl_y_ln_w else self.col_y_ln_w;
        const ln_b = if (is_icl) self.icl_y_ln_b else self.col_y_ln_b;

        for (y_clean, 0..) |yv, r| {
            const row = out[r * D .. (r + 1) * D];
            if (task == .multiclass) {
                const cls: usize = @min(self.cfg.max_num_classes - 1, @as(usize, @intFromFloat(@max(0.0, yv))));
                @memcpy(row, cls_emb[cls * D .. (cls + 1) * D]);
            } else {
                for (0..D) |d| row[d] = yv * reg_w[d] + reg_b[d];
            }
            // Apply LayerNorm (eps = 1e-5)
            var sum: f32 = 0.0;
            for (row) |v| sum += v;
            const mean = sum / @as(f32, @floatFromInt(D));
            var vsum: f32 = 0.0;
            for (row) |v| {
                const diff = v - mean;
                vsum += diff * diff;
            }
            const inv_std = 1.0 / @sqrt(vsum / @as(f32, @floatFromInt(D)) + LN_EPS);
            for (0..D) |d| row[d] = (row[d] - mean) * inv_std * ln_w[d] + ln_b[d];
        }
    }
};

// ============================================================================
// High-Level Classification & Regression Predictors
// ============================================================================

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

    const logits = try model.forwardRaw(eng, x_all, y_train, n_train, n_test, n_features, .multiclass, diag);
    defer model.allocator.free(logits);

    const out_dim = model.outDim(.multiclass);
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

    // Standardize y_train (ddof=1)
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

    const logits = try model.forwardRaw(eng, x_all, y_norm, n_train, n_test, n_features, .regression, diag);
    defer model.allocator.free(logits);

    // Compute bar-distribution expected value from `reg_borders[0..num_buckets+1]`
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

// ============================================================================
// Exact Preprocessing Utilities (matching TabPFN v3.5)
// ============================================================================

fn preprocessRaw(
    allocator: Allocator,
    x_raw: []const f32,
    n_train: usize,
    T: usize,
    C: usize,
    x_scaled: []f32,
    nan_ind: []f32,
    ecdf_ranks: []f32,
) !void {
    var col_vals = try allocator.alloc(f32, T);
    defer allocator.free(col_vals);
    var sorted = try allocator.alloc(f32, @max(n_train, 1));
    defer allocator.free(sorted);

    const eps_f32 = std.math.floatEps(f32);

    for (0..C) |c| {
        // 1. Indicators & finite train mean
        var sum: f64 = 0.0;
        var cnt: usize = 0;
        for (0..T) |r| {
            const v = x_raw[r * C + c];
            if (std.math.isNan(v)) {
                nan_ind[r * C + c] = -2.0;
            } else if (std.math.isPositiveInf(v)) {
                nan_ind[r * C + c] = 2.0;
            } else if (std.math.isNegativeInf(v)) {
                nan_ind[r * C + c] = 4.0;
            } else {
                nan_ind[r * C + c] = 0.0;
                if (r < n_train) {
                    sum += @floatCast(v);
                    cnt += 1;
                }
            }
        }
        const raw_mean: f32 = if (cnt > 0) @floatCast(sum / @as(f64, @floatFromInt(cnt))) else 0.0;

        // 2. Impute non-finite with raw_mean
        for (0..T) |r| {
            const v = x_raw[r * C + c];
            col_vals[r] = if (std.math.isFinite(v)) v else raw_mean;
        }

        // 3. TorchStandardScaler on imputed train rows (ddof=1)
        const n_fit = if (n_train > 0) n_train else T;
        var fsum: f64 = 0.0;
        for (0..n_fit) |r| fsum += @floatCast(col_vals[r]);
        const mean: f32 = @floatCast(fsum / @as(f64, @floatFromInt(n_fit)));

        var vsum: f64 = 0.0;
        for (0..n_fit) |r| {
            const d: f64 = @as(f64, @floatCast(col_vals[r])) - @as(f64, @floatCast(mean));
            vsum += d * d;
        }
        var std_val: f32 = if (n_fit > 1) @floatCast(@sqrt(vsum / @as(f64, @floatFromInt(n_fit - 1)))) else 1.0;
        if (std_val == 0.0) std_val = 1.0;

        // Re-align imputed cells to exact scaler `mean` (matches line 2580 of tabpfn_v3_5.py)
        for (0..T) |r| {
            const v = x_raw[r * C + c];
            if (!std.math.isFinite(v)) col_vals[r] = mean;
        }

        // 4. Exact midrank ECDF against imputed train rows (clamped to train extreme midranks)
        for (0..n_fit) |r| sorted[r] = col_vals[r];
        std.mem.sort(f32, sorted[0..n_fit], {}, std.sort.asc(f32));

        // Midrank of lowest and highest train extremes
        const lo_val = sorted[0];
        var lo_right: usize = 0;
        while (lo_right < n_fit and sorted[lo_right] == lo_val) : (lo_right += 1) {}
        const mid_lo: f32 = 0.5 * @as(f32, @floatFromInt(lo_right));

        const hi_val = sorted[n_fit - 1];
        var hi_left: usize = n_fit;
        while (hi_left > 0 and sorted[hi_left - 1] == hi_val) : (hi_left -= 1) {}
        const mid_hi: f32 = 0.5 * @as(f32, @floatFromInt(hi_left + n_fit));

        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n_fit));
        for (0..T) |r| {
            const qv = col_vals[r];
            // lower_bound (first >= qv)
            var lb: usize = 0;
            var hi: usize = n_fit;
            while (lb < hi) {
                const mid = (lb + hi) >> 1;
                if (sorted[mid] < qv) lb = mid + 1 else hi = mid;
            }
            // upper_bound (first > qv)
            var ub: usize = lb;
            hi = n_fit;
            while (ub < hi) {
                const mid = (ub + hi) >> 1;
                if (sorted[mid] <= qv) ub = mid + 1 else hi = mid;
            }
            const raw_cnt: f32 = 0.5 * @as(f32, @floatFromInt(lb + ub));
            ecdf_ranks[r * C + c] = std.math.clamp(raw_cnt, mid_lo, mid_hi) * inv_n;
        }

        // 5. Standard-scaled values clipped to [-100, 100]
        const denom = std_val + eps_f32;
        for (0..T) |r| {
            x_scaled[r * C + c] = std.math.clamp((col_vals[r] - mean) / denom, -100.0, 100.0);
        }
    }
}

fn imputeTarget(y: []const f32, task: TaskType, out: []f32) void {
    var sum: f64 = 0.0;
    var cnt: usize = 0;
    for (y) |v| {
        if (std.math.isFinite(v)) {
            sum += @floatCast(v);
            cnt += 1;
        }
    }
    const mean: f32 = if (cnt > 0) @floatCast(sum / @as(f64, @floatFromInt(cnt))) else 0.0;
    for (y, 0..) |v, i| {
        if (std.math.isFinite(v)) {
            out[i] = v;
        } else {
            out[i] = if (task == .multiclass) @ceil(mean) else mean;
        }
    }
}

// ============================================================================
// Block Execution & Weight Loaders
// ============================================================================

const BlockScratch = struct {
    q_norm: metal.Buffer, // Act
    kv_norm: metal.Buffer, // Act
    q: metal.Buffer,
    k: metal.Buffer,
    v: metal.Buffer,
    qkv_tmp: metal.Buffer,
    attn_out: metal.Buffer,
    proj_out: metal.Buffer,
    ff_norm: metal.Buffer, // Act
    ff_hid: metal.Buffer, // Act
    ss_in: metal.Buffer,
    ss_base_hid: metal.Buffer,
    ss_base_out: metal.Buffer,
    ss_q_hid: metal.Buffer,
    ss_q_out: metal.Buffer,

    fn init(eng: *compute.Engine, B: usize, max_lq: usize, max_lk: usize, max_ss_lq: usize, E: usize, nhead: usize, d_ff: usize, need_qkv3: bool, diag: *metal.Diag) !BlockScratch {
        const q_n = B * max_lq * E;
        const kv_n = B * max_lk * E;
        const qkv_n = @max(if (need_qkv3) 3 * q_n else 0, 2 * kv_n);
        const ss_n = @max(@as(usize, 1), B * max_ss_lq);
        return .{
            .q_norm = try eng.allocActUninit(q_n, diag),
            .kv_norm = try eng.allocActUninit(kv_n, diag),
            .q = try eng.allocF32Uninit(q_n, diag),
            .k = try eng.allocF32Uninit(kv_n, diag),
            .v = try eng.allocF32Uninit(kv_n, diag),
            .qkv_tmp = try eng.allocF32Uninit(qkv_n, diag),
            .attn_out = try eng.allocF32Uninit(q_n, diag),
            .proj_out = try eng.allocF32Uninit(q_n, diag),
            .ff_norm = try eng.allocActUninit(q_n, diag),
            .ff_hid = try eng.allocActUninit(B * max_lq * d_ff, diag),
            .ss_in = try eng.allocF32(1, diag),
            .ss_base_hid = try eng.allocF32Uninit(64, diag),
            .ss_base_out = try eng.allocF32Uninit(E, diag),
            .ss_q_hid = try eng.allocF32Uninit(ss_n * nhead * 64, diag),
            .ss_q_out = try eng.allocF32Uninit(ss_n * E, diag),
        };
    }

    fn deinit(self: BlockScratch) void {
        self.q_norm.deinit();
        self.kv_norm.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.qkv_tmp.deinit();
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

fn applyQassmax(eng: *compute.Engine, q: metal.Buffer, ss: QassmaxWeights, nq: usize, nhead: usize, D: usize, sc: *const BlockScratch, diag: *metal.Diag) !void {
    try eng.linearGelu(sc.ss_in, ss.base_fc1, sc.ss_base_hid, 1, diag);
    try eng.linear(sc.ss_base_hid, ss.base_fc2, sc.ss_base_out, 1, false, diag);

    const nh_total = nq * nhead;
    try eng.linearGelu(q, ss.query_fc1, sc.ss_q_hid, nh_total, diag);
    try eng.linear(sc.ss_q_hid, ss.query_fc2, sc.ss_q_out, nh_total, false, diag);
    try eng.qassmaxApply(q, sc.ss_base_out, sc.ss_q_out, nq, nhead, D, diag);
}

fn runCrossAttnBlock(
    eng: *compute.Engine,
    blk: CrossAttnBlock,
    q_in: metal.Buffer,
    kv_in: metal.Buffer,
    out: metal.Buffer,
    B: usize,
    Lq: usize,
    Lk: usize,
    E: usize,
    nhead: usize,
    sc: *const BlockScratch,
    diag: *metal.Diag,
) !void {
    const D = E / nhead;
    const nq = B * Lq;
    const nkv = B * Lk;

    try eng.rmsNormAct(q_in, blk.ln_q, sc.q_norm, nq, E, RMS_EPS, diag);
    try eng.rmsNormAct(kv_in, blk.ln_kv, sc.kv_norm, nkv, E, RMS_EPS, diag);

    try eng.linearActIn(sc.q_norm, blk.q_proj, sc.q, nq, false, diag);
    try eng.linearActIn(sc.kv_norm, blk.kv_proj, sc.qkv_tmp, nkv, false, diag);
    try eng.splitKv(sc.qkv_tmp, sc.k, sc.v, nkv, E, diag);

    try eng.rmsNorm(sc.q, blk.q_norm, sc.q, nq * nhead, D, RMS_EPS, diag);
    try eng.rmsNorm(sc.k, blk.k_norm, sc.k, nkv * nhead, D, RMS_EPS, diag);

    if (blk.ssmax) |ss| {
        try applyQassmax(eng, sc.q, ss, nq, nhead, D, sc, diag);
    }

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    try eng.sdpaBatched(sc.q, sc.k, sc.v, sc.attn_out, B, Lq, Lk, nhead, nhead, D, scale, 0, diag);

    try eng.linear(sc.attn_out, blk.out_proj, sc.proj_out, nq, false, diag);
    if (out.ptr != q_in.ptr) {
        try eng.copyF32(q_in, out, nq * E, diag);
    }
    try eng.addRmsNormAct(out, sc.proj_out, blk.ln2, sc.ff_norm, nq, E, RMS_EPS, diag);
    try eng.linearActInOutGelu(sc.ff_norm, blk.mlp0, sc.ff_hid, nq, diag);
    try eng.linearActIn(sc.ff_hid, blk.mlp2, out, nq, true, diag);
}

fn runAggBlock(
    eng: *compute.Engine,
    blk: AggBlock,
    q_in: metal.Buffer,
    kv_in_opt: ?metal.Buffer,
    out: metal.Buffer,
    B: usize,
    Lq: usize,
    Lk: usize,
    E: usize,
    nhead: usize,
    rope_base: f32,
    sc: *const BlockScratch,
    diag: *metal.Diag,
) !void {
    const D = E / nhead;
    const nq = B * Lq;
    const nkv = B * Lk;

    try eng.rmsNormAct(q_in, blk.ln, sc.q_norm, nq, E, RMS_EPS, diag);

    if (kv_in_opt) |kv_in| {
        try eng.linearActIn(sc.q_norm, blk.q_proj.?, sc.q, nq, false, diag);
        try eng.rmsNormAct(kv_in, blk.ln, sc.kv_norm, nkv, E, RMS_EPS, diag);
        try eng.linearActIn(sc.kv_norm, blk.kv_proj.?, sc.qkv_tmp, nkv, false, diag);
        try eng.splitKv(sc.qkv_tmp, sc.k, sc.v, nkv, E, diag);
    } else {
        try eng.linearActIn(sc.q_norm, blk.qkv_proj.?, sc.qkv_tmp, nq, false, diag);
        try eng.splitQkv(sc.qkv_tmp, sc.q, sc.k, sc.v, nq, E, diag);
    }

    // RoPE BEFORE QK-Norm (exact TabPFN v3.5 order)
    try eng.rope1d(sc.q, B, Lq, nhead, D, rope_base, false, diag);
    try eng.rope1d(sc.k, B, Lk, nhead, D, rope_base, false, diag);
    try eng.rmsNorm(sc.q, blk.q_norm, sc.q, nq * nhead, D, RMS_EPS, diag);
    try eng.rmsNorm(sc.k, blk.k_norm, sc.k, nkv * nhead, D, RMS_EPS, diag);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    try eng.sdpaBatched(sc.q, sc.k, sc.v, sc.attn_out, B, Lq, Lk, nhead, nhead, D, scale, 0, diag);

    try eng.linear(sc.attn_out, blk.out_proj, sc.proj_out, nq, false, diag);
    if (out.ptr != q_in.ptr) {
        try eng.copyF32(q_in, out, nq * E, diag);
    }
    try eng.addRmsNormAct(out, sc.proj_out, blk.ln_mlp, sc.ff_norm, nq, E, RMS_EPS, diag);
    try eng.linearActInOutGelu(sc.ff_norm, blk.mlp0, sc.ff_hid, nq, diag);
    try eng.linearActIn(sc.ff_hid, blk.mlp2, out, nq, true, diag);
}

fn runIclBlock(
    eng: *compute.Engine,
    blk: IclBlock,
    x: metal.Buffer,
    T: usize,
    n_train: usize,
    E: usize,
    nhead: usize,
    n_kv_test: usize,
    k_test_kv: metal.Buffer,
    v_test_kv: metal.Buffer,
    sc: *const BlockScratch,
    diag: *metal.Diag,
) !void {
    const D = E / nhead;
    const n_test = T - n_train;

    try eng.rmsNormAct(x, blk.ln, sc.q_norm, T, E, RMS_EPS, diag);
    try eng.linearActIn(sc.q_norm, blk.q_proj, sc.q, T, false, diag);
    try eng.linearActIn(sc.q_norm, blk.kv_proj, sc.qkv_tmp, n_train, false, diag);
    try eng.splitKv(sc.qkv_tmp, sc.k, sc.v, n_train, E, diag);

    try eng.rmsNorm(sc.q, blk.q_norm, sc.q, T * nhead, D, RMS_EPS, diag);
    try eng.rmsNorm(sc.k, blk.k_norm, sc.k, n_train * nhead, D, RMS_EPS, diag);

    // Apply QASSMax to all Q rows (zero sync: ss_in already holds log(n_train)!)
    try applyQassmax(eng, sc.q, blk.ssmax, T, nhead, D, sc, diag);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    if (n_kv_test < nhead and n_test > 0) {
        // Train rows: full MHA (Hq = Hkv = nhead)
        const q_tr = sc.q.sub(0, n_train * E * @sizeOf(f32));
        const o_tr = sc.attn_out.sub(0, n_train * E * @sizeOf(f32));
        try eng.sdpaBatched(q_tr, sc.k, sc.v, o_tr, 1, n_train, n_train, nhead, nhead, D, scale, 0, diag);

        // Zero-sync GPU slice of first n_kv_test KV heads for test rows (MQA/GQA)
        try eng.sliceKvHeads(sc.k, k_test_kv, n_train, E, n_kv_test * D, diag);
        try eng.sliceKvHeads(sc.v, v_test_kv, n_train, E, n_kv_test * D, diag);

        const q_te = sc.q.sub(n_train * E * @sizeOf(f32), n_test * E * @sizeOf(f32));
        const o_te = sc.attn_out.sub(n_train * E * @sizeOf(f32), n_test * E * @sizeOf(f32));
        try eng.sdpaBatched(q_te, k_test_kv, v_test_kv, o_te, 1, n_test, n_train, nhead, n_kv_test, D, scale, 0, diag);
    } else {
        try eng.sdpaBatched(sc.q, sc.k, sc.v, sc.attn_out, 1, T, n_train, nhead, nhead, D, scale, 0, diag);
    }

    try eng.linear(sc.attn_out, blk.out_proj, sc.proj_out, T, false, diag);
    try eng.addRmsNormAct(x, sc.proj_out, blk.ln_mlp, sc.ff_norm, T, E, RMS_EPS, diag);
    try eng.linearActInOutGelu(sc.ff_norm, blk.mlp0, sc.ff_hid, T, diag);
    try eng.linearActIn(sc.ff_hid, blk.mlp2, x, T, true, diag);
}

fn runPreHeadMlp(eng: *compute.Engine, m: PreHeadMlp, x: metal.Buffer, out: metal.Buffer, rows: usize, E: usize, d_ff: usize, diag: *metal.Diag) !void {
    const norm_buf = try eng.allocActUninit(rows * E, diag);
    defer norm_buf.deinit();
    const hid_buf = try eng.allocActUninit(rows * d_ff, diag);
    defer hid_buf.deinit();

    try eng.copyF32(x, out, rows * E, diag);
    try eng.rmsNormAct(x, m.norm, norm_buf, rows, E, RMS_EPS, diag);
    try eng.linearActInOutGelu(norm_buf, m.mlp0, hid_buf, rows, diag);
    try eng.linearActIn(hid_buf, m.mlp2, out, rows, true, diag);
    try eng.sync(diag);
}

fn loadConcatLinear(eng: *compute.Engine, store: *const st.Store, k1: []const u8, k2: []const u8, k3_opt: ?[]const u8, diag: *metal.Diag) !compute.Linear {
    const info1 = store.get(k1) orelse return error.TensorNotFound;
    const rows = info1.shape[0];
    const cols = info1.shape[1];
    const n_parts: usize = if (k3_opt != null) 3 else 2;
    const buf = try std.heap.smp_allocator.alloc(f32, n_parts * rows * cols);
    defer std.heap.smp_allocator.free(buf);
    _ = try store.readF32Into(k1, buf[0 .. rows * cols]);
    _ = try store.readF32Into(k2, buf[rows * cols .. 2 * rows * cols]);
    if (k3_opt) |k3| _ = try store.readF32Into(k3, buf[2 * rows * cols .. 3 * rows * cols]);
    const w = try eng.makeWeightFromF32(buf, n_parts * rows, cols, diag);
    return .{ .w = w, .b = null };
}

fn loadLn(eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !LnWeights {
    var k1: [160]u8 = undefined;
    var k2: [160]u8 = undefined;
    const w = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.weight", .{prefix}) catch unreachable, diag);
    errdefer w.deinit();
    const b = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k2, "{s}.bias", .{prefix}) catch unreachable, diag);
    return .{ .w = w, .b = b };
}

fn loadQassmax(eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !QassmaxWeights {
    var k1: [192]u8 = undefined;
    var k2: [192]u8 = undefined;
    const b1 = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.base_mlp.0.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.base_mlp.0.bias", .{prefix}) catch unreachable,
        diag,
    );
    errdefer b1.deinit();
    const b2 = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.base_mlp.2.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.base_mlp.2.bias", .{prefix}) catch unreachable,
        diag,
    );
    errdefer b2.deinit();
    const q1 = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.query_mlp.0.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.query_mlp.0.bias", .{prefix}) catch unreachable,
        diag,
    );
    errdefer q1.deinit();
    const q2 = try eng.loadLinear(
        store,
        std.fmt.bufPrint(&k1, "{s}.query_mlp.2.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.query_mlp.2.bias", .{prefix}) catch unreachable,
        diag,
    );
    return .{ .base_fc1 = b1, .base_fc2 = b2, .query_fc1 = q1, .query_fc2 = q2 };
}

fn loadCrossAttnBlock(eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !CrossAttnBlock {
    var k1: [192]u8 = undefined;
    var k2: [192]u8 = undefined;
    const ln_q = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.layernorm_q.weight", .{prefix}) catch unreachable, diag);
    errdefer ln_q.deinit();
    const ln_kv = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.layernorm_kv.weight", .{prefix}) catch unreachable, diag);
    errdefer ln_kv.deinit();
    const ln2 = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.layernorm2.weight", .{prefix}) catch unreachable, diag);
    errdefer ln2.deinit();
    const qp = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.attn.q_projection.weight", .{prefix}) catch unreachable, null, diag);
    errdefer qp.deinit();
    const kvp = try loadConcatLinear(
        eng,
        store,
        std.fmt.bufPrint(&k1, "{s}.attn.k_projection.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.attn.v_projection.weight", .{prefix}) catch unreachable,
        null,
        diag,
    );
    errdefer kvp.deinit();
    const op = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.attn.out_projection.weight", .{prefix}) catch unreachable, null, diag);
    errdefer op.deinit();
    const qn = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.attn.q_norm.weight", .{prefix}) catch unreachable, diag);
    errdefer qn.deinit();
    const kn = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.attn.k_norm.weight", .{prefix}) catch unreachable, diag);
    errdefer kn.deinit();
    const m0 = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.mlp.0.weight", .{prefix}) catch unreachable, null, diag);
    errdefer m0.deinit();
    const m2 = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.mlp.2.weight", .{prefix}) catch unreachable, null, diag);
    errdefer m2.deinit();

    var ss: ?QassmaxWeights = null;
    const probe = std.fmt.bufPrint(&k1, "{s}.attn.softmax_scaling_layer.base_mlp.0.weight", .{prefix}) catch unreachable;
    if (store.has(probe)) {
        var sp: [192]u8 = undefined;
        ss = try loadQassmax(eng, store, std.fmt.bufPrint(&sp, "{s}.attn.softmax_scaling_layer", .{prefix}) catch unreachable, diag);
    }

    return .{
        .ln_q = ln_q,
        .ln_kv = ln_kv,
        .ln2 = ln2,
        .q_proj = qp,
        .kv_proj = kvp,
        .out_proj = op,
        .q_norm = qn,
        .k_norm = kn,
        .mlp0 = m0,
        .mlp2 = m2,
        .ssmax = ss,
    };
}

fn loadAggBlock(eng: *compute.Engine, store: *const st.Store, prefix: []const u8, is_self_attn: bool, diag: *metal.Diag) !AggBlock {
    var k1: [192]u8 = undefined;
    var k2: [192]u8 = undefined;
    var k3: [192]u8 = undefined;
    const ln = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.layernorm.weight", .{prefix}) catch unreachable, diag);
    errdefer ln.deinit();
    const ln_mlp = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.layernorm_mlp.weight", .{prefix}) catch unreachable, diag);
    errdefer ln_mlp.deinit();
    var qkvp: ?compute.Linear = null;
    errdefer if (qkvp) |l| l.deinit();
    var qp: ?compute.Linear = null;
    errdefer if (qp) |l| l.deinit();
    var kvp: ?compute.Linear = null;
    errdefer if (kvp) |l| l.deinit();
    if (is_self_attn) {
        qkvp = try loadConcatLinear(
            eng,
            store,
            std.fmt.bufPrint(&k1, "{s}.attention.q_projection.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k2, "{s}.attention.k_projection.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k3, "{s}.attention.v_projection.weight", .{prefix}) catch unreachable,
            diag,
        );
    } else {
        qp = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.attention.q_projection.weight", .{prefix}) catch unreachable, null, diag);
        kvp = try loadConcatLinear(
            eng,
            store,
            std.fmt.bufPrint(&k1, "{s}.attention.k_projection.weight", .{prefix}) catch unreachable,
            std.fmt.bufPrint(&k2, "{s}.attention.v_projection.weight", .{prefix}) catch unreachable,
            null,
            diag,
        );
    }
    const op = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.attention.out_projection.weight", .{prefix}) catch unreachable, null, diag);
    errdefer op.deinit();
    const qn = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.attention.q_norm.weight", .{prefix}) catch unreachable, diag);
    errdefer qn.deinit();
    const kn = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.attention.k_norm.weight", .{prefix}) catch unreachable, diag);
    errdefer kn.deinit();
    const m0 = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.mlp.0.weight", .{prefix}) catch unreachable, null, diag);
    errdefer m0.deinit();
    const m2 = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.mlp.2.weight", .{prefix}) catch unreachable, null, diag);
    return .{
        .ln = ln,
        .ln_mlp = ln_mlp,
        .qkv_proj = qkvp,
        .q_proj = qp,
        .kv_proj = kvp,
        .out_proj = op,
        .q_norm = qn,
        .k_norm = kn,
        .mlp0 = m0,
        .mlp2 = m2,
    };
}

fn loadIclBlock(eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !IclBlock {
    var k1: [192]u8 = undefined;
    var k2: [192]u8 = undefined;
    const ln = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.layernorm.weight", .{prefix}) catch unreachable, diag);
    errdefer ln.deinit();
    const ln_mlp = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.layernorm_mlp.weight", .{prefix}) catch unreachable, diag);
    errdefer ln_mlp.deinit();
    const qp = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.icl_attention.q_projection.weight", .{prefix}) catch unreachable, null, diag);
    errdefer qp.deinit();
    const kvp = try loadConcatLinear(
        eng,
        store,
        std.fmt.bufPrint(&k1, "{s}.icl_attention.k_projection.weight", .{prefix}) catch unreachable,
        std.fmt.bufPrint(&k2, "{s}.icl_attention.v_projection.weight", .{prefix}) catch unreachable,
        null,
        diag,
    );
    errdefer kvp.deinit();
    const op = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.icl_attention.out_projection.weight", .{prefix}) catch unreachable, null, diag);
    errdefer op.deinit();
    const qn = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.icl_attention.q_norm.weight", .{prefix}) catch unreachable, diag);
    errdefer qn.deinit();
    const kn = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.icl_attention.k_norm.weight", .{prefix}) catch unreachable, diag);
    errdefer kn.deinit();
    var sp: [192]u8 = undefined;
    const ss = try loadQassmax(eng, store, std.fmt.bufPrint(&sp, "{s}.icl_attention.softmax_scaling_layer", .{prefix}) catch unreachable, diag);
    errdefer ss.deinit();
    const m0 = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.mlp.0.weight", .{prefix}) catch unreachable, null, diag);
    errdefer m0.deinit();
    const m2 = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.mlp.2.weight", .{prefix}) catch unreachable, null, diag);
    return .{
        .ln = ln,
        .ln_mlp = ln_mlp,
        .q_proj = qp,
        .kv_proj = kvp,
        .out_proj = op,
        .q_norm = qn,
        .k_norm = kn,
        .ssmax = ss,
        .mlp0 = m0,
        .mlp2 = m2,
    };
}

fn loadPreHeadMlp(eng: *compute.Engine, store: *const st.Store, prefix: []const u8, diag: *metal.Diag) !PreHeadMlp {
    var k1: [192]u8 = undefined;
    const norm = try eng.loadF32Tensor(store, std.fmt.bufPrint(&k1, "{s}.norm.weight", .{prefix}) catch unreachable, diag);
    errdefer norm.deinit();
    const m0 = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.mlp.0.weight", .{prefix}) catch unreachable, null, diag);
    errdefer m0.deinit();
    const m2 = try eng.loadLinear(store, std.fmt.bufPrint(&k1, "{s}.mlp.2.weight", .{prefix}) catch unreachable, null, diag);
    return .{ .norm = norm, .mlp0 = m0, .mlp2 = m2 };
}
