//! Unified Metal GPU + multi-threaded SIMD/AMX CPU compute engine for ztab.
//!
//! Provides exact FP32 (and BF16 weight) implementations of every transformer
//! primitive used by TabICL v2 and TabPFN v3.5:
//!   - Linear / GEMM (Apple Metal `simdgroup_8x8` or macOS Accelerate AMX `cblas_sgemm` / SIMD fallback)
//!   - LayerNorm (with optional bias) & RMSNorm
//!   - Exact erf GELU, SiLU, ReLU, Residual Add
//!   - 1D RoPE (split-half & interleaved)
//!   - QASSMax query-aware scalable softmax
//!   - Batched online-softmax SDPA (MHA, GQA, Cross-Attention, train-cut masking)

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
pub const metal = @import("metal.zig");
const st = @import("safetensors.zig");

pub const shader_source: [:0]const u8 = @embedFile("shaders/ops.metal");
pub const mpp_shader_source: [:0]const u8 = @embedFile("shaders/mpp_gemm.metal");
pub const cuda_shader_source: [:0]const u8 = @embedFile("shaders/ops.cu");

pub const DeviceMode = enum {
    auto,
    metal,
    cuda,
    cpu,
};

pub const WeightDType = enum {
    f32,
    f16,
    bf16,
    q8,
};

pub const Weight = struct {
    buf: metal.Buffer,
    scales: ?metal.Buffer = null, // for .q8: [rows, n_groups] f32
    dtype: WeightDType,
    rows: usize,
    cols: usize,
    n_groups: usize = 0,

    pub fn deinit(self: Weight) void {
        self.buf.deinit();
        if (self.scales) |s| s.deinit();
    }
};

pub const Linear = struct {
    w: Weight,
    b: ?metal.Buffer = null,

    pub fn deinit(self: Linear) void {
        self.w.deinit();
        if (self.b) |bias| bias.deinit();
    }
};

pub const GemmParams = extern struct { M: u32, N: u32, K: u32, has_bias: u32 };
pub const GemmQ8Params = extern struct { M: u32, N: u32, K: u32, has_bias: u32, n_groups: u32 };
pub const NormParams = extern struct { rows: u32, dim: u32, eps: f32, flags: u32 };
pub const ElemParams = extern struct { n: u32, alpha: f32 };
pub const RopeParams = extern struct { B: u32, L: u32, H: u32, D: u32, base: f32, interleaved: u32 };
pub const QassmaxParams = extern struct { BL: u32, H: u32, D: u32, has_qmod: u32 };
pub const SdpaParams = extern struct { B: u32, Lq: u32, Lk: u32, Hq: u32, Hkv: u32, D: u32, scale: f32, k_limit: u32 };
pub const TransposeParams = extern struct { R: u32, C: u32, E: u32 };
pub const SliceHeadsParams = extern struct { rows: u32, in_stride: u32, out_width: u32 };
pub const BroadcastParams = extern struct { B: u32, M: u32, D: u32 };
pub const Slice3dParams = extern struct { B: u32, L_src: u32, L_dst: u32, D: u32 };
pub const Concat3dParams = extern struct { B: u32, La: u32, Lb: u32, D: u32 };
pub const KumoColParams = extern struct { R: u32, C: u32, K: u32, n_train: u32, D: u32 };
pub const LogScaleParams = extern struct { BL: u32, H: u32, D: u32, log_k: f32, has_gate: u32 };
pub const CausiloEmbPostParams = extern struct { R: u32, C: u32, W: u32, n_train: u32 };
pub const SplitQkvParams = extern struct { M: u32, D: u32 };
pub const SwigluSplitParams = extern struct { rows: u32, d_ff: u32 };
pub const AddColYParams = extern struct { G: u32, T: u32, n_train: u32, E: u32 };
pub const ColToRowParams = extern struct { G: u32, T: u32, n_cls: u32, E: u32 };
pub const TabPfnV26AssembleParams = extern struct { T_think: u32, Ri: u32, G: u32, E: u32 };
pub const ExtractColParams = extern struct { r_off: u32, n_rows: u32, C_tot: u32, col_idx: u32, E: u32 };

// ============================================================================
// Optional macOS Accelerate AMX (`cblas_sgemm`) dynamic loader
// ============================================================================

const CblasSgemmFn = *const fn (
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) callconv(.c) void;

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;

var accel_sgemm: ?CblasSgemmFn = null;
var accel_once: std.atomic.Value(u8) = .init(0);

fn getAccelerateSgemm() ?CblasSgemmFn {
    if (comptime builtin.os.tag != .macos) return null;
    switch (accel_once.load(.acquire)) {
        1 => return null,
        2 => return accel_sgemm,
        else => {},
    }
    const handle = std.c.dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", .{ .LAZY = true });
    const sym = if (handle) |h| std.c.dlsym(h, "cblas_sgemm") else null;
    if (sym) |s| {
        accel_sgemm = @ptrCast(@alignCast(s));
        accel_once.store(2, .release);
        return accel_sgemm;
    }
    accel_once.store(1, .release);
    return null;
}

// ============================================================================
// Persistent Spin-Then-Futex Thread Pool
// ============================================================================

pub const Pool = struct {
    const max_workers = 63;

    n_threads: usize,
    n_workers: usize,
    workers: [max_workers]std.Thread = undefined,

    job_fn: ?*const fn (ctx: *const anyopaque, start: usize, end: usize) void = null,
    job_ctx: *const anyopaque = undefined,
    job_total: usize = 0,
    job_chunk: usize = 1,
    next_item: std.atomic.Value(usize) = .init(0),

    epoch: std.atomic.Value(u32) = .init(0),
    done_count: std.atomic.Value(u32) = .init(0),
    shutdown: std.atomic.Value(u32) = .init(0),

    dequant_buf: []f32 = &.{},

    pub fn create(n_threads_req: usize) !*Pool {
        const n_threads: usize = @max(@as(usize, 1), @min(n_threads_req, @as(usize, max_workers + 1)));
        const self = try std.heap.smp_allocator.create(Pool);
        errdefer std.heap.smp_allocator.destroy(self);
        self.* = .{ .n_threads = n_threads, .n_workers = 0 };

        var spawned: usize = 0;
        errdefer {
            self.n_workers = spawned;
            self.stopWorkers();
        }
        while (spawned < n_threads - 1) : (spawned += 1) {
            self.workers[spawned] = std.Thread.spawn(.{}, workerMain, .{self}) catch break;
        }
        self.n_workers = spawned;
        self.n_threads = spawned + 1;
        return self;
    }

    fn stopWorkers(self: *Pool) void {
        if (self.n_workers == 0) return;
        self.shutdown.store(1, .release);
        _ = self.epoch.fetchAdd(1, .acq_rel);
        for (self.workers[0..self.n_workers]) |w| w.join();
    }

    pub fn destroy(self: *Pool) void {
        self.stopWorkers();
        if (self.dequant_buf.len > 0) std.heap.smp_allocator.free(self.dequant_buf);
        std.heap.smp_allocator.destroy(self);
    }

    fn workerMain(self: *Pool) void {
        var my_epoch: u32 = 0;
        while (true) {
            var spins: usize = 0;
            while (self.epoch.load(.acquire) == my_epoch) {
                if (spins < 1000) {
                    std.atomic.spinLoopHint();
                    spins += 1;
                } else {
                    std.Thread.yield() catch {};
                }
            }
            if (self.shutdown.load(.acquire) != 0) return;
            my_epoch = self.epoch.load(.acquire);
            self.runChunks();
            _ = self.done_count.fetchAdd(1, .acq_rel);
        }
    }

    fn runChunks(self: *Pool) void {
        const f = self.job_fn orelse return;
        const ctx = self.job_ctx;
        const total = self.job_total;
        const chunk = self.job_chunk;
        while (true) {
            const start = self.next_item.fetchAdd(chunk, .monotonic);
            if (start >= total) break;
            const end = @min(start + chunk, total);
            f(ctx, start, end);
        }
    }

    pub fn parallelFor(self: *Pool, total: usize, min_chunk: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize, usize) void) void {
        if (total == 0) return;
        if (self.n_workers == 0 or total <= min_chunk) {
            body(ctx, 0, total);
            return;
        }
        const Ctx = @TypeOf(ctx);
        const Wrapper = struct {
            fn call(raw: *const anyopaque, s: usize, e: usize) void {
                const ptr: *const Ctx = @ptrCast(@alignCast(raw));
                body(ptr.*, s, e);
            }
        };
        const target_chunks = self.n_threads * 4;
        const chunk = @max(min_chunk, (total + target_chunks - 1) / target_chunks);
        self.job_fn = Wrapper.call;
        self.job_ctx = @ptrCast(&ctx);
        self.job_total = total;
        self.job_chunk = chunk;
        self.next_item.store(0, .release);
        self.done_count.store(0, .release);
        _ = self.epoch.fetchAdd(1, .acq_rel);

        self.runChunks();
        while (self.done_count.load(.acquire) < self.n_workers) {
            std.atomic.spinLoopHint();
        }
    }
};

// ============================================================================
// High-Level Compute Engine (Metal + CPU)
// ============================================================================

pub const ProfCat = enum {
    gemm_f32,
    gemm_f16,
    gemm_bf16,
    gemm_q8,
    sdpa_flash_f32,
    sdpa_flash_f16,
    sdpa_batched,
    norm,
    add_norm,
    rope,
    qassmax,
    log_scale,
    split_qkv,
    split_kv,
    swiglu_split,
    layout,
    elem,
    other,
};

pub const ShapeStat = struct {
    cat: ProfCat = .other,
    a: u32 = 0,
    b: u32 = 0,
    c: u32 = 0,
    d: u32 = 0,
    count: usize = 0,
    gpu_us: f64 = 0.0,
};

pub const Profiler = struct {
    const N_CATS = 18;
    const MAX_SHAPES = 96;

    counts: [N_CATS]usize = @splat(0),
    gpu_us: [N_CATS]f64 = @splat(0.0),
    wall_us: [N_CATS]f64 = @splat(0.0),
    alloc_count: usize = 0,
    alloc_bytes: usize = 0,
    alloc_wall_us: f64 = 0.0,
    shapes: [MAX_SHAPES]ShapeStat = @splat(.{}),
    n_shapes: usize = 0,

    pub fn reset(self: *Profiler) void {
        self.* = .{};
    }

    pub fn record(self: *Profiler, cat: ProfCat, gpu_us: f64, wall_us: f64, a: usize, b: usize, c: usize, d: usize) void {
        const ci = @backingInt(cat);
        self.counts[ci] += 1;
        self.gpu_us[ci] += gpu_us;
        self.wall_us[ci] += wall_us;
        if (a == 0 and b == 0 and c == 0 and d == 0) return;
        const au: u32 = @intCast(@min(a, std.math.maxInt(u32)));
        const bu: u32 = @intCast(@min(b, std.math.maxInt(u32)));
        const cu: u32 = @intCast(@min(c, std.math.maxInt(u32)));
        const du: u32 = @intCast(@min(d, std.math.maxInt(u32)));
        for (self.shapes[0..self.n_shapes]) |*s| {
            if (s.cat == cat and s.a == au and s.b == bu and s.c == cu and s.d == du) {
                s.count += 1;
                s.gpu_us += gpu_us;
                return;
            }
        }
        if (self.n_shapes < MAX_SHAPES) {
            self.shapes[self.n_shapes] = .{ .cat = cat, .a = au, .b = bu, .c = cu, .d = du, .count = 1, .gpu_us = gpu_us };
            self.n_shapes += 1;
        }
    }
};

fn nowUs() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e6 + @as(f64, @floatFromInt(ts.nsec)) * 1e-3;
}

pub const Engine = struct {
    dev: metal.Device,
    pool: *Pool,
    precision: WeightDType = .f32,
    dummy_buf: metal.Buffer,
    profile_enabled: bool = false,
    prof: Profiler = .{},
    last_gpu_us: f64 = 0.0,
    batched_gpu_us: f64 = 0.0,
    has_mpp: bool = false,
    has_mpp_sdpa: bool = false,
    mpp_lib: ?metal.Id = null,
    p_mpp_gemm_f32: metal.Pipeline = .{},
    p_mpp_gemm_f16: metal.Pipeline = .{},
    p_mpp_gemm_f16_x16_y32: metal.Pipeline = .{},
    p_mpp_gemm_f16_x16_y16: metal.Pipeline = .{},
    p_mpp_gemm_f16_x32_y16: metal.Pipeline = .{},
    p_mpp_gemm_bf16: metal.Pipeline = .{},
    p_mpp_gemm_f16_x16_y16_64x64: metal.Pipeline = .{},
    p_mpp_gemm_f16_x16_y32_64x64: metal.Pipeline = .{},
    p_mpp_sdpa_flash_f16_d16: metal.Pipeline = .{},
    p_mpp_sdpa_flash_f16_d32: metal.Pipeline = .{},
    p_mpp_sdpa_flash_f16_d64: metal.Pipeline = .{},
    p_mpp_sdpa_flash_f16_d128: metal.Pipeline = .{},
    p_mpp_sdpa_flash_f16_out16_d16: metal.Pipeline = .{},
    p_mpp_sdpa_flash_f16_out16_d32: metal.Pipeline = .{},
    p_mpp_sdpa_flash_f16_out16_d64: metal.Pipeline = .{},
    p_mpp_sdpa_flash_f16_out16_d128: metal.Pipeline = .{},

    // Cached Metal pipelines
    p_gemm_f32: metal.Pipeline = .{},
    p_gemm_f16: metal.Pipeline = .{},
    p_gemm_f16_x16_y32: metal.Pipeline = .{},
    p_gemm_f16_x16_y16: metal.Pipeline = .{},
    p_gemm_f16_x32_y16: metal.Pipeline = .{},
    p_gemm_bf16: metal.Pipeline = .{},
    p_gemm_q8: metal.Pipeline = .{},
    p_layer_norm: metal.Pipeline = .{},
    p_layer_norm_warp: metal.Pipeline = .{},
    p_layer_norm_f16: metal.Pipeline = .{},
    p_layer_norm_warp_f16: metal.Pipeline = .{},
    p_add_layer_norm: metal.Pipeline = .{},
    p_add_layer_norm_warp: metal.Pipeline = .{},
    p_add_layer_norm_f16: metal.Pipeline = .{},
    p_add_layer_norm_warp_f16: metal.Pipeline = .{},
    p_rms_norm: metal.Pipeline = .{},
    p_rms_norm_warp: metal.Pipeline = .{},
    p_rms_norm_f16: metal.Pipeline = .{},
    p_rms_norm_warp_f16: metal.Pipeline = .{},
    p_add_rms_norm: metal.Pipeline = .{},
    p_add_rms_norm_warp: metal.Pipeline = .{},
    p_add_rms_norm_f16: metal.Pipeline = .{},
    p_add_rms_norm_warp_f16: metal.Pipeline = .{},
    p_gelu: metal.Pipeline = .{},
    p_silu: metal.Pipeline = .{},
    p_relu: metal.Pipeline = .{},
    p_add_scaled: metal.Pipeline = .{},
    p_swiglu_mul: metal.Pipeline = .{},
    p_rope: metal.Pipeline = .{},
    p_qassmax: metal.Pipeline = .{},
    p_sdpa: metal.Pipeline = .{},
    p_sdpa_f16out: metal.Pipeline = .{},
    p_sdpa_flash_f32_d16: metal.Pipeline = .{},
    p_sdpa_flash_f32_d32: metal.Pipeline = .{},
    p_sdpa_flash_f32_d64: metal.Pipeline = .{},
    p_sdpa_flash_f32_d128: metal.Pipeline = .{},
    p_sdpa_flash_f16_d16: metal.Pipeline = .{},
    p_sdpa_flash_f16_d32: metal.Pipeline = .{},
    p_sdpa_flash_f16_d64: metal.Pipeline = .{},
    p_sdpa_flash_f16_d128: metal.Pipeline = .{},
    p_sdpa_flash_f16_out16_d16: metal.Pipeline = .{},
    p_sdpa_flash_f16_out16_d32: metal.Pipeline = .{},
    p_sdpa_flash_f16_out16_d64: metal.Pipeline = .{},
    p_sdpa_flash_f16_out16_d128: metal.Pipeline = .{},
    p_split_kv_rope_rmsnorm: metal.Pipeline = .{},
    p_q_rope_rmsnorm_scale: metal.Pipeline = .{},
    p_transpose_rce: metal.Pipeline = .{},
    p_slice_kv_heads: metal.Pipeline = .{},
    p_copy_f32: metal.Pipeline = .{},
    p_broadcast_rows: metal.Pipeline = .{},
    p_slice_3d_prefix: metal.Pipeline = .{},
    p_slice_3d_prefix_f16: metal.Pipeline = .{},
    p_concat_3d_tokens: metal.Pipeline = .{},
    p_concat_3d_tokens_f16: metal.Pipeline = .{},
    p_split_3d_tokens: metal.Pipeline = .{},
    p_extract_kumo_col: metal.Pipeline = .{},
    p_scatter_kumo_col: metal.Pipeline = .{},
    p_log_scale_apply: metal.Pipeline = .{},
    p_causilo_emb_post: metal.Pipeline = .{},
    p_split_qkv: metal.Pipeline = .{},
    p_split_kv: metal.Pipeline = .{},
    p_swiglu_split_mul_f32: metal.Pipeline = .{},
    p_swiglu_split_mul_f16: metal.Pipeline = .{},
    p_add_col_y_emb: metal.Pipeline = .{},
    p_col_to_row_cls: metal.Pipeline = .{},
    p_assemble_tabpfn_v26: metal.Pipeline = .{},
    p_extract_col_slice: metal.Pipeline = .{},
    // CUDA-only cuBLAS helper pipelines
    p_f32_to_f16: metal.Pipeline = .{},
    p_f32_to_bf16: metal.Pipeline = .{},
    p_gemm_epilogue_f32: metal.Pipeline = .{},
    p_gemm_epilogue_f16: metal.Pipeline = .{},

    // Active batched Metal command buffer (null when idle or on CPU)
    active_cb: ?metal.CommandBuffer = null,
    active_enc: ?metal.Encoder = null,
    active_pool: metal.AutoreleasePool = .{ .token = null },

    pub fn init(mode: DeviceMode, cpu_threads: usize, precision: WeightDType, diag: *metal.Diag) !Engine {
        var dev: metal.Device = undefined;
        switch (mode) {
            .cpu => dev = metal.Device.openCpu(cpu_threads),
            .metal => dev = try metal.Device.open(shader_source, diag),
            .cuda => dev = try metal.Device.openCuda(cuda_shader_source, diag),
            .auto => {
                if (comptime metal.enabled) {
                    dev = metal.Device.open(shader_source, diag) catch metal.Device.openCpu(cpu_threads);
                } else if (comptime metal.cuda.enabled) {
                    dev = metal.Device.openCuda(cuda_shader_source, diag) catch metal.Device.openCpu(cpu_threads);
                } else {
                    dev = metal.Device.openCpu(cpu_threads);
                }
            },
        }
        errdefer dev.deinit();

        const threads = if (dev.is_cpu) dev.cpu_threads else if (cpu_threads > 0) cpu_threads else @min(std.Thread.getCpuCount() catch 4, @as(usize, 16));
        const pool = try Pool.create(threads);
        errdefer pool.destroy();

        const dummy = try dev.buffer(64, diag);
        errdefer dummy.deinit();

        var eng: Engine = .{
            .dev = dev,
            .pool = pool,
            .precision = precision,
            .dummy_buf = dummy,
        };

        if (!dev.is_cpu) {
            eng.p_gemm_f32 = try eng.dev.pipeline("gemm_f32_nt", diag);
            eng.p_gemm_f16 = try eng.dev.pipeline("gemm_f16_nt", diag);
            eng.p_gemm_f16_x16_y32 = try eng.dev.pipeline("gemm_f16_x16_y32_nt", diag);
            eng.p_gemm_f16_x16_y16 = try eng.dev.pipeline("gemm_f16_x16_y16_nt", diag);
            eng.p_gemm_f16_x32_y16 = try eng.dev.pipeline("gemm_f16_x32_y16_nt", diag);
            eng.p_gemm_bf16 = try eng.dev.pipeline("gemm_bf16_nt", diag);
            eng.p_gemm_q8 = try eng.dev.pipeline("gemm_q8_nt", diag);
            eng.p_layer_norm = try eng.dev.pipeline("layer_norm", diag);
            eng.p_layer_norm_warp = try eng.dev.pipeline("layer_norm_warp", diag);
            eng.p_layer_norm_f16 = try eng.dev.pipeline("layer_norm_f16", diag);
            eng.p_layer_norm_warp_f16 = try eng.dev.pipeline("layer_norm_warp_f16", diag);
            eng.p_add_layer_norm = try eng.dev.pipeline("add_layer_norm", diag);
            eng.p_add_layer_norm_warp = try eng.dev.pipeline("add_layer_norm_warp", diag);
            eng.p_add_layer_norm_f16 = try eng.dev.pipeline("add_layer_norm_f16", diag);
            eng.p_add_layer_norm_warp_f16 = try eng.dev.pipeline("add_layer_norm_warp_f16", diag);
            eng.p_rms_norm = try eng.dev.pipeline("rms_norm", diag);
            eng.p_rms_norm_warp = try eng.dev.pipeline("rms_norm_warp", diag);
            eng.p_rms_norm_f16 = try eng.dev.pipeline("rms_norm_f16", diag);
            eng.p_rms_norm_warp_f16 = try eng.dev.pipeline("rms_norm_warp_f16", diag);
            eng.p_add_rms_norm = try eng.dev.pipeline("add_rms_norm", diag);
            eng.p_add_rms_norm_warp = try eng.dev.pipeline("add_rms_norm_warp", diag);
            eng.p_add_rms_norm_f16 = try eng.dev.pipeline("add_rms_norm_f16", diag);
            eng.p_add_rms_norm_warp_f16 = try eng.dev.pipeline("add_rms_norm_warp_f16", diag);
            eng.p_gelu = try eng.dev.pipeline("gelu_inplace", diag);
            eng.p_silu = try eng.dev.pipeline("silu_inplace", diag);
            eng.p_relu = try eng.dev.pipeline("relu_inplace", diag);
            eng.p_add_scaled = try eng.dev.pipeline("add_scaled", diag);
            eng.p_swiglu_mul = try eng.dev.pipeline("swiglu_mul", diag);
            eng.p_rope = try eng.dev.pipeline("rope_1d", diag);
            eng.p_qassmax = try eng.dev.pipeline("qassmax_apply", diag);
            eng.p_sdpa = try eng.dev.pipeline("sdpa_batched", diag);
            eng.p_sdpa_f16out = try eng.dev.pipeline("sdpa_batched_f16out", diag);
            eng.p_sdpa_flash_f32_d16 = try eng.dev.pipeline("sdpa_flash_f32_d16", diag);
            eng.p_sdpa_flash_f32_d32 = try eng.dev.pipeline("sdpa_flash_f32_d32", diag);
            eng.p_sdpa_flash_f32_d64 = try eng.dev.pipeline("sdpa_flash_f32_d64", diag);
            eng.p_sdpa_flash_f32_d128 = try eng.dev.pipeline("sdpa_flash_f32_d128", diag);
            eng.p_sdpa_flash_f16_d16 = try eng.dev.pipeline("sdpa_flash_f16_d16", diag);
            eng.p_sdpa_flash_f16_d32 = try eng.dev.pipeline("sdpa_flash_f16_d32", diag);
            eng.p_sdpa_flash_f16_d64 = try eng.dev.pipeline("sdpa_flash_f16_d64", diag);
            eng.p_sdpa_flash_f16_d128 = try eng.dev.pipeline("sdpa_flash_f16_d128", diag);
            eng.p_sdpa_flash_f16_out16_d16 = try eng.dev.pipeline("sdpa_flash_f16_out16_d16", diag);
            eng.p_sdpa_flash_f16_out16_d32 = try eng.dev.pipeline("sdpa_flash_f16_out16_d32", diag);
            eng.p_sdpa_flash_f16_out16_d64 = try eng.dev.pipeline("sdpa_flash_f16_out16_d64", diag);
            eng.p_sdpa_flash_f16_out16_d128 = try eng.dev.pipeline("sdpa_flash_f16_out16_d128", diag);
            eng.p_split_kv_rope_rmsnorm = try eng.dev.pipeline("split_kv_rope_rmsnorm", diag);
            eng.p_q_rope_rmsnorm_scale = try eng.dev.pipeline("q_rope_rmsnorm_scale", diag);
            eng.p_transpose_rce = try eng.dev.pipeline("transpose_rce", diag);
            eng.p_slice_kv_heads = try eng.dev.pipeline("slice_kv_heads", diag);
            eng.p_copy_f32 = try eng.dev.pipeline("copy_f32", diag);
            eng.p_broadcast_rows = try eng.dev.pipeline("broadcast_rows", diag);
            eng.p_slice_3d_prefix = try eng.dev.pipeline("slice_3d_prefix", diag);
            eng.p_slice_3d_prefix_f16 = try eng.dev.pipeline("slice_3d_prefix_f16", diag);
            eng.p_concat_3d_tokens = try eng.dev.pipeline("concat_3d_tokens", diag);
            eng.p_concat_3d_tokens_f16 = try eng.dev.pipeline("concat_3d_tokens_f16", diag);
            eng.p_split_3d_tokens = try eng.dev.pipeline("split_3d_tokens", diag);
            eng.p_extract_kumo_col = try eng.dev.pipeline("extract_kumo_col", diag);
            eng.p_scatter_kumo_col = try eng.dev.pipeline("scatter_kumo_col", diag);
            eng.p_log_scale_apply = try eng.dev.pipeline("log_scale_apply", diag);
            eng.p_causilo_emb_post = try eng.dev.pipeline("causilo_emb_post", diag);
            eng.p_split_qkv = try eng.dev.pipeline("split_qkv", diag);
            eng.p_split_kv = try eng.dev.pipeline("split_kv", diag);
            eng.p_swiglu_split_mul_f32 = try eng.dev.pipeline("swiglu_split_mul_f32", diag);
            eng.p_swiglu_split_mul_f16 = try eng.dev.pipeline("swiglu_split_mul_f16", diag);
            eng.p_add_col_y_emb = try eng.dev.pipeline("add_col_y_emb", diag);
            eng.p_col_to_row_cls = try eng.dev.pipeline("col_to_row_cls", diag);
            eng.p_assemble_tabpfn_v26 = try eng.dev.pipeline("assemble_tabpfn_v26", diag);
            eng.p_extract_col_slice = try eng.dev.pipeline("extract_col_slice", diag);

            if (dev.isCuda()) {
                eng.p_f32_to_f16 = try eng.dev.pipeline("f32_to_f16", diag);
                eng.p_f32_to_bf16 = try eng.dev.pipeline("f32_to_bf16", diag);
                eng.p_gemm_epilogue_f32 = try eng.dev.pipeline("gemm_epilogue_f32", diag);
                eng.p_gemm_epilogue_f16 = try eng.dev.pipeline("gemm_epilogue_f16", diag);
            } else {
                // Optional Metal 4 MPP TensorOps Neural Accelerator GEMMs & FlashAttention (macOS 26+/M5+)
                var mpp_diag: metal.Diag = .{};
                if (eng.dev.compileLibraryOpt(mpp_shader_source, 0x40000, &mpp_diag)) |mlib| {
                    const mf32 = eng.dev.pipelineFromLib(mlib, "mpp_gemm_f32_nt", &mpp_diag);
                    const mf16 = eng.dev.pipelineFromLib(mlib, "mpp_gemm_f16_nt", &mpp_diag);
                    const m1632 = eng.dev.pipelineFromLib(mlib, "mpp_gemm_f16_x16_y32_nt", &mpp_diag);
                    const m1616 = eng.dev.pipelineFromLib(mlib, "mpp_gemm_f16_x16_y16_nt", &mpp_diag);
                    const m3216 = eng.dev.pipelineFromLib(mlib, "mpp_gemm_f16_x32_y16_nt", &mpp_diag);
                    const mbf16 = eng.dev.pipelineFromLib(mlib, "mpp_gemm_bf16_nt", &mpp_diag);
                    const m1616_64 = eng.dev.pipelineFromLib(mlib, "mpp_gemm_f16_x16_y16_64x64_nt", &mpp_diag);
                    const m1632_64 = eng.dev.pipelineFromLib(mlib, "mpp_gemm_f16_x16_y32_64x64_nt", &mpp_diag);
                    const sd16 = eng.dev.pipelineFromLib(mlib, "mpp_sdpa_flash_f16_d16", &mpp_diag);
                    const sd32 = eng.dev.pipelineFromLib(mlib, "mpp_sdpa_flash_f16_d32", &mpp_diag);
                    const sd64 = eng.dev.pipelineFromLib(mlib, "mpp_sdpa_flash_f16_d64", &mpp_diag);
                    const sd128 = eng.dev.pipelineFromLib(mlib, "mpp_sdpa_flash_f16_d128", &mpp_diag);
                    const so16 = eng.dev.pipelineFromLib(mlib, "mpp_sdpa_flash_f16_out16_d16", &mpp_diag);
                    const so32 = eng.dev.pipelineFromLib(mlib, "mpp_sdpa_flash_f16_out16_d32", &mpp_diag);
                    const so64 = eng.dev.pipelineFromLib(mlib, "mpp_sdpa_flash_f16_out16_d64", &mpp_diag);
                    const so128 = eng.dev.pipelineFromLib(mlib, "mpp_sdpa_flash_f16_out16_d128", &mpp_diag);
                    if (mf32 != null and mf16 != null and m1632 != null and m1616 != null and m3216 != null and mbf16 != null) {
                        eng.mpp_lib = mlib;
                        eng.p_mpp_gemm_f32 = mf32.?;
                        eng.p_mpp_gemm_f16 = mf16.?;
                        eng.p_mpp_gemm_f16_x16_y32 = m1632.?;
                        eng.p_mpp_gemm_f16_x16_y16 = m1616.?;
                        eng.p_mpp_gemm_f16_x32_y16 = m3216.?;
                        eng.p_mpp_gemm_bf16 = mbf16.?;
                        if (m1616_64) |p| eng.p_mpp_gemm_f16_x16_y16_64x64 = p;
                        if (m1632_64) |p| eng.p_mpp_gemm_f16_x16_y32_64x64 = p;
                        eng.has_mpp = true;
                        if (sd16 != null and sd32 != null and sd64 != null and sd128 != null and
                            so16 != null and so32 != null and so64 != null and so128 != null)
                        {
                            eng.p_mpp_sdpa_flash_f16_d16 = sd16.?;
                            eng.p_mpp_sdpa_flash_f16_d32 = sd32.?;
                            eng.p_mpp_sdpa_flash_f16_d64 = sd64.?;
                            eng.p_mpp_sdpa_flash_f16_d128 = sd128.?;
                            eng.p_mpp_sdpa_flash_f16_out16_d16 = so16.?;
                            eng.p_mpp_sdpa_flash_f16_out16_d32 = so32.?;
                            eng.p_mpp_sdpa_flash_f16_out16_d64 = so64.?;
                            eng.p_mpp_sdpa_flash_f16_out16_d128 = so128.?;
                            eng.has_mpp_sdpa = true;
                        } else {
                            if (sd16) |p| p.deinit();
                            if (sd32) |p| p.deinit();
                            if (sd64) |p| p.deinit();
                            if (sd128) |p| p.deinit();
                            if (so16) |p| p.deinit();
                            if (so32) |p| p.deinit();
                            if (so64) |p| p.deinit();
                            if (so128) |p| p.deinit();
                        }
                    } else {
                        if (mf32) |p| p.deinit();
                        if (mf16) |p| p.deinit();
                        if (m1632) |p| p.deinit();
                        if (m1616) |p| p.deinit();
                        if (m3216) |p| p.deinit();
                        if (mbf16) |p| p.deinit();
                        if (m1616_64) |p| p.deinit();
                        if (m1632_64) |p| p.deinit();
                        if (sd16) |p| p.deinit();
                        if (sd32) |p| p.deinit();
                        if (sd64) |p| p.deinit();
                        if (sd128) |p| p.deinit();
                        if (so16) |p| p.deinit();
                        if (so32) |p| p.deinit();
                        if (so64) |p| p.deinit();
                        if (so128) |p| p.deinit();
                        metal.release(mlib);
                    }
                } else {
                    std.debug.print("note: Metal 4 MPP shader compile skipped: {s}\n", .{mpp_diag.message()});
                }
            }
        }

        return eng;
    }

    pub fn deinit(self: *Engine) void {
        self.flushNoFail();
        self.p_gemm_f32.deinit();
        self.p_gemm_f16.deinit();
        self.p_gemm_f16_x16_y32.deinit();
        self.p_gemm_f16_x16_y16.deinit();
        self.p_gemm_f16_x32_y16.deinit();
        self.p_gemm_bf16.deinit();
        self.p_gemm_q8.deinit();
        self.p_layer_norm.deinit();
        self.p_layer_norm_warp.deinit();
        self.p_layer_norm_f16.deinit();
        self.p_layer_norm_warp_f16.deinit();
        self.p_add_layer_norm.deinit();
        self.p_add_layer_norm_warp.deinit();
        self.p_add_layer_norm_f16.deinit();
        self.p_add_layer_norm_warp_f16.deinit();
        self.p_rms_norm.deinit();
        self.p_rms_norm_warp.deinit();
        self.p_rms_norm_f16.deinit();
        self.p_rms_norm_warp_f16.deinit();
        self.p_add_rms_norm.deinit();
        self.p_add_rms_norm_warp.deinit();
        self.p_add_rms_norm_f16.deinit();
        self.p_add_rms_norm_warp_f16.deinit();
        self.p_gelu.deinit();
        self.p_silu.deinit();
        self.p_relu.deinit();
        self.p_add_scaled.deinit();
        self.p_swiglu_mul.deinit();
        self.p_rope.deinit();
        self.p_qassmax.deinit();
        self.p_sdpa.deinit();
        self.p_sdpa_f16out.deinit();
        self.p_sdpa_flash_f32_d16.deinit();
        self.p_sdpa_flash_f32_d32.deinit();
        self.p_sdpa_flash_f32_d64.deinit();
        self.p_sdpa_flash_f32_d128.deinit();
        self.p_sdpa_flash_f16_d16.deinit();
        self.p_sdpa_flash_f16_d32.deinit();
        self.p_sdpa_flash_f16_d64.deinit();
        self.p_sdpa_flash_f16_d128.deinit();
        self.p_sdpa_flash_f16_out16_d16.deinit();
        self.p_sdpa_flash_f16_out16_d32.deinit();
        self.p_sdpa_flash_f16_out16_d64.deinit();
        self.p_sdpa_flash_f16_out16_d128.deinit();
        self.p_split_kv_rope_rmsnorm.deinit();
        self.p_q_rope_rmsnorm_scale.deinit();
        self.p_transpose_rce.deinit();
        self.p_slice_kv_heads.deinit();
        self.p_copy_f32.deinit();
        self.p_broadcast_rows.deinit();
        self.p_slice_3d_prefix.deinit();
        self.p_slice_3d_prefix_f16.deinit();
        self.p_concat_3d_tokens.deinit();
        self.p_concat_3d_tokens_f16.deinit();
        self.p_split_3d_tokens.deinit();
        self.p_extract_kumo_col.deinit();
        self.p_scatter_kumo_col.deinit();
        self.p_log_scale_apply.deinit();
        self.p_causilo_emb_post.deinit();
        self.p_split_qkv.deinit();
        self.p_split_kv.deinit();
        self.p_swiglu_split_mul_f32.deinit();
        self.p_swiglu_split_mul_f16.deinit();
        self.p_add_col_y_emb.deinit();
        self.p_col_to_row_cls.deinit();
        self.p_assemble_tabpfn_v26.deinit();
        self.p_extract_col_slice.deinit();
        self.p_f32_to_f16.deinit();
        self.p_f32_to_bf16.deinit();
        self.p_gemm_epilogue_f32.deinit();
        self.p_gemm_epilogue_f16.deinit();
        self.p_mpp_gemm_f32.deinit();
        self.p_mpp_gemm_f16.deinit();
        self.p_mpp_gemm_f16_x16_y32.deinit();
        self.p_mpp_gemm_f16_x16_y16.deinit();
        self.p_mpp_gemm_f16_x32_y16.deinit();
        self.p_mpp_gemm_bf16.deinit();
        self.p_mpp_gemm_f16_x16_y16_64x64.deinit();
        self.p_mpp_gemm_f16_x16_y32_64x64.deinit();
        self.p_mpp_sdpa_flash_f16_d16.deinit();
        self.p_mpp_sdpa_flash_f16_d32.deinit();
        self.p_mpp_sdpa_flash_f16_d64.deinit();
        self.p_mpp_sdpa_flash_f16_d128.deinit();
        self.p_mpp_sdpa_flash_f16_out16_d16.deinit();
        self.p_mpp_sdpa_flash_f16_out16_d32.deinit();
        self.p_mpp_sdpa_flash_f16_out16_d64.deinit();
        self.p_mpp_sdpa_flash_f16_out16_d128.deinit();
        if (self.mpp_lib) |mlib| metal.release(mlib);
        self.dummy_buf.deinit();
        self.pool.destroy();
        self.dev.deinit();
        self.* = undefined;
    }

    pub fn isCpu(self: *const Engine) bool {
        return self.dev.is_cpu;
    }

    pub fn deviceName(self: *const Engine) []const u8 {
        return self.dev.name();
    }

    pub fn allocF32(self: *Engine, count: usize, diag: *metal.Diag) !metal.Buffer {
        const bytes = count * @sizeOf(f32);
        if (self.profile_enabled) {
            const t0 = nowUs();
            const b = try self.dev.buffer(bytes, diag);
            self.prof.alloc_count += 1;
            self.prof.alloc_bytes += bytes;
            self.prof.alloc_wall_us += nowUs() - t0;
            return b;
        }
        return self.dev.buffer(bytes, diag);
    }

    pub fn allocF32Uninit(self: *Engine, count: usize, diag: *metal.Diag) !metal.Buffer {
        const bytes = count * @sizeOf(f32);
        if (self.profile_enabled) {
            const t0 = nowUs();
            const b = try self.dev.bufferUninit(bytes, diag);
            self.prof.alloc_count += 1;
            self.prof.alloc_bytes += bytes;
            self.prof.alloc_wall_us += nowUs() - t0;
            return b;
        }
        return self.dev.bufferUninit(bytes, diag);
    }

    /// Load a 1D or ND float tensor as an F32 Metal/CUDA/CPU buffer.
    pub fn loadF32Tensor(self: *Engine, store: *const st.Store, name: []const u8, diag: *metal.Diag) !metal.Buffer {
        const info = store.get(name) orelse return error.TensorNotFound;
        const buf = try self.allocF32Uninit(info.numel(), diag);
        errdefer buf.deinit();
        _ = try store.readF32Into(name, buf.slice(f32)[0..info.numel()]);
        buf.freezeWeight();
        return buf;
    }

    /// Quantize an F32 weight slice [rows, cols] into group-32 symmetric INT8.
    pub fn makeWeightFromF32(self: *Engine, src: []const f32, rows: usize, cols: usize, diag: *metal.Diag) !Weight {
        const n = rows * cols;
        // Keep tiny projections (e.g. QASSMax 1->64 or 64->16) in FP32 to preserve precision.
        const eff_prec: WeightDType = if (cols >= 64 and rows >= 64) self.precision else .f32;
        switch (eff_prec) {
            .f32 => {
                const buf = try self.allocF32Uninit(n, diag);
                @memcpy(buf.slice(f32)[0..n], src[0..n]);
                buf.freezeWeight();
                return .{ .buf = buf, .dtype = .f32, .rows = rows, .cols = cols };
            },
            .f16 => {
                const buf = try self.dev.bufferUninit(n * @sizeOf(u16), diag);
                const dst = buf.slice(u16);
                for (0..n) |i| dst[i] = st.f32ToF16(src[i]);
                buf.freezeWeight();
                return .{ .buf = buf, .dtype = .f16, .rows = rows, .cols = cols };
            },
            .bf16 => {
                const buf = try self.dev.bufferUninit(n * @sizeOf(u16), diag);
                const dst = buf.slice(u16);
                for (0..n) |i| dst[i] = st.f32BitsToBf16(@bitCast(src[i]));
                buf.freezeWeight();
                return .{ .buf = buf, .dtype = .bf16, .rows = rows, .cols = cols };
            },
            .q8 => {
                const n_groups = (cols + 31) / 32;
                const k_pad = n_groups * 32;
                const q_buf = try self.dev.bufferUninit(rows * k_pad, diag);
                errdefer q_buf.deinit();
                const s_buf = try self.allocF32Uninit(rows * n_groups, diag);
                errdefer s_buf.deinit();

                const qs = q_buf.slice(i8);
                const ss = s_buf.slice(f32);
                const Ctx = struct { src: []const f32, qs: []i8, ss: []f32, cols: usize, n_groups: usize, k_pad: usize };
                self.pool.parallelFor(rows, 8, Ctx{ .src = src, .qs = qs, .ss = ss, .cols = cols, .n_groups = n_groups, .k_pad = k_pad }, struct {
                    fn run(c: Ctx, start: usize, end: usize) void {
                        for (start..end) |r| {
                            for (0..c.n_groups) |g| {
                                const k0 = g * 32;
                                const k1 = @min(k0 + 32, c.cols);
                                var amax: f32 = 0.0;
                                for (k0..k1) |k| amax = @max(amax, @abs(c.src[r * c.cols + k]));
                                const sc = if (amax > 0.0) amax / 127.0 else 0.0;
                                const inv_sc = if (amax > 0.0) 127.0 / amax else 0.0;
                                c.ss[r * c.n_groups + g] = sc;
                                for (0..32) |j| {
                                    const k = k0 + j;
                                    const qv: i8 = if (k < c.cols) blk: {
                                        const v = @round(c.src[r * c.cols + k] * inv_sc);
                                        break :blk @intFromFloat(std.math.clamp(v, -127.0, 127.0));
                                    } else 0;
                                    c.qs[r * c.k_pad + k] = qv;
                                }
                            }
                        }
                    }
                }.run);
                q_buf.freezeWeight();
                s_buf.freezeWeight();
                return .{ .buf = q_buf, .scales = s_buf, .dtype = .q8, .rows = rows, .cols = cols, .n_groups = n_groups };
            },
        }
    }

    /// Load a 2D weight matrix [out_features, in_features] in FP32, BF16, or Q8.
    pub fn loadWeight(self: *Engine, store: *const st.Store, name: []const u8, diag: *metal.Diag) !Weight {
        const info = store.get(name) orelse return error.TensorNotFound;
        if (info.ndim != 2) return error.ShapeMismatch;
        const rows = info.shape[0];
        const cols = info.shape[1];
        const n = rows * cols;
        const eff_prec: WeightDType = if (cols >= 64 and rows >= 64) self.precision else .f32;
        if (eff_prec == .f32) {
            const buf = try self.allocF32Uninit(n, diag);
            errdefer buf.deinit();
            _ = try store.readF32Into(name, buf.slice(f32)[0..n]);
            buf.freezeWeight();
            return .{ .buf = buf, .dtype = .f32, .rows = rows, .cols = cols };
        } else if (eff_prec == .f16) {
            const buf = try self.dev.bufferUninit(n * @sizeOf(u16), diag);
            errdefer buf.deinit();
            _ = try store.readF16Into(name, buf.slice(u16)[0..n]);
            buf.freezeWeight();
            return .{ .buf = buf, .dtype = .f16, .rows = rows, .cols = cols };
        } else if (eff_prec == .bf16) {
            const buf = try self.dev.bufferUninit(n * @sizeOf(u16), diag);
            errdefer buf.deinit();
            _ = try store.readBf16Into(name, buf.slice(u16)[0..n]);
            buf.freezeWeight();
            return .{ .buf = buf, .dtype = .bf16, .rows = rows, .cols = cols };
        } else {
            const tmp = try std.heap.smp_allocator.alloc(f32, n);
            defer std.heap.smp_allocator.free(tmp);
            _ = try store.readF32Into(name, tmp);
            return self.makeWeightFromF32(tmp, rows, cols, diag);
        }
    }

    pub fn loadLinear(self: *Engine, store: *const st.Store, w_name: []const u8, b_name: ?[]const u8, diag: *metal.Diag) !Linear {
        const w = try self.loadWeight(store, w_name, diag);
        errdefer w.deinit();
        const b: ?metal.Buffer = if (b_name) |bn|
            if (store.has(bn)) try self.loadF32Tensor(store, bn, diag) else null
        else
            null;
        return .{ .w = w, .b = b };
    }

    fn ensureEncoder(self: *Engine, diag: *metal.Diag) !*const metal.Encoder {
        if (self.active_enc == null) {
            self.active_pool = metal.AutoreleasePool.push();
            const cb = try self.dev.commandBuffer(diag);
            const enc = try cb.encoder(diag);
            self.active_cb = cb;
            self.active_enc = enc;
        }
        return &self.active_enc.?;
    }

    pub fn sync(self: *Engine, diag: *metal.Diag) !void {
        if (self.active_enc) |enc| {
            enc.end();
            self.active_enc = null;
        }
        if (self.active_cb) |cb| {
            cb.commit();
            self.active_cb = null;
            defer self.active_pool.pop();
            self.active_pool = .{ .token = null };
            try cb.wait(diag);
            const g0 = cb.gpuStartTime();
            const g1 = cb.gpuEndTime();
            const gus = if (g1 > g0) (g1 - g0) * 1e6 else 0.0;
            self.last_gpu_us = gus;
            self.batched_gpu_us += gus;
        }
    }

    pub fn resetProfile(self: *Engine) void {
        self.prof.reset();
        self.batched_gpu_us = 0.0;
    }

    fn profileRecord(self: *Engine, cat: ProfCat, a: usize, b: usize, c: usize, d: usize, diag: *metal.Diag) !void {
        if (!self.profile_enabled or self.dev.is_cpu) return;
        const t0 = nowUs();
        try self.sync(diag);
        const wus = nowUs() - t0;
        self.prof.record(cat, self.last_gpu_us, wus, a, b, c, d);
    }

    pub fn printProfile(self: *const Engine) void {
        const p = &self.prof;
        var total_gpu: f64 = 0.0;
        var total_wall: f64 = 0.0;
        var total_cnt: usize = 0;
        for (0..Profiler.N_CATS) |i| {
            total_gpu += p.gpu_us[i];
            total_wall += p.wall_us[i];
            total_cnt += p.counts[i];
        }
        std.debug.print("\n--- Metal Profile ({d} dispatches, GPU={d:.2}ms, sync_wall={d:.2}ms, alloc={d} bufs / {d:.2}MB / {d:.2}ms) ---\n", .{
            total_cnt,
            total_gpu * 1e-3,
            total_wall * 1e-3,
            p.alloc_count,
            @as(f64, @floatFromInt(p.alloc_bytes)) / (1024.0 * 1024.0),
            p.alloc_wall_us * 1e-3,
        });
        var order: [Profiler.N_CATS]usize = undefined;
        for (0..Profiler.N_CATS) |i| order[i] = i;
        var i: usize = 1;
        while (i < Profiler.N_CATS) : (i += 1) {
            const key = order[i];
            var j = i;
            while (j > 0 and p.gpu_us[order[j - 1]] < p.gpu_us[key]) : (j -= 1) order[j] = order[j - 1];
            order[j] = key;
        }
        for (order) |ci| {
            if (p.counts[ci] == 0) continue;
            const cat: ProfCat = @fromBackingInt(@intCast(ci));
            const pct = if (total_gpu > 0.0) p.gpu_us[ci] * 100.0 / total_gpu else 0.0;
            std.debug.print("  {s:15} n={d:4}  gpu={d:7.2}ms ({d:5.1}%)  avg={d:6.1}us  wall={d:7.2}ms\n", .{
                @tagName(cat),
                p.counts[ci],
                p.gpu_us[ci] * 1e-3,
                pct,
                p.gpu_us[ci] / @as(f64, @floatFromInt(p.counts[ci])),
                p.wall_us[ci] * 1e-3,
            });
        }
        var sorder: [Profiler.MAX_SHAPES]usize = undefined;
        for (0..p.n_shapes) |k| sorder[k] = k;
        i = 1;
        while (i < p.n_shapes) : (i += 1) {
            const key = sorder[i];
            var j = i;
            while (j > 0 and p.shapes[sorder[j - 1]].gpu_us < p.shapes[key].gpu_us) : (j -= 1) sorder[j] = sorder[j - 1];
            sorder[j] = key;
        }
        const top_n = @min(p.n_shapes, 12);
        if (top_n > 0) {
            std.debug.print("  Top {d} shapes by GPU time:\n", .{top_n});
            for (sorder[0..top_n]) |si| {
                const s = p.shapes[si];
                std.debug.print("    {s:15} ({d:5},{d:5},{d:5},{d:5}) n={d:3}  gpu={d:7.2}ms  avg={d:6.1}us\n", .{
                    @tagName(s.cat),
                    s.a,
                    s.b,
                    s.c,
                    s.d,
                    s.count,
                    s.gpu_us * 1e-3,
                    s.gpu_us / @as(f64, @floatFromInt(s.count)),
                });
            }
        }
    }

    pub fn benchKernels(self: *Engine, diag: *metal.Diag) !void {
        if (self.dev.is_cpu) {
            std.debug.print("bench-kernels requires Metal or CUDA GPU\n", .{});
            return;
        }
        const prev_prof = self.profile_enabled;
        self.profile_enabled = false;
        defer self.profile_enabled = prev_prof;

        std.debug.print("=== ztab GPU Kernel Microbenchmark ({s}, mpp={}, mpp_sdpa={}) ===\n", .{ self.dev.name(), self.has_mpp, self.has_mpp_sdpa });
        const gemm_shapes = [_][3]usize{
            .{ 15360, 256, 128 },
            .{ 640, 1024, 1024 },
            .{ 512, 128, 1024 },
            .{ 640, 2048, 1024 },
            .{ 640, 4096, 1024 },
        };
        const iters: usize = 50;
        const warmup: usize = 5;

        for (gemm_shapes) |sh| {
            const M = sh[0];
            const N = sh[1];
            const K = sh[2];
            const flops = 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));

            const x32 = try self.dev.bufferUninit(M * K * @sizeOf(f32), diag);
            defer x32.deinit();
            const x16 = try self.dev.bufferUninit(M * K * @sizeOf(u16), diag);
            defer x16.deinit();
            const y32 = try self.dev.bufferUninit(M * N * @sizeOf(f32), diag);
            defer y32.deinit();
            const y16 = try self.dev.bufferUninit(M * N * @sizeOf(u16), diag);
            defer y16.deinit();
            const bias = try self.dev.buffer(N * @sizeOf(f32), diag);
            defer bias.deinit();
            const w32 = try self.dev.bufferUninit(N * K * @sizeOf(f32), diag);
            defer w32.deinit();
            const w16 = try self.dev.bufferUninit(N * K * @sizeOf(u16), diag);
            defer w16.deinit();
            const wbf16 = try self.dev.bufferUninit(N * K * @sizeOf(u16), diag);
            defer wbf16.deinit();
            const n_groups = (K + 31) / 32;
            const wq8 = try self.dev.bufferUninit(N * n_groups * 32, diag);
            defer wq8.deinit();
            const ws = try self.dev.bufferUninit(N * n_groups * @sizeOf(f32), diag);
            defer ws.deinit();
            @memset(x32.bytes(), 0);
            @memset(x16.bytes(), 0);
            @memset(w32.bytes(), 0);
            @memset(w16.bytes(), 0);
            @memset(wbf16.bytes(), 0);
            @memset(wq8.bytes(), 0);
            @memset(ws.bytes(), 0);

            const Case = struct {
                label: []const u8,
                x: metal.Buffer,
                xf16: bool,
                w: Weight,
                b: ?metal.Buffer,
                y: metal.Buffer,
                yf16: bool,
                gelu: bool,
            };
            const cases = [_]Case{
                .{ .label = "f32  nobias ", .x = x32, .xf16 = false, .w = .{ .buf = w32, .dtype = .f32, .rows = N, .cols = K }, .b = null, .y = y32, .yf16 = false, .gelu = false },
                .{ .label = "f32  bias   ", .x = x32, .xf16 = false, .w = .{ .buf = w32, .dtype = .f32, .rows = N, .cols = K }, .b = bias, .y = y32, .yf16 = false, .gelu = false },
                .{ .label = "f16  x32y32 ", .x = x32, .xf16 = false, .w = .{ .buf = w16, .dtype = .f16, .rows = N, .cols = K }, .b = null, .y = y32, .yf16 = false, .gelu = false },
                .{ .label = "f16  x32y32b", .x = x32, .xf16 = false, .w = .{ .buf = w16, .dtype = .f16, .rows = N, .cols = K }, .b = bias, .y = y32, .yf16 = false, .gelu = false },
                .{ .label = "f16  x16y16 ", .x = x16, .xf16 = true, .w = .{ .buf = w16, .dtype = .f16, .rows = N, .cols = K }, .b = null, .y = y16, .yf16 = true, .gelu = false },
                .{ .label = "f16  x16y16g", .x = x16, .xf16 = true, .w = .{ .buf = w16, .dtype = .f16, .rows = N, .cols = K }, .b = bias, .y = y16, .yf16 = true, .gelu = true },
                .{ .label = "bf16 nobias ", .x = x32, .xf16 = false, .w = .{ .buf = wbf16, .dtype = .bf16, .rows = N, .cols = K }, .b = null, .y = y32, .yf16 = false, .gelu = false },
                .{ .label = "q8   nobias ", .x = x32, .xf16 = false, .w = .{ .buf = wq8, .scales = ws, .dtype = .q8, .rows = N, .cols = K, .n_groups = n_groups }, .b = null, .y = y32, .yf16 = false, .gelu = false },
            };
            for (cases) |c| {
                for (0..warmup) |_| try self.gemmAmp(c.x, c.xf16, c.w, c.b, c.y, c.yf16, M, false, c.gelu, diag);
                try self.sync(diag);
                for (0..iters) |_| try self.gemmAmp(c.x, c.xf16, c.w, c.b, c.y, c.yf16, M, false, c.gelu, diag);
                try self.sync(diag);
                const us = self.last_gpu_us / @as(f64, @floatFromInt(iters));
                const tflops = if (us > 0.0) flops / (us * 1e6) else 0.0;
                std.debug.print("  GEMM {s} [{d:5}x{d:4}]x[{d:4}x{d:4}]^T : {d:7.1} us  ({d:5.2} TFLOP/s)\n", .{ c.label, M, K, N, K, us, tflops });
            }
        }

        const sdpa_shapes = [_][5]usize{
            .{ 640, 4, 24, 24, 32 },
            .{ 20, 4, 640, 128, 32 },
            .{ 1, 8, 640, 512, 64 },
            .{ 1, 16, 640, 512, 64 },
            .{ 1, 8, 640, 512, 128 },
        };
        for (sdpa_shapes) |sh| {
            const B = sh[0];
            const H = sh[1];
            const Lq = sh[2];
            const Lk = sh[3];
            const D = sh[4];
            const q = try self.dev.buffer(B * Lq * H * D * @sizeOf(f32), diag);
            defer q.deinit();
            const k = try self.dev.buffer(B * Lk * H * D * @sizeOf(f32), diag);
            defer k.deinit();
            const v = try self.dev.buffer(B * Lk * H * D * @sizeOf(f32), diag);
            defer v.deinit();
            const o = try self.dev.bufferUninit(B * Lq * H * D * @sizeOf(f32), diag);
            defer o.deinit();
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

            const saved_prec = self.precision;
            defer self.precision = saved_prec;
            for ([_]WeightDType{ .f32, .f16 }) |prec| {
                self.precision = prec;
                for (0..warmup) |_| try self.sdpaBatched(q, k, v, o, B, Lq, Lk, H, H, D, scale, 0, diag);
                try self.sync(diag);
                for (0..iters) |_| try self.sdpaBatched(q, k, v, o, B, Lq, Lk, H, H, D, scale, 0, diag);
                try self.sync(diag);
                const us = self.last_gpu_us / @as(f64, @floatFromInt(iters));
                std.debug.print("  SDPA flash_{s:3} B={d:3} H={d:2} Lq={d:3} Lk={d:3} D={d:3}: {d:7.1} us\n", .{ @tagName(prec), B, H, Lq, Lk, D, us });
            }
            {
                self.precision = .f16;
                const o16 = try self.dev.bufferUninit(B * Lq * H * D * @sizeOf(u16), diag);
                defer o16.deinit();
                for (0..warmup) |_| try self.sdpaBatchedActOut(q, k, v, o16, B, Lq, Lk, H, H, D, scale, 0, diag);
                try self.sync(diag);
                for (0..iters) |_| try self.sdpaBatchedActOut(q, k, v, o16, B, Lq, Lk, H, H, D, scale, 0, diag);
                try self.sync(diag);
                const us = self.last_gpu_us / @as(f64, @floatFromInt(iters));
                std.debug.print("  SDPA out16     B={d:3} H={d:2} Lq={d:3} Lk={d:3} D={d:3}: {d:7.1} us\n", .{ B, H, Lq, Lk, D, us });
            }
            if (B == 640 and Lq == 24) {
                for (0..warmup) |_| {
                    const enc = try self.ensureEncoder(diag);
                    enc.setPipeline(self.p_sdpa);
                    enc.setBuffer(q, 0, 0);
                    enc.setBuffer(k, 0, 1);
                    enc.setBuffer(v, 0, 2);
                    enc.setBuffer(o, 0, 3);
                    enc.setValue(SdpaParams{ .B = @intCast(B), .Lq = @intCast(Lq), .Lk = @intCast(Lk), .Hq = @intCast(H), .Hkv = @intCast(H), .D = @intCast(D), .scale = scale, .k_limit = 0 }, 4);
                    enc.dispatchGroups(.{ .width = Lq, .height = H, .depth = B }, .{ .width = 32, .height = 1, .depth = 1 });
                }
                try self.sync(diag);
                for (0..iters) |_| {
                    const enc = try self.ensureEncoder(diag);
                    enc.setPipeline(self.p_sdpa);
                    enc.setBuffer(q, 0, 0);
                    enc.setBuffer(k, 0, 1);
                    enc.setBuffer(v, 0, 2);
                    enc.setBuffer(o, 0, 3);
                    enc.setValue(SdpaParams{ .B = @intCast(B), .Lq = @intCast(Lq), .Lk = @intCast(Lk), .Hq = @intCast(H), .Hkv = @intCast(H), .D = @intCast(D), .scale = scale, .k_limit = 0 }, 4);
                    enc.dispatchGroups(.{ .width = Lq, .height = H, .depth = B }, .{ .width = 32, .height = 1, .depth = 1 });
                }
                try self.sync(diag);
                const us = self.last_gpu_us / @as(f64, @floatFromInt(iters));
                std.debug.print("  SDPA batched   B={d:3} H={d:2} Lq={d:3} Lk={d:3} D={d:3}: {d:7.1} us\n", .{ B, H, Lq, Lk, D, us });
            }
        }
    }

    fn flushNoFail(self: *Engine) void {
        var diag: metal.Diag = .{};
        self.sync(&diag) catch {};
    }

    // ------------------------------------------------------------------------
    // Compute Operations (Metal + CPU)
    // ------------------------------------------------------------------------

    /// Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N]), optionally adding to existing Y.
    pub fn gemm(
        self: *Engine,
        x: metal.Buffer,
        w: Weight,
        bias: ?metal.Buffer,
        y: metal.Buffer,
        M: usize,
        accumulate: bool,
        diag: *metal.Diag,
    ) !void {
        return self.gemmEx(x, w, bias, y, M, accumulate, false, diag);
    }

    pub fn useActF16(self: *const Engine) bool {
        return !self.dev.is_cpu and self.precision == .f16;
    }

    pub fn actElemSize(self: *const Engine) usize {
        return if (self.useActF16()) @sizeOf(u16) else @sizeOf(f32);
    }

    pub fn allocActUninit(self: *Engine, count: usize, diag: *metal.Diag) !metal.Buffer {
        const bytes = if (self.useActF16()) count * @sizeOf(u16) else count * @sizeOf(f32);
        if (self.profile_enabled) {
            const t0 = nowUs();
            const b = try self.dev.bufferUninit(bytes, diag);
            self.prof.alloc_count += 1;
            self.prof.alloc_bytes += bytes;
            self.prof.alloc_wall_us += nowUs() - t0;
            return b;
        }
        return self.dev.bufferUninit(bytes, diag);
    }

    pub fn gemmAmp(
        self: *Engine,
        x: metal.Buffer,
        x_f16: bool,
        w: Weight,
        bias: ?metal.Buffer,
        y: metal.Buffer,
        y_f16: bool,
        M: usize,
        accumulate: bool,
        apply_gelu: bool,
        diag: *metal.Diag,
    ) !void {
        if (M == 0) return;
        const N = w.rows;
        const K = w.cols;
        if (self.dev.is_cpu) {
            std.debug.assert(!x_f16 and !y_f16);
            self.cpuGemm(x.slice(f32)[0 .. M * K], w, if (bias) |b| b.slice(f32)[0..N] else null, y.slice(f32)[0 .. M * N], M, N, K, accumulate);
            if (apply_gelu) try self.geluInplace(y, M * N, diag);
            return;
        }
        const enc = try self.ensureEncoder(diag);
        const has_bias: u32 = (@as(u32, if (bias != null) 1 else 0)) |
            (@as(u32, if (accumulate) 2 else 0)) |
            (@as(u32, if (apply_gelu) 4 else 0));
        if (self.dev.cuda_dev) |cdev| {
            if (cdev.hasCublas() and w.dtype != .q8 and !(accumulate and apply_gelu)) {
                const w_ptr = w.buf.cudaDevicePtr(0, false);
                const y_ptr = y.cudaDevicePtr(0, true);
                var ok = false;
                switch (w.dtype) {
                    .f32 => {
                        const x_ptr = x.cudaDevicePtr(0, false);
                        ok = cdev.gemmSgemm(@intCast(M), @intCast(N), @intCast(K), w_ptr, x_ptr, y_ptr, accumulate);
                    },
                    .f16 => {
                        const xh_ptr = if (x_f16) x.cudaDevicePtr(0, false) else blk: {
                            const scratch = try cdev.ensureScratchF16(M * K, diag);
                            const n_el: u32 = @intCast(M * K);
                            enc.setPipeline(self.p_f32_to_f16);
                            enc.setBufferRo(x, 0, 0);
                            enc.setValue(scratch, 1);
                            enc.setValue(n_el, 2);
                            enc.dispatchThreads(.{ .width = M * K }, .{ .width = 256 });
                            break :blk scratch;
                        };
                        ok = cdev.gemmF16(@intCast(M), @intCast(N), @intCast(K), w_ptr, xh_ptr, y_ptr, y_f16, accumulate);
                    },
                    .bf16 => {
                        const scratch = try cdev.ensureScratchBf16(M * K, diag);
                        const n_el: u32 = @intCast(M * K);
                        enc.setPipeline(self.p_f32_to_bf16);
                        enc.setBufferRo(x, 0, 0);
                        enc.setValue(scratch, 1);
                        enc.setValue(n_el, 2);
                        enc.dispatchThreads(.{ .width = M * K }, .{ .width = 256 });
                        ok = cdev.gemmBf16(@intCast(M), @intCast(N), @intCast(K), w_ptr, scratch, y_ptr, accumulate);
                    },
                    .q8 => unreachable,
                }
                if (ok) {
                    if (bias != null or apply_gelu) {
                        const eparams: GemmParams = .{
                            .M = @intCast(M),
                            .N = @intCast(N),
                            .K = @intCast(K),
                            .has_bias = has_bias,
                        };
                        enc.setPipeline(if (y_f16) self.p_gemm_epilogue_f16 else self.p_gemm_epilogue_f32);
                        enc.setBuffer(y, 0, 0);
                        enc.setBufferRo(bias orelse self.dummy_buf, 0, 1);
                        enc.setValue(eparams, 2);
                        enc.dispatchThreads(.{ .width = M * N }, .{ .width = 256 });
                    }
                    const cat: ProfCat = switch (w.dtype) {
                        .f32 => .gemm_f32,
                        .f16 => .gemm_f16,
                        .bf16 => .gemm_bf16,
                        .q8 => .gemm_q8,
                    };
                    const flags: usize = has_bias | (@as(usize, if (x_f16) 8 else 0)) | (@as(usize, if (y_f16) 16 else 0));
                    try self.profileRecord(cat, M, N, K, flags, diag);
                    return;
                }
            }
        }
        var tile_n: usize = 64;
        if (w.dtype == .q8) {
            const qparams: GemmQ8Params = .{
                .M = @intCast(M),
                .N = @intCast(N),
                .K = @intCast(K),
                .has_bias = has_bias,
                .n_groups = @intCast(w.n_groups),
            };
            enc.setPipeline(self.p_gemm_q8);
            enc.setBuffer(x, 0, 0);
            enc.setBuffer(w.buf, 0, 1);
            enc.setBuffer(w.scales.?, 0, 2);
            enc.setBuffer(bias orelse self.dummy_buf, 0, 3);
            enc.setBuffer(y, 0, 4);
            enc.setValue(qparams, 5);
        } else {
            const params: GemmParams = .{
                .M = @intCast(M),
                .N = @intCast(N),
                .K = @intCast(K),
                .has_bias = has_bias,
            };
            // Shape/dtype-aware MPP dispatch (measured on Apple M5 Ultra):
            // - half x half: MPP wins on 100% of shapes; 64x64 tile wins when M >= 640 && N >= 2048.
            // - f32/bf16/mixed (x32): MPP 64x32 beats MSL 3.1 64x64 on all shapes EXCEPT tiny-K tall-skinny (K <= 128 && M >= 4096).
            const is_x16_w16 = x_f16 and w.dtype == .f16;
            const use_mpp = self.has_mpp and (is_x16_w16 or !(K <= 128 and M >= 4096));
            const use_mpp_64x64 = self.has_mpp and is_x16_w16 and self.p_mpp_gemm_f16_x16_y16_64x64.obj != null and (M >= 640 and N >= 2048);
            const pipe = if (use_mpp)
                (if (w.dtype == .f16)
                    if (x_f16 and y_f16) (if (use_mpp_64x64) self.p_mpp_gemm_f16_x16_y16_64x64 else self.p_mpp_gemm_f16_x16_y16) else if (x_f16) (if (use_mpp_64x64) self.p_mpp_gemm_f16_x16_y32_64x64 else self.p_mpp_gemm_f16_x16_y32) else if (y_f16) self.p_mpp_gemm_f16_x32_y16 else self.p_mpp_gemm_f16
                else if (w.dtype == .bf16)
                    self.p_mpp_gemm_bf16
                else
                    self.p_mpp_gemm_f32)
            else
                (if (w.dtype == .f16)
                    if (x_f16 and y_f16) self.p_gemm_f16_x16_y16 else if (x_f16) self.p_gemm_f16_x16_y32 else if (y_f16) self.p_gemm_f16_x32_y16 else self.p_gemm_f16
                else if (w.dtype == .bf16)
                    self.p_gemm_bf16
                else
                    self.p_gemm_f32);
            tile_n = if (use_mpp and !use_mpp_64x64) 32 else 64;
            enc.setPipeline(pipe);
            enc.setBuffer(x, 0, 0);
            enc.setBuffer(w.buf, 0, 1);
            enc.setBuffer(bias orelse self.dummy_buf, 0, 2);
            enc.setBuffer(y, 0, 3);
            enc.setValue(params, 4);
        }
        enc.dispatchGroups(
            .{ .width = (N + tile_n - 1) / tile_n, .height = (M + 63) / 64, .depth = 1 },
            .{ .width = 128, .height = 1, .depth = 1 },
        );
        const cat: ProfCat = switch (w.dtype) {
            .f32 => .gemm_f32,
            .f16 => .gemm_f16,
            .bf16 => .gemm_bf16,
            .q8 => .gemm_q8,
        };
        const flags: usize = has_bias | (@as(usize, if (x_f16) 8 else 0)) | (@as(usize, if (y_f16) 16 else 0));
        try self.profileRecord(cat, M, N, K, flags, diag);
    }

    pub fn gemmEx(
        self: *Engine,
        x: metal.Buffer,
        w: Weight,
        bias: ?metal.Buffer,
        y: metal.Buffer,
        M: usize,
        accumulate: bool,
        apply_gelu: bool,
        diag: *metal.Diag,
    ) !void {
        return self.gemmAmp(x, false, w, bias, y, false, M, accumulate, apply_gelu, diag);
    }

    pub fn linear(self: *Engine, x: metal.Buffer, lin: Linear, y: metal.Buffer, M: usize, accumulate: bool, diag: *metal.Diag) !void {
        return self.gemm(x, lin.w, lin.b, y, M, accumulate, diag);
    }

    pub fn linearGelu(self: *Engine, x: metal.Buffer, lin: Linear, y: metal.Buffer, M: usize, diag: *metal.Diag) !void {
        return self.gemmEx(x, lin.w, lin.b, y, M, false, true, diag);
    }

    pub fn linearActIn(self: *Engine, x: metal.Buffer, lin: Linear, y: metal.Buffer, M: usize, accumulate: bool, diag: *metal.Diag) !void {
        const use_h = self.useActF16() and lin.w.dtype == .f16;
        return self.gemmAmp(x, use_h, lin.w, lin.b, y, false, M, accumulate, false, diag);
    }

    pub fn linearActInOut(self: *Engine, x: metal.Buffer, lin: Linear, y: metal.Buffer, M: usize, diag: *metal.Diag) !void {
        const use_h = self.useActF16() and lin.w.dtype == .f16;
        return self.gemmAmp(x, use_h, lin.w, lin.b, y, use_h, M, false, false, diag);
    }

    pub fn linearActInOutGelu(self: *Engine, x: metal.Buffer, lin: Linear, y: metal.Buffer, M: usize, diag: *metal.Diag) !void {
        const use_h = self.useActF16() and lin.w.dtype == .f16;
        return self.gemmAmp(x, use_h, lin.w, lin.b, y, use_h, M, false, true, diag);
    }

    pub fn linearActOutGelu(self: *Engine, x: metal.Buffer, lin: Linear, y: metal.Buffer, M: usize, diag: *metal.Diag) !void {
        const use_h = self.useActF16() and lin.w.dtype == .f16;
        return self.gemmAmp(x, false, lin.w, lin.b, y, use_h, M, false, true, diag);
    }

    pub fn layerNorm(
        self: *Engine,
        x: metal.Buffer,
        w: ?metal.Buffer,
        b: ?metal.Buffer,
        y: metal.Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        diag: *metal.Diag,
    ) !void {
        return self.layerNormImpl(x, null, w, b, y, rows, dim, eps, false, diag);
    }

    pub fn layerNormAct(
        self: *Engine,
        x: metal.Buffer,
        w: ?metal.Buffer,
        b: ?metal.Buffer,
        y: metal.Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        diag: *metal.Diag,
    ) !void {
        return self.layerNormImpl(x, null, w, b, y, rows, dim, eps, self.useActF16(), diag);
    }

    pub fn addLayerNormAct(
        self: *Engine,
        x: metal.Buffer,
        delta: metal.Buffer,
        w: ?metal.Buffer,
        b: ?metal.Buffer,
        y: metal.Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        diag: *metal.Diag,
    ) !void {
        return self.layerNormImpl(x, delta, w, b, y, rows, dim, eps, self.useActF16(), diag);
    }

    fn layerNormImpl(
        self: *Engine,
        x: metal.Buffer,
        delta: ?metal.Buffer,
        w: ?metal.Buffer,
        b: ?metal.Buffer,
        y: metal.Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        out_f16: bool,
        diag: *metal.Diag,
    ) !void {
        if (rows == 0) return;
        if (self.dev.is_cpu) {
            if (delta) |d_buf| {
                const xs = x.slice(f32);
                const ds = d_buf.slice(f32);
                for (0..rows * dim) |i| xs[i] += ds[i];
            }
            const xs = x.slice(f32);
            const ys = y.slice(f32);
            const ws = if (w) |wb| wb.slice(f32) else null;
            const bs = if (b) |bb| bb.slice(f32) else null;
            const Ctx = struct { xs: []const f32, ys: []f32, ws: ?[]const f32, bs: ?[]const f32, dim: usize, eps: f32 };
            self.pool.parallelFor(rows, 16, Ctx{ .xs = xs, .ys = ys, .ws = ws, .bs = bs, .dim = dim, .eps = eps }, struct {
                fn run(c: Ctx, s: usize, e: usize) void {
                    for (s..e) |r| {
                        const xr = c.xs[r * c.dim .. (r + 1) * c.dim];
                        const yr = c.ys[r * c.dim .. (r + 1) * c.dim];
                        var sum: f32 = 0;
                        for (xr) |v| sum += v;
                        const mean = sum / @as(f32, @floatFromInt(c.dim));
                        var vsum: f32 = 0;
                        for (xr) |v| {
                            const d = v - mean;
                            vsum += d * d;
                        }
                        const inv_std = 1.0 / @sqrt(vsum / @as(f32, @floatFromInt(c.dim)) + c.eps);
                        for (0..c.dim) |j| {
                            var out = (xr[j] - mean) * inv_std;
                            if (c.ws) |wv| out *= wv[j];
                            if (c.bs) |bv| out += bv[j];
                            yr[j] = out;
                        }
                    }
                }
            }.run);
            return;
        }
        const enc = try self.ensureEncoder(diag);
        const flags: u32 = (@as(u32, if (w != null) 1 else 0)) | (@as(u32, if (b != null) 2 else 0));
        const params: NormParams = .{ .rows = @intCast(rows), .dim = @intCast(dim), .eps = eps, .flags = flags };
        const use_warp = dim <= 256;
        if (delta) |d_buf| {
            enc.setPipeline(if (out_f16)
                (if (use_warp) self.p_add_layer_norm_warp_f16 else self.p_add_layer_norm_f16)
            else
                (if (use_warp) self.p_add_layer_norm_warp else self.p_add_layer_norm));
            enc.setBuffer(x, 0, 0);
            enc.setBuffer(d_buf, 0, 1);
            enc.setBuffer(w orelse self.dummy_buf, 0, 2);
            enc.setBuffer(b orelse self.dummy_buf, 0, 3);
            enc.setBuffer(y, 0, 4);
            enc.setValue(params, 5);
        } else {
            enc.setPipeline(if (out_f16)
                (if (use_warp) self.p_layer_norm_warp_f16 else self.p_layer_norm_f16)
            else
                (if (use_warp) self.p_layer_norm_warp else self.p_layer_norm));
            enc.setBuffer(x, 0, 0);
            enc.setBuffer(w orelse self.dummy_buf, 0, 1);
            enc.setBuffer(b orelse self.dummy_buf, 0, 2);
            enc.setBuffer(y, 0, 3);
            enc.setValue(params, 4);
        }
        enc.dispatchGroups(.{ .width = rows }, .{ .width = if (use_warp) 32 else 128 });
        try self.profileRecord(if (delta != null) .add_norm else .norm, rows, dim, if (out_f16) 16 else 32, 0, diag);
    }

    pub fn rmsNorm(
        self: *Engine,
        x: metal.Buffer,
        w: ?metal.Buffer,
        y: metal.Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        diag: *metal.Diag,
    ) !void {
        return self.rmsNormImpl(x, null, w, y, rows, dim, eps, false, false, diag);
    }

    pub fn rmsNormAct(
        self: *Engine,
        x: metal.Buffer,
        w: ?metal.Buffer,
        y: metal.Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        diag: *metal.Diag,
    ) !void {
        return self.rmsNormImpl(x, null, w, y, rows, dim, eps, false, self.useActF16(), diag);
    }

    pub fn addRmsNormAct(
        self: *Engine,
        x: metal.Buffer,
        delta: metal.Buffer,
        w: ?metal.Buffer,
        y: metal.Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        diag: *metal.Diag,
    ) !void {
        return self.rmsNormImpl(x, delta, w, y, rows, dim, eps, false, self.useActF16(), diag);
    }

    pub fn rmsNormClamp(
        self: *Engine,
        x: metal.Buffer,
        w: ?metal.Buffer,
        y: metal.Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        clamp_eps: bool,
        diag: *metal.Diag,
    ) !void {
        return self.rmsNormImpl(x, null, w, y, rows, dim, eps, clamp_eps, false, diag);
    }

    fn rmsNormImpl(
        self: *Engine,
        x: metal.Buffer,
        delta: ?metal.Buffer,
        w: ?metal.Buffer,
        y: metal.Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        clamp_eps: bool,
        out_f16: bool,
        diag: *metal.Diag,
    ) !void {
        if (rows == 0) return;
        if (self.dev.is_cpu) {
            if (delta) |d_buf| {
                const xs = x.slice(f32);
                const ds = d_buf.slice(f32);
                for (0..rows * dim) |i| xs[i] += ds[i];
            }
            const xs = x.slice(f32);
            const ys = y.slice(f32);
            const ws = if (w) |wb| wb.slice(f32) else null;
            const Ctx = struct { xs: []const f32, ys: []f32, ws: ?[]const f32, dim: usize, eps: f32, clamp_eps: bool };
            self.pool.parallelFor(rows, 16, Ctx{ .xs = xs, .ys = ys, .ws = ws, .dim = dim, .eps = eps, .clamp_eps = clamp_eps }, struct {
                fn run(c: Ctx, s: usize, e: usize) void {
                    for (s..e) |r| {
                        const xr = c.xs[r * c.dim .. (r + 1) * c.dim];
                        const yr = c.ys[r * c.dim .. (r + 1) * c.dim];
                        var vsum: f32 = 0;
                        for (xr) |v| vsum += v * v;
                        const mean_sq = vsum / @as(f32, @floatFromInt(c.dim));
                        const inv_rms = 1.0 / @sqrt(if (c.clamp_eps) @max(mean_sq, c.eps) else (mean_sq + c.eps));
                        for (0..c.dim) |j| {
                            var out = xr[j] * inv_rms;
                            if (c.ws) |wv| out *= wv[j];
                            yr[j] = out;
                        }
                    }
                }
            }.run);
            return;
        }
        const enc = try self.ensureEncoder(diag);
        const flags: u32 = (@as(u32, if (w != null) 1 else 0)) | (@as(u32, if (clamp_eps) 2 else 0));
        const params: NormParams = .{ .rows = @intCast(rows), .dim = @intCast(dim), .eps = eps, .flags = flags };
        const use_warp = dim <= 256;
        if (delta) |d_buf| {
            enc.setPipeline(if (out_f16)
                (if (use_warp) self.p_add_rms_norm_warp_f16 else self.p_add_rms_norm_f16)
            else
                (if (use_warp) self.p_add_rms_norm_warp else self.p_add_rms_norm));
            enc.setBuffer(x, 0, 0);
            enc.setBuffer(d_buf, 0, 1);
            enc.setBuffer(w orelse self.dummy_buf, 0, 2);
            enc.setBuffer(y, 0, 3);
            enc.setValue(params, 4);
        } else {
            enc.setPipeline(if (out_f16)
                (if (use_warp) self.p_rms_norm_warp_f16 else self.p_rms_norm_f16)
            else
                (if (use_warp) self.p_rms_norm_warp else self.p_rms_norm));
            enc.setBuffer(x, 0, 0);
            enc.setBuffer(w orelse self.dummy_buf, 0, 1);
            enc.setBuffer(y, 0, 2);
            enc.setValue(params, 3);
        }
        enc.dispatchGroups(.{ .width = rows }, .{ .width = if (use_warp) 32 else 128 });
        try self.profileRecord(if (delta != null) .add_norm else .norm, rows, dim, if (out_f16) 16 else 32, 1, diag);
    }

    pub fn geluInplace(self: *Engine, x: metal.Buffer, n: usize, diag: *metal.Diag) !void {
        if (n == 0) return;
        if (self.dev.is_cpu) {
            const xs = x.slice(f32)[0..n];
            const Ctx = struct { xs: []f32 };
            self.pool.parallelFor(n, 4096, Ctx{ .xs = xs }, struct {
                fn run(c: Ctx, s: usize, e: usize) void {
                    for (s..e) |i| c.xs[i] = geluScalar(c.xs[i]);
                }
            }.run);
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_gelu);
        enc.setBuffer(x, 0, 0);
        enc.setValue(ElemParams{ .n = @intCast(n), .alpha = 0 }, 1);
        enc.dispatchThreads(.{ .width = n }, .{ .width = 256 });
        try self.profileRecord(.elem, n, 0, 0, 0, diag);
    }

    pub fn siluInplace(self: *Engine, x: metal.Buffer, n: usize, diag: *metal.Diag) !void {
        if (n == 0) return;
        if (self.dev.is_cpu) {
            const xs = x.slice(f32)[0..n];
            for (xs) |*v| v.* = v.* / (1.0 + @exp(-v.*));
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_silu);
        enc.setBuffer(x, 0, 0);
        enc.setValue(ElemParams{ .n = @intCast(n), .alpha = 0 }, 1);
        enc.dispatchThreads(.{ .width = n }, .{ .width = 256 });
        try self.profileRecord(.elem, n, 0, 0, 1, diag);
    }

    pub fn addScaled(self: *Engine, y: metal.Buffer, x: metal.Buffer, n: usize, alpha: f32, diag: *metal.Diag) !void {
        if (n == 0) return;
        if (self.dev.is_cpu) {
            const ys = y.slice(f32)[0..n];
            const xs = x.slice(f32)[0..n];
            for (0..n) |i| ys[i] += alpha * xs[i];
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_add_scaled);
        enc.setBuffer(y, 0, 0);
        enc.setBuffer(x, 0, 1);
        enc.setValue(ElemParams{ .n = @intCast(n), .alpha = alpha }, 2);
        enc.dispatchThreads(.{ .width = n }, .{ .width = 256 });
        try self.profileRecord(.elem, n, 0, 0, 2, diag);
    }

    pub fn swigluMul(self: *Engine, gate: metal.Buffer, val: metal.Buffer, out: metal.Buffer, n: usize, diag: *metal.Diag) !void {
        if (n == 0) return;
        if (self.dev.is_cpu) {
            const gs = gate.slice(f32)[0..n];
            const vs = val.slice(f32)[0..n];
            const os = out.slice(f32)[0..n];
            const Ctx = struct { gs: []const f32, vs: []const f32, os: []f32 };
            self.pool.parallelFor(n, 4096, Ctx{ .gs = gs, .vs = vs, .os = os }, struct {
                fn run(c: Ctx, s: usize, e: usize) void {
                    for (s..e) |i| {
                        const g = c.gs[i];
                        c.os[i] = (g / (1.0 + @exp(-g))) * c.vs[i];
                    }
                }
            }.run);
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_swiglu_mul);
        enc.setBuffer(gate, 0, 0);
        enc.setBuffer(val, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(ElemParams{ .n = @intCast(n), .alpha = 0 }, 3);
        enc.dispatchThreads(.{ .width = n }, .{ .width = 256 });
        try self.profileRecord(.elem, n, 0, 0, 3, diag);
    }

    pub fn rope1d(self: *Engine, x: metal.Buffer, B: usize, L: usize, H: usize, D: usize, base: f32, interleaved: bool, diag: *metal.Diag) !void {
        if (B * L == 0) return;
        if (self.dev.is_cpu) {
            const xs = x.slice(f32);
            const half_d = D / 2;
            const Ctx = struct { xs: []f32, L: usize, H: usize, D: usize, half_d: usize, base: f32, interleaved: bool };
            self.pool.parallelFor(B * L, 16, Ctx{ .xs = xs, .L = L, .H = H, .D = D, .half_d = half_d, .base = base, .interleaved = interleaved }, struct {
                fn run(c: Ctx, s: usize, e: usize) void {
                    for (s..e) |bl| {
                        const l = bl % c.L;
                        for (0..c.H) |h| {
                            const off = (bl * c.H + h) * c.D;
                            for (0..c.half_d) |p| {
                                const exp_arg = -@as(f32, @floatFromInt(2 * p)) / @as(f32, @floatFromInt(c.D));
                                const inv_freq = std.math.pow(f32, c.base, exp_arg);
                                const angle = @as(f32, @floatFromInt(l)) * inv_freq;
                                const cs = @cos(angle);
                                const sn = @sin(angle);
                                if (!c.interleaved) {
                                    const x0 = c.xs[off + p];
                                    const x1 = c.xs[off + c.half_d + p];
                                    c.xs[off + p] = x0 * cs - x1 * sn;
                                    c.xs[off + c.half_d + p] = x0 * sn + x1 * cs;
                                } else {
                                    const x0 = c.xs[off + 2 * p];
                                    const x1 = c.xs[off + 2 * p + 1];
                                    c.xs[off + 2 * p] = x0 * cs - x1 * sn;
                                    c.xs[off + 2 * p + 1] = x0 * sn + x1 * cs;
                                }
                            }
                        }
                    }
                }
            }.run);
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_rope);
        enc.setBuffer(x, 0, 0);
        enc.setValue(RopeParams{
            .B = @intCast(B),
            .L = @intCast(L),
            .H = @intCast(H),
            .D = @intCast(D),
            .base = base,
            .interleaved = if (interleaved) 1 else 0,
        }, 1);
        enc.dispatchThreads(.{ .width = D / 2, .height = H, .depth = B * L }, .{ .width = @min(D / 2, 32), .height = 1, .depth = 1 });
        try self.profileRecord(.rope, B, L, H, D, diag);
    }

    pub fn qassmaxApply(self: *Engine, q: metal.Buffer, base_scale: metal.Buffer, q_mod: ?metal.Buffer, BL: usize, H: usize, D: usize, diag: *metal.Diag) !void {
        const mode: u32 = if (q_mod != null) 1 else 0;
        return self.qassmaxApplyMode(q, base_scale, q_mod, BL, H, D, mode, diag);
    }

    pub fn qassmaxApplyMode(self: *Engine, q: metal.Buffer, base_scale: metal.Buffer, q_mod: ?metal.Buffer, BL: usize, H: usize, D: usize, mode: u32, diag: *metal.Diag) !void {
        const total = BL * H * D;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const qs = q.slice(f32)[0..total];
            const bs = base_scale.slice(f32)[0 .. H * D];
            const qm = if (q_mod) |mb| mb.slice(f32)[0..total] else null;
            const ln2: f32 = 0.6931471805599453;
            const inv_ln2: f32 = 1.4426950408889634;
            for (0..total) |i| {
                var s = bs[i % (H * D)];
                if (mode == 1) {
                    if (qm) |m| s *= (1.0 + std.math.tanh(m[i]));
                } else if (mode == 2) {
                    if (qm) |m| s *= @exp(ln2 * std.math.tanh(m[i] * inv_ln2));
                }
                qs[i] *= s;
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_qassmax);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(base_scale, 0, 1);
        enc.setBuffer(q_mod orelse self.dummy_buf, 0, 2);
        enc.setValue(QassmaxParams{ .BL = @intCast(BL), .H = @intCast(H), .D = @intCast(D), .has_qmod = mode }, 3);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.qassmax, BL, H, D, mode, diag);
    }

    /// Batched SDPA: Q[B, Lq, Hq, D], K[B, Lk, Hkv, D], V[B, Lk, Hkv, D] -> O[B, Lq, Hq, D] (FP32 output).
    pub fn sdpaBatched(
        self: *Engine,
        q: metal.Buffer,
        k: metal.Buffer,
        v: metal.Buffer,
        o: metal.Buffer,
        B: usize,
        Lq: usize,
        Lk: usize,
        Hq: usize,
        Hkv: usize,
        D: usize,
        scale: f32,
        k_limit: usize,
        diag: *metal.Diag,
    ) !void {
        return self.sdpaBatchedImpl(q, k, v, o, B, Lq, Lk, Hq, Hkv, D, scale, k_limit, false, diag);
    }

    /// Batched SDPA writing FP16 output when `useActF16()` is enabled (else FP32).
    pub fn sdpaBatchedActOut(
        self: *Engine,
        q: metal.Buffer,
        k: metal.Buffer,
        v: metal.Buffer,
        o: metal.Buffer,
        B: usize,
        Lq: usize,
        Lk: usize,
        Hq: usize,
        Hkv: usize,
        D: usize,
        scale: f32,
        k_limit: usize,
        diag: *metal.Diag,
    ) !void {
        return self.sdpaBatchedImpl(q, k, v, o, B, Lq, Lk, Hq, Hkv, D, scale, k_limit, self.useActF16(), diag);
    }

    fn sdpaBatchedImpl(
        self: *Engine,
        q: metal.Buffer,
        k: metal.Buffer,
        v: metal.Buffer,
        o: metal.Buffer,
        B: usize,
        Lq: usize,
        Lk: usize,
        Hq: usize,
        Hkv: usize,
        D: usize,
        scale: f32,
        k_limit: usize,
        out_f16: bool,
        diag: *metal.Diag,
    ) !void {
        if (B * Lq == 0) return;
        if (self.dev.is_cpu) {
            std.debug.assert(!out_f16);
            const qs = q.slice(f32);
            const ks = k.slice(f32);
            const vs = v.slice(f32);
            const os = o.slice(f32);
            const k_end = if (k_limit > 0 and k_limit < Lk) k_limit else Lk;
            const gqa_ratio = Hq / Hkv;
            const Ctx = struct {
                qs: []const f32,
                ks: []const f32,
                vs: []const f32,
                os: []f32,
                B: usize,
                Lq: usize,
                Lk: usize,
                Hq: usize,
                Hkv: usize,
                D: usize,
                scale: f32,
                k_end: usize,
                gqa_ratio: usize,
            };
            const total_tasks = B * Hq * Lq;
            self.pool.parallelFor(total_tasks, 8, Ctx{
                .qs = qs,
                .ks = ks,
                .vs = vs,
                .os = os,
                .B = B,
                .Lq = Lq,
                .Lk = Lk,
                .Hq = Hq,
                .Hkv = Hkv,
                .D = D,
                .scale = scale,
                .k_end = k_end,
                .gqa_ratio = gqa_ratio,
            }, struct {
                fn run(c: Ctx, s: usize, e: usize) void {
                    var acc: [256]f32 = undefined;
                    for (s..e) |task| {
                        const q_idx = task % c.Lq;
                        const bh = task / c.Lq;
                        const hq = bh % c.Hq;
                        const b = bh / c.Hq;
                        const hkv = hq / c.gqa_ratio;

                        const q_off = ((b * c.Lq + q_idx) * c.Hq + hq) * c.D;
                        const q_row = c.qs[q_off .. q_off + c.D];
                        const o_row = c.os[q_off .. q_off + c.D];
                        @memset(acc[0..c.D], 0);

                        var m: f32 = -std.math.inf(f32);
                        var l: f32 = 0.0;

                        const kv_batch_base = b * c.Lk * c.Hkv * c.D + hkv * c.D;
                        const kv_stride = c.Hkv * c.D;

                        for (0..c.k_end) |ki| {
                            const k_off = kv_batch_base + ki * kv_stride;
                            const k_row = c.ks[k_off .. k_off + c.D];
                            var dot: f32 = 0;
                            for (0..c.D) |d| dot += q_row[d] * k_row[d];
                            dot *= c.scale;

                            const m_new = @max(m, dot);
                            const alpha = if (m == -std.math.inf(f32)) 0.0 else @exp(m - m_new);
                            const beta = @exp(dot - m_new);
                            l = l * alpha + beta;

                            const v_row = c.vs[k_off .. k_off + c.D];
                            for (0..c.D) |d| acc[d] = acc[d] * alpha + beta * v_row[d];
                            m = m_new;
                        }

                        const inv_l: f32 = if (l > 0.0) 1.0 / l else 0.0;
                        for (0..c.D) |d| o_row[d] = acc[d] * inv_l;
                    }
                }
            }.run);
            return;
        }
        const k_end = if (k_limit > 0 and k_limit < Lk) k_limit else Lk;
        const enc = try self.ensureEncoder(diag);
        // Strict upper-envelope dispatch measured on Apple M5 Ultra:
        // MPP BN=64 wins on longer keys (k_end > 32) for D=32 and D=64 (Hq <= 8);
        // MSL 3.1 BN=32 wins on short keys (k_end <= 32), D=16, Hq > 8 at D=64, and D=128.
        const use_mpp_sdpa = self.precision != .f32 and self.has_mpp_sdpa and self.has_mpp and
            k_end > 32 and (D == 32 or (D == 64 and Hq <= 8));
        const flash_pipe: ?metal.Pipeline = if (Lq >= 16 and k_end >= 16) switch (D) {
            16 => if (self.precision == .f32) self.p_sdpa_flash_f32_d16 else if (use_mpp_sdpa) (if (out_f16) self.p_mpp_sdpa_flash_f16_out16_d16 else self.p_mpp_sdpa_flash_f16_d16) else if (out_f16) self.p_sdpa_flash_f16_out16_d16 else self.p_sdpa_flash_f16_d16,
            32 => if (self.precision == .f32) self.p_sdpa_flash_f32_d32 else if (use_mpp_sdpa) (if (out_f16) self.p_mpp_sdpa_flash_f16_out16_d32 else self.p_mpp_sdpa_flash_f16_d32) else if (out_f16) self.p_sdpa_flash_f16_out16_d32 else self.p_sdpa_flash_f16_d32,
            64 => if (self.precision == .f32) self.p_sdpa_flash_f32_d64 else if (use_mpp_sdpa) (if (out_f16) self.p_mpp_sdpa_flash_f16_out16_d64 else self.p_mpp_sdpa_flash_f16_d64) else if (out_f16) self.p_sdpa_flash_f16_out16_d64 else self.p_sdpa_flash_f16_d64,
            128 => if (self.precision == .f32) self.p_sdpa_flash_f32_d128 else if (use_mpp_sdpa) (if (out_f16) self.p_mpp_sdpa_flash_f16_out16_d128 else self.p_mpp_sdpa_flash_f16_d128) else if (out_f16) self.p_sdpa_flash_f16_out16_d128 else self.p_sdpa_flash_f16_d128,
            else => null,
        } else null;
        if (flash_pipe) |fp| {
            enc.setPipeline(fp);
            enc.setBuffer(q, 0, 0);
            enc.setBuffer(k, 0, 1);
            enc.setBuffer(v, 0, 2);
            enc.setBuffer(o, 0, 3);
            enc.setValue(SdpaParams{
                .B = @intCast(B),
                .Lq = @intCast(Lq),
                .Lk = @intCast(Lk),
                .Hq = @intCast(Hq),
                .Hkv = @intCast(Hkv),
                .D = @intCast(D),
                .scale = scale,
                .k_limit = @intCast(k_limit),
            }, 4);
            enc.dispatchGroups(.{ .width = (Lq + 31) / 32, .height = Hq, .depth = B }, .{ .width = 128, .height = 1, .depth = 1 });
            try self.profileRecord(if (self.precision == .f32) .sdpa_flash_f32 else .sdpa_flash_f16, B, Lq, k_end, Hq * 1000 + D, diag);
            return;
        }
        enc.setPipeline(if (out_f16) self.p_sdpa_f16out else self.p_sdpa);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(k, 0, 1);
        enc.setBuffer(v, 0, 2);
        enc.setBuffer(o, 0, 3);
        enc.setValue(SdpaParams{
            .B = @intCast(B),
            .Lq = @intCast(Lq),
            .Lk = @intCast(Lk),
            .Hq = @intCast(Hq),
            .Hkv = @intCast(Hkv),
            .D = @intCast(D),
            .scale = scale,
            .k_limit = @intCast(k_limit),
        }, 4);
        enc.dispatchGroups(.{ .width = Lq, .height = Hq, .depth = B }, .{ .width = 32, .height = 1, .depth = 1 });
        try self.profileRecord(.sdpa_batched, B, Lq, k_end, Hq * 1000 + D, diag);
    }

    /// Zero-sync transpose [R, C, E] -> [C, R, E] (also works as [C, R, E] -> [R, C, E] by swapping R and C).
    pub fn transposeRce(self: *Engine, src: metal.Buffer, dst: metal.Buffer, R: usize, C: usize, E: usize, diag: *metal.Diag) !void {
        const total = R * C * E;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const s = src.slice(f32);
            const d = dst.slice(f32);
            const Ctx = struct { s: []const f32, d: []f32, R: usize, C: usize, E: usize };
            self.pool.parallelFor(C, 2, Ctx{ .s = s, .d = d, .R = R, .C = C, .E = E }, struct {
                fn run(ctx: Ctx, start: usize, end: usize) void {
                    for (start..end) |c| {
                        for (0..ctx.R) |r| {
                            @memcpy(
                                ctx.d[(c * ctx.R + r) * ctx.E .. (c * ctx.R + r + 1) * ctx.E],
                                ctx.s[(r * ctx.C + c) * ctx.E .. (r * ctx.C + c + 1) * ctx.E],
                            );
                        }
                    }
                }
            }.run);
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_transpose_rce);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(TransposeParams{ .R = @intCast(R), .C = @intCast(C), .E = @intCast(E) }, 2);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, R, C, E, 0, diag);
    }

    /// Zero-sync slice of leading `out_width` floats from each row of stride `in_stride`.
    pub fn sliceKvHeads(self: *Engine, src: metal.Buffer, dst: metal.Buffer, rows: usize, in_stride: usize, out_width: usize, diag: *metal.Diag) !void {
        const total = rows * out_width;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const s = src.slice(f32);
            const d = dst.slice(f32);
            for (0..rows) |r| {
                @memcpy(d[r * out_width .. (r + 1) * out_width], s[r * in_stride .. r * in_stride + out_width]);
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_slice_kv_heads);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(SliceHeadsParams{ .rows = @intCast(rows), .in_stride = @intCast(in_stride), .out_width = @intCast(out_width) }, 2);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, rows, in_stride, out_width, 1, diag);
    }

    pub fn copyF32(self: *Engine, src: metal.Buffer, dst: metal.Buffer, n: usize, diag: *metal.Diag) !void {
        if (n == 0 or src.same(dst)) return;
        if (self.dev.is_cpu) {
            @memcpy(dst.slice(f32)[0..n], src.slice(f32)[0..n]);
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_copy_f32);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(ElemParams{ .n = @intCast(n), .alpha = 0 }, 2);
        enc.dispatchThreads(.{ .width = n }, .{ .width = 256 });
        try self.profileRecord(.layout, n, 0, 0, 2, diag);
    }

    pub fn broadcastRows(self: *Engine, src: metal.Buffer, dst: metal.Buffer, B: usize, M: usize, D: usize, diag: *metal.Diag) !void {
        const total = B * M * D;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const s = src.slice(f32)[0 .. M * D];
            const d = dst.slice(f32);
            for (0..B) |b| @memcpy(d[b * M * D .. (b + 1) * M * D], s);
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_broadcast_rows);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(BroadcastParams{ .B = @intCast(B), .M = @intCast(M), .D = @intCast(D) }, 2);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, B, M, D, 3, diag);
    }

    pub fn slice3dPrefix(self: *Engine, src: metal.Buffer, dst: metal.Buffer, B: usize, L_src: usize, L_dst: usize, D: usize, diag: *metal.Diag) !void {
        const total = B * L_dst * D;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const s = src.slice(f32);
            const d = dst.slice(f32);
            for (0..B) |b| {
                @memcpy(d[b * L_dst * D .. (b + 1) * L_dst * D], s[b * L_src * D .. b * L_src * D + L_dst * D]);
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_slice_3d_prefix);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(Slice3dParams{ .B = @intCast(B), .L_src = @intCast(L_src), .L_dst = @intCast(L_dst), .D = @intCast(D) }, 2);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, B, L_src, L_dst, D, diag);
    }

    pub fn concat3dTokens(self: *Engine, a: metal.Buffer, b: metal.Buffer, dst: metal.Buffer, B: usize, La: usize, Lb: usize, D: usize, diag: *metal.Diag) !void {
        const Lab = La + Lb;
        const total = B * Lab * D;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const sa = a.slice(f32);
            const sb = b.slice(f32);
            const d = dst.slice(f32);
            for (0..B) |bi| {
                @memcpy(d[bi * Lab * D .. bi * Lab * D + La * D], sa[bi * La * D .. (bi + 1) * La * D]);
                @memcpy(d[bi * Lab * D + La * D .. (bi + 1) * Lab * D], sb[bi * Lb * D .. (bi + 1) * Lb * D]);
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_concat_3d_tokens);
        enc.setBuffer(a, 0, 0);
        enc.setBuffer(b, 0, 1);
        enc.setBuffer(dst, 0, 2);
        enc.setValue(Concat3dParams{ .B = @intCast(B), .La = @intCast(La), .Lb = @intCast(Lb), .D = @intCast(D) }, 3);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, B, La, Lb, D, diag);
    }

    pub fn concat3dTokensAct(self: *Engine, a: metal.Buffer, b: metal.Buffer, dst: metal.Buffer, B: usize, La: usize, Lb: usize, D: usize, diag: *metal.Diag) !void {
        if (!self.useActF16()) return self.concat3dTokens(a, b, dst, B, La, Lb, D, diag);
        const Lab = La + Lb;
        const total = B * Lab * D;
        if (total == 0) return;
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_concat_3d_tokens_f16);
        enc.setBuffer(a, 0, 0);
        enc.setBuffer(b, 0, 1);
        enc.setBuffer(dst, 0, 2);
        enc.setValue(Concat3dParams{ .B = @intCast(B), .La = @intCast(La), .Lb = @intCast(Lb), .D = @intCast(D) }, 3);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, B, La, Lb, D, diag);
    }

    pub fn slice3dPrefixAct(self: *Engine, src: metal.Buffer, dst: metal.Buffer, B: usize, L_src: usize, L_dst: usize, D: usize, diag: *metal.Diag) !void {
        if (!self.useActF16()) return self.slice3dPrefix(src, dst, B, L_src, L_dst, D, diag);
        const total = B * L_dst * D;
        if (total == 0) return;
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_slice_3d_prefix_f16);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(Slice3dParams{ .B = @intCast(B), .L_src = @intCast(L_src), .L_dst = @intCast(L_dst), .D = @intCast(D) }, 2);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, B, L_src, L_dst, D, diag);
    }

    pub fn addColYEmb(self: *Engine, col_emb: metal.Buffer, y_emb: metal.Buffer, G: usize, T: usize, n_train: usize, E: usize, diag: *metal.Diag) !void {
        const total = G * n_train * E;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const ce = col_emb.slice(f32);
            const ye = y_emb.slice(f32);
            for (0..G) |g| {
                for (0..n_train) |r| {
                    const off = (g * T + r) * E;
                    const yoff = r * E;
                    for (0..E) |e| ce[off + e] += ye[yoff + e];
                }
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_add_col_y_emb);
        enc.setBuffer(col_emb, 0, 0);
        enc.setBuffer(y_emb, 0, 1);
        enc.setValue(AddColYParams{ .G = @intCast(G), .T = @intCast(T), .n_train = @intCast(n_train), .E = @intCast(E) }, 2);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, G, T, n_train, E, diag);
    }

    pub fn colToRowCls(self: *Engine, col_emb: metal.Buffer, cls_tokens: metal.Buffer, row_in: metal.Buffer, G: usize, T: usize, n_cls: usize, E: usize, diag: *metal.Diag) !void {
        const L_row = n_cls + G;
        const total = T * L_row * E;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const ce = col_emb.slice(f32);
            const cls = cls_tokens.slice(f32);
            const rd = row_in.slice(f32);
            for (0..T) |r| {
                const rbase = r * L_row * E;
                @memcpy(rd[rbase .. rbase + n_cls * E], cls[0 .. n_cls * E]);
                for (0..G) |g| {
                    const src_off = (g * T + r) * E;
                    const dst_off = rbase + (n_cls + g) * E;
                    @memcpy(rd[dst_off .. dst_off + E], ce[src_off .. src_off + E]);
                }
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_col_to_row_cls);
        enc.setBuffer(col_emb, 0, 0);
        enc.setBuffer(cls_tokens, 0, 1);
        enc.setBuffer(row_in, 0, 2);
        enc.setValue(ColToRowParams{ .G = @intCast(G), .T = @intCast(T), .n_cls = @intCast(n_cls), .E = @intCast(E) }, 3);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, G, T, n_cls, E, diag);
    }

    pub fn assembleTabPfnV26(
        self: *Engine,
        thinking: metal.Buffer,
        feat_emb: metal.Buffer,
        col_pos: metal.Buffer,
        y_emb: metal.Buffer,
        x_rce: metal.Buffer,
        T_think: usize,
        Ri: usize,
        G: usize,
        E: usize,
        diag: *metal.Diag,
    ) !void {
        const C_tot = G + 1;
        const R = T_think + Ri;
        const total = R * C_tot * E;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const th = thinking.slice(f32);
            const fe = feat_emb.slice(f32);
            const cp = col_pos.slice(f32);
            const ye = y_emb.slice(f32);
            const dst = x_rce.slice(f32);
            for (0..T_think) |t| {
                const tr_vec = th[t * E .. (t + 1) * E];
                for (0..C_tot) |c| {
                    @memcpy(dst[(t * C_tot + c) * E .. (t * C_tot + c + 1) * E], tr_vec);
                }
            }
            for (0..Ri) |r| {
                const dst_r = T_think + r;
                for (0..G) |g| {
                    const out_s = dst[(dst_r * C_tot + g) * E .. (dst_r * C_tot + g + 1) * E];
                    const in_s = fe[(r * G + g) * E .. (r * G + g + 1) * E];
                    const cp_s = cp[g * E .. (g + 1) * E];
                    for (0..E) |e| out_s[e] = in_s[e] + cp_s[e];
                }
                @memcpy(dst[(dst_r * C_tot + G) * E .. (dst_r * C_tot + G + 1) * E], ye[r * E .. (r + 1) * E]);
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_assemble_tabpfn_v26);
        enc.setBuffer(thinking, 0, 0);
        enc.setBuffer(feat_emb, 0, 1);
        enc.setBuffer(col_pos, 0, 2);
        enc.setBuffer(y_emb, 0, 3);
        enc.setBuffer(x_rce, 0, 4);
        enc.setValue(TabPfnV26AssembleParams{ .T_think = @intCast(T_think), .Ri = @intCast(Ri), .G = @intCast(G), .E = @intCast(E) }, 5);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, T_think, Ri, G, E, diag);
    }

    pub fn extractColSlice(
        self: *Engine,
        src: metal.Buffer,
        dst: metal.Buffer,
        r_off: usize,
        n_rows: usize,
        C_tot: usize,
        col_idx: usize,
        E: usize,
        diag: *metal.Diag,
    ) !void {
        const total = n_rows * E;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const s = src.slice(f32);
            const d = dst.slice(f32);
            for (0..n_rows) |r| {
                const ri = r_off + r;
                @memcpy(d[r * E .. (r + 1) * E], s[(ri * C_tot + col_idx) * E .. (ri * C_tot + col_idx + 1) * E]);
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_extract_col_slice);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(ExtractColParams{ .r_off = @intCast(r_off), .n_rows = @intCast(n_rows), .C_tot = @intCast(C_tot), .col_idx = @intCast(col_idx), .E = @intCast(E) }, 2);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, r_off, n_rows, C_tot, E, diag);
    }

    pub fn split3dTokens(self: *Engine, src: metal.Buffer, a: metal.Buffer, b: metal.Buffer, B: usize, La: usize, Lb: usize, D: usize, diag: *metal.Diag) !void {
        const Lab = La + Lb;
        const total = B * Lab * D;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const s = src.slice(f32);
            const da = a.slice(f32);
            const db = b.slice(f32);
            for (0..B) |bi| {
                @memcpy(da[bi * La * D .. (bi + 1) * La * D], s[bi * Lab * D .. bi * Lab * D + La * D]);
                @memcpy(db[bi * Lb * D .. (bi + 1) * Lb * D], s[bi * Lab * D + La * D .. (bi + 1) * Lab * D]);
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_split_3d_tokens);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(a, 0, 1);
        enc.setBuffer(b, 0, 2);
        enc.setValue(Concat3dParams{ .B = @intCast(B), .La = @intCast(La), .Lb = @intCast(Lb), .D = @intCast(D) }, 3);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, B, La, Lb, D, diag);
    }

    pub fn extractKumoCol(self: *Engine, buf: metal.Buffer, col: metal.Buffer, kv_tr: metal.Buffer, R: usize, C: usize, K: usize, n_train: usize, D: usize, diag: *metal.Diag) !void {
        const total = C * R * D;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const bs = buf.slice(f32);
            const cs = col.slice(f32);
            const ts = kv_tr.slice(f32);
            const KC = K + C;
            for (0..C) |c| {
                for (0..R) |r| {
                    const src_off = (r * KC + K + c) * D;
                    const dst_off = (c * R + r) * D;
                    @memcpy(cs[dst_off .. dst_off + D], bs[src_off .. src_off + D]);
                    if (r < n_train) {
                        @memcpy(ts[(c * n_train + r) * D .. (c * n_train + r + 1) * D], bs[src_off .. src_off + D]);
                    }
                }
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_extract_kumo_col);
        enc.setBuffer(buf, 0, 0);
        enc.setBuffer(col, 0, 1);
        enc.setBuffer(kv_tr, 0, 2);
        enc.setValue(KumoColParams{ .R = @intCast(R), .C = @intCast(C), .K = @intCast(K), .n_train = @intCast(n_train), .D = @intCast(D) }, 3);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, R, C, K, D, diag);
    }

    pub fn scatterKumoCol(self: *Engine, col: metal.Buffer, buf: metal.Buffer, R: usize, C: usize, K: usize, D: usize, diag: *metal.Diag) !void {
        const total = C * R * D;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const bs = buf.slice(f32);
            const cs = col.slice(f32);
            const KC = K + C;
            for (0..C) |c| {
                for (0..R) |r| {
                    const src_off = (c * R + r) * D;
                    const dst_off = (r * KC + K + c) * D;
                    @memcpy(bs[dst_off .. dst_off + D], cs[src_off .. src_off + D]);
                }
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_scatter_kumo_col);
        enc.setBuffer(col, 0, 0);
        enc.setBuffer(buf, 0, 1);
        enc.setValue(KumoColParams{ .R = @intCast(R), .C = @intCast(C), .K = @intCast(K), .n_train = 0, .D = @intCast(D) }, 2);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.layout, R, C, K, D, diag);
    }

    pub fn causiloEmbPost(
        self: *Engine,
        feat: metal.Buffer,
        nan_mask: metal.Buffer,
        missing_emb: metal.Buffer,
        y_emb: metal.Buffer,
        R: usize,
        C: usize,
        W: usize,
        n_train: usize,
        diag: *metal.Diag,
    ) !void {
        const total = R * C * W;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const f = feat.slice(f32);
            const nm = nan_mask.slice(f32);
            const me = missing_emb.slice(f32);
            const ye = y_emb.slice(f32);
            for (0..R) |r| {
                const is_tr = r < n_train;
                for (0..C) |c| {
                    const rc = r * C + c;
                    const is_nan = nm[rc] != 0.0;
                    const off = rc * W;
                    for (0..W) |d| {
                        var v = f[off + d];
                        if (is_nan) v += me[d];
                        if (is_tr) v += ye[r * W + d];
                        f[off + d] = v;
                    }
                }
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_causilo_emb_post);
        enc.setBuffer(feat, 0, 0);
        enc.setBuffer(nan_mask, 0, 1);
        enc.setBuffer(missing_emb, 0, 2);
        enc.setBuffer(y_emb, 0, 3);
        enc.setValue(CausiloEmbPostParams{
            .R = @intCast(R),
            .C = @intCast(C),
            .W = @intCast(W),
            .n_train = @intCast(n_train),
        }, 4);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.other, R, C, W, n_train, diag);
    }

    pub fn splitQkv(self: *Engine, qkv: metal.Buffer, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, M: usize, D: usize, diag: *metal.Diag) !void {
        const total = M * D;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const s = qkv.slice(f32);
            const qd = q.slice(f32);
            const kd = k.slice(f32);
            const vd = v.slice(f32);
            for (0..M) |r| {
                const base = r * 3 * D;
                @memcpy(qd[r * D .. (r + 1) * D], s[base .. base + D]);
                @memcpy(kd[r * D .. (r + 1) * D], s[base + D .. base + 2 * D]);
                @memcpy(vd[r * D .. (r + 1) * D], s[base + 2 * D .. base + 3 * D]);
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_split_qkv);
        enc.setBuffer(qkv, 0, 0);
        enc.setBuffer(q, 0, 1);
        enc.setBuffer(k, 0, 2);
        enc.setBuffer(v, 0, 3);
        enc.setValue(SplitQkvParams{ .M = @intCast(M), .D = @intCast(D) }, 4);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.split_qkv, M, D, 0, 0, diag);
    }

    const QkPostParams = extern struct {
        B: u32,
        L: u32,
        H: u32,
        D: u32,
        rope_base: f32,
        eps: f32,
        log_k: f32,
        flags: u32,
    };

    pub fn splitKvRopeRmsNorm(
        self: *Engine,
        kv_in: metal.Buffer,
        k_out: metal.Buffer,
        v_out: metal.Buffer,
        B: usize,
        L: usize,
        H: usize,
        D: usize,
        use_rope: bool,
        rope_base: f32,
        has_norm: bool,
        eps: f32,
        clamp_eps: bool,
        diag: *metal.Diag,
    ) !void {
        const BL = B * L;
        if (BL == 0) return;
        if (self.dev.is_cpu) {
            try self.splitKv(kv_in, k_out, v_out, BL, H * D, diag);
            if (use_rope) try self.rope1d(k_out, B, L, H, D, rope_base, false, diag);
            if (has_norm) try self.rmsNormClamp(k_out, null, k_out, BL * H, D, eps, clamp_eps, diag);
            return;
        }
        const enc = try self.ensureEncoder(diag);
        const flags: u32 = (@as(u32, if (use_rope) 1 else 0)) |
            (@as(u32, if (has_norm) 2 else 0)) |
            (@as(u32, if (clamp_eps) 4 else 0));
        enc.setPipeline(self.p_split_kv_rope_rmsnorm);
        enc.setBuffer(kv_in, 0, 0);
        enc.setBuffer(k_out, 0, 1);
        enc.setBuffer(v_out, 0, 2);
        enc.setValue(QkPostParams{
            .B = @intCast(B),
            .L = @intCast(L),
            .H = @intCast(H),
            .D = @intCast(D),
            .rope_base = rope_base,
            .eps = eps,
            .log_k = 0.0,
            .flags = flags,
        }, 3);
        enc.dispatchGroups(.{ .width = H, .height = BL, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        try self.profileRecord(.split_kv, BL, H, D, flags, diag);
    }

    pub fn qRopeRmsNormScale(
        self: *Engine,
        q: metal.Buffer,
        head_scale: ?metal.Buffer,
        B: usize,
        L: usize,
        H: usize,
        D: usize,
        use_rope: bool,
        rope_base: f32,
        has_norm: bool,
        eps: f32,
        clamp_eps: bool,
        key_len_for_scale: usize,
        diag: *metal.Diag,
    ) !void {
        const BL = B * L;
        if (BL == 0) return;
        if (self.dev.is_cpu) {
            if (use_rope) try self.rope1d(q, B, L, H, D, rope_base, false, diag);
            if (has_norm) try self.rmsNormClamp(q, null, q, BL * H, D, eps, clamp_eps, diag);
            if (head_scale) |hs| try self.logScaleApply(q, hs, null, BL, H, D, key_len_for_scale, diag);
            return;
        }
        const enc = try self.ensureEncoder(diag);
        const log_k: f32 = if (head_scale != null) @log(@as(f32, @floatFromInt(@max(key_len_for_scale, 1)))) else 1.0;
        const flags: u32 = (@as(u32, if (use_rope) 1 else 0)) |
            (@as(u32, if (has_norm) 2 else 0)) |
            (@as(u32, if (clamp_eps) 4 else 0)) |
            (@as(u32, if (head_scale != null) 8 else 0));
        enc.setPipeline(self.p_q_rope_rmsnorm_scale);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(head_scale orelse self.dummy_buf, 0, 1);
        enc.setValue(QkPostParams{
            .B = @intCast(B),
            .L = @intCast(L),
            .H = @intCast(H),
            .D = @intCast(D),
            .rope_base = rope_base,
            .eps = eps,
            .log_k = log_k,
            .flags = flags,
        }, 2);
        enc.dispatchGroups(.{ .width = H, .height = BL, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        try self.profileRecord(.log_scale, BL, H, D, flags, diag);
    }

    pub fn splitKv(self: *Engine, kv: metal.Buffer, k: metal.Buffer, v: metal.Buffer, M: usize, D: usize, diag: *metal.Diag) !void {
        const total = M * D;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const s = kv.slice(f32);
            const kd = k.slice(f32);
            const vd = v.slice(f32);
            for (0..M) |r| {
                const base = r * 2 * D;
                @memcpy(kd[r * D .. (r + 1) * D], s[base .. base + D]);
                @memcpy(vd[r * D .. (r + 1) * D], s[base + D .. base + 2 * D]);
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_split_kv);
        enc.setBuffer(kv, 0, 0);
        enc.setBuffer(k, 0, 1);
        enc.setBuffer(v, 0, 2);
        enc.setValue(SplitQkvParams{ .M = @intCast(M), .D = @intCast(D) }, 3);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.split_kv, M, D, 0, 0, diag);
    }

    pub fn swigluSplitMulAct(self: *Engine, gv: metal.Buffer, out: metal.Buffer, rows: usize, d_ff: usize, diag: *metal.Diag) !void {
        const total = rows * d_ff;
        if (total == 0) return;
        if (self.dev.is_cpu) {
            const s = gv.slice(f32);
            const d = out.slice(f32);
            for (0..rows) |r| {
                const base = r * 2 * d_ff;
                for (0..d_ff) |j| {
                    const g = s[base + j];
                    const v = s[base + d_ff + j];
                    d[r * d_ff + j] = (g / (1.0 + @exp(-g))) * v;
                }
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(if (self.useActF16()) self.p_swiglu_split_mul_f16 else self.p_swiglu_split_mul_f32);
        enc.setBuffer(gv, 0, 0);
        enc.setBuffer(out, 0, 1);
        enc.setValue(SwigluSplitParams{ .rows = @intCast(rows), .d_ff = @intCast(d_ff) }, 2);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.swiglu_split, rows, d_ff, if (self.useActF16()) 16 else 32, 0, diag);
    }

    pub fn logScaleApply(self: *Engine, q: metal.Buffer, head_scale: metal.Buffer, q_mod: ?metal.Buffer, BL: usize, H: usize, D: usize, key_len: usize, diag: *metal.Diag) !void {
        const total = BL * H * D;
        if (total == 0) return;
        const log_k: f32 = @log(@as(f32, @floatFromInt(@max(key_len, 1))));
        if (self.dev.is_cpu) {
            const qs = q.slice(f32)[0..total];
            const hs = head_scale.slice(f32)[0..H];
            const qm = if (q_mod) |mb| mb.slice(f32)[0..total] else null;
            const hd = H * D;
            for (0..total) |i| {
                const h = (i % hd) / D;
                var s = hs[h] * log_k;
                if (qm) |m| s *= (1.0 + std.math.tanh(m[i]));
                qs[i] *= s;
            }
            return;
        }
        const enc = try self.ensureEncoder(diag);
        enc.setPipeline(self.p_log_scale_apply);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(head_scale, 0, 1);
        enc.setBuffer(q_mod orelse self.dummy_buf, 0, 2);
        enc.setValue(LogScaleParams{ .BL = @intCast(BL), .H = @intCast(H), .D = @intCast(D), .log_k = log_k, .has_gate = if (q_mod != null) 1 else 0 }, 3);
        enc.dispatchThreads(.{ .width = total }, .{ .width = 256 });
        try self.profileRecord(.log_scale, BL, H, D, key_len, diag);
    }

    // ------------------------------------------------------------------------
    // CPU GEMM (Accelerate AMX fast path + SIMD fallback)
    // ------------------------------------------------------------------------

    fn cpuGemm(self: *Engine, x: []const f32, w: Weight, bias: ?[]const f32, y: []f32, M: usize, N: usize, K: usize, accumulate: bool) void {
        if (w.dtype == .f32) {
            const ws = w.buf.slice(f32)[0 .. N * K];
            if (getAccelerateSgemm()) |sgemm| {
                sgemm(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_TRANS,
                    @intCast(M),
                    @intCast(N),
                    @intCast(K),
                    1.0,
                    x.ptr,
                    @intCast(K),
                    ws.ptr,
                    @intCast(K),
                    if (accumulate) 1.0 else 0.0,
                    y.ptr,
                    @intCast(N),
                );
                if (bias) |bs| {
                    for (0..M) |m| {
                        const row = y[m * N .. (m + 1) * N];
                        for (0..N) |n| row[n] += bs[n];
                    }
                }
                return;
            }
            const Ctx = struct { x: []const f32, w: []const f32, bias: ?[]const f32, y: []f32, N: usize, K: usize, acc: bool };
            self.pool.parallelFor(M, 4, Ctx{ .x = x, .w = ws, .bias = bias, .y = y, .N = N, .K = K, .acc = accumulate }, struct {
                fn run(c: Ctx, s: usize, e: usize) void {
                    for (s..e) |m| {
                        const xr = c.x[m * c.K .. (m + 1) * c.K];
                        const yr = c.y[m * c.N .. (m + 1) * c.N];
                        for (0..c.N) |n| {
                            const wr = c.w[n * c.K .. (n + 1) * c.K];
                            var acc: f32 = if (c.bias) |bs| bs[n] else 0.0;
                            for (0..c.K) |k| acc += xr[k] * wr[k];
                            yr[n] = if (c.acc) yr[n] + acc else acc;
                        }
                    }
                }
            }.run);
        } else {
            // BF16 or Q8 weights on CPU: dequantize to staging buffer and delegate to AMX or loop.
            if (self.pool.dequant_buf.len < N * K) {
                if (self.pool.dequant_buf.len > 0) std.heap.smp_allocator.free(self.pool.dequant_buf);
                self.pool.dequant_buf = std.heap.smp_allocator.alloc(f32, N * K) catch @panic("OOM dequant_buf");
            }
            const wf = self.pool.dequant_buf[0 .. N * K];
            if (w.dtype == .f16) {
                const wh = w.buf.slice(u16)[0 .. N * K];
                for (0..N * K) |i| wf[i] = st.f16ToF32(wh[i]);
            } else if (w.dtype == .bf16) {
                const wb = w.buf.slice(u16)[0 .. N * K];
                for (0..N * K) |i| wf[i] = st.bf16ToF32(wb[i]);
            } else {
                const wq = w.buf.slice(i8);
                const ws = w.scales.?.slice(f32);
                const ng = w.n_groups;
                const k_pad = ng * 32;
                for (0..N) |r| {
                    for (0..K) |k| {
                        wf[r * K + k] = @as(f32, @floatFromInt(wq[r * k_pad + k])) * ws[r * ng + (k >> 5)];
                    }
                }
            }
            if (getAccelerateSgemm()) |sgemm| {
                sgemm(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    CBLAS_TRANS,
                    @intCast(M),
                    @intCast(N),
                    @intCast(K),
                    1.0,
                    x.ptr,
                    @intCast(K),
                    wf.ptr,
                    @intCast(K),
                    if (accumulate) 1.0 else 0.0,
                    y.ptr,
                    @intCast(N),
                );
                if (bias) |bs| {
                    for (0..M) |m| {
                        const row = y[m * N .. (m + 1) * N];
                        for (0..N) |n| row[n] += bs[n];
                    }
                }
                return;
            }
            for (0..M) |m| {
                const xr = x[m * K .. (m + 1) * K];
                const yr = y[m * N .. (m + 1) * N];
                for (0..N) |n| {
                    const wr = wf[n * K .. (n + 1) * K];
                    var acc: f32 = if (bias) |bs| bs[n] else 0.0;
                    for (0..K) |k| acc += xr[k] * wr[k];
                    yr[n] = if (accumulate) yr[n] + acc else acc;
                }
            }
        }
    }
};

pub fn erfApprox(x: f32) f32 {
    const sign: f32 = if (x < 0.0) -1.0 else 1.0;
    const ax = @abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return sign * (1.0 - poly * @exp(-ax * ax));
}

pub inline fn geluScalar(x: f32) f32 {
    return 0.5 * x * (1.0 + erfApprox(x * 0.7071067811865475244));
}

// ============================================================================
// Unit Tests: Verify Metal & CUDA vs CPU Exact Parity
// ============================================================================

fn runGpuParityTest(mode: DeviceMode) !void {
    var diag: metal.Diag = .{};
    var cpu = try Engine.init(.cpu, 4, .f32, &diag);
    defer cpu.deinit();

    var gpu = Engine.init(mode, 4, .f32, &diag) catch |err| {
        if (err == error.MetalUnavailable or err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer gpu.deinit();

    // 1. GEMM (M=70, N=72, K=64)
    const M: usize = 70;
    const N: usize = 72;
    const K: usize = 64;
    const x_c = try cpu.allocF32(M * K, &diag);
    defer x_c.deinit();
    const w_c = try cpu.allocF32(N * K, &diag);
    defer w_c.deinit();
    const b_c = try cpu.allocF32(N, &diag);
    defer b_c.deinit();
    const y_c = try cpu.allocF32(M * N, &diag);
    defer y_c.deinit();

    const x_g = try gpu.allocF32(M * K, &diag);
    defer x_g.deinit();
    const w_g = try gpu.allocF32(N * K, &diag);
    defer w_g.deinit();
    const b_g = try gpu.allocF32(N, &diag);
    defer b_g.deinit();
    const y_g = try gpu.allocF32(M * N, &diag);
    defer y_g.deinit();

    var rng = std.Random.DefaultPrng.init(42);
    const rand = rng.random();
    for (0..M * K) |i| {
        const v = (rand.float(f32) - 0.5) * 2.0;
        x_c.slice(f32)[i] = v;
        x_g.slice(f32)[i] = v;
    }
    for (0..N * K) |i| {
        const v = (rand.float(f32) - 0.5) * 0.5;
        w_c.slice(f32)[i] = v;
        w_g.slice(f32)[i] = v;
    }
    for (0..N) |i| {
        const v = (rand.float(f32) - 0.5) * 0.2;
        b_c.slice(f32)[i] = v;
        b_g.slice(f32)[i] = v;
    }

    try cpu.gemm(x_c, .{ .buf = w_c, .dtype = .f32, .rows = N, .cols = K }, b_c, y_c, M, false, &diag);
    try gpu.gemm(x_g, .{ .buf = w_g, .dtype = .f32, .rows = N, .cols = K }, b_g, y_g, M, false, &diag);
    try gpu.sync(&diag);

    var max_err: f32 = 0;
    for (0..M * N) |i| {
        max_err = @max(max_err, @abs(y_c.slice(f32)[i] - y_g.slice(f32)[i]));
    }
    try std.testing.expect(max_err < 1e-4);

    // 2. LayerNorm + GELU
    try cpu.layerNorm(y_c, b_c, b_c, y_c, M, N, 1e-5, &diag);
    try cpu.geluInplace(y_c, M * N, &diag);
    try gpu.layerNorm(y_g, b_g, b_g, y_g, M, N, 1e-5, &diag);
    try gpu.geluInplace(y_g, M * N, &diag);
    try gpu.sync(&diag);

    max_err = 0;
    for (0..M * N) |i| {
        max_err = @max(max_err, @abs(y_c.slice(f32)[i] - y_g.slice(f32)[i]));
    }
    try std.testing.expect(max_err < 1e-4);

    // 3. RoPE + Batched GQA SDPA with k_limit
    const B: usize = 2;
    const Lq: usize = 9;
    const Lk: usize = 11;
    const Hq: usize = 8;
    const Hkv: usize = 2;
    const D: usize = 16;
    const q_c = try cpu.allocF32(B * Lq * Hq * D, &diag);
    defer q_c.deinit();
    const k_c = try cpu.allocF32(B * Lk * Hkv * D, &diag);
    defer k_c.deinit();
    const v_c = try cpu.allocF32(B * Lk * Hkv * D, &diag);
    defer v_c.deinit();
    const o_c = try cpu.allocF32(B * Lq * Hq * D, &diag);
    defer o_c.deinit();

    const q_g = try gpu.allocF32(B * Lq * Hq * D, &diag);
    defer q_g.deinit();
    const k_g = try gpu.allocF32(B * Lk * Hkv * D, &diag);
    defer k_g.deinit();
    const v_g = try gpu.allocF32(B * Lk * Hkv * D, &diag);
    defer v_g.deinit();
    const o_g = try gpu.allocF32(B * Lq * Hq * D, &diag);
    defer o_g.deinit();

    for (0..B * Lq * Hq * D) |i| {
        const v = (rand.float(f32) - 0.5) * 1.5;
        q_c.slice(f32)[i] = v;
        q_g.slice(f32)[i] = v;
    }
    for (0..B * Lk * Hkv * D) |i| {
        const vk = (rand.float(f32) - 0.5) * 1.5;
        const vv = (rand.float(f32) - 0.5) * 1.5;
        k_c.slice(f32)[i] = vk;
        k_g.slice(f32)[i] = vk;
        v_c.slice(f32)[i] = vv;
        v_g.slice(f32)[i] = vv;
    }

    try cpu.rope1d(q_c, B, Lq, Hq, D, 100000.0, false, &diag);
    try gpu.rope1d(q_g, B, Lq, Hq, D, 100000.0, false, &diag);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    try cpu.sdpaBatched(q_c, k_c, v_c, o_c, B, Lq, Lk, Hq, Hkv, D, scale, 7, &diag);
    try gpu.sdpaBatched(q_g, k_g, v_g, o_g, B, Lq, Lk, Hq, Hkv, D, scale, 7, &diag);
    try gpu.sync(&diag);

    max_err = 0;
    for (0..B * Lq * Hq * D) |i| {
        max_err = @max(max_err, @abs(o_c.slice(f32)[i] - o_g.slice(f32)[i]));
    }
    try std.testing.expect(max_err < 1e-4);

    // 4. Q8 quantized GEMM parity (GPU vs CPU vs FP32 reference)
    var cpu_q8 = try Engine.init(.cpu, 4, .q8, &diag);
    defer cpu_q8.deinit();
    var gpu_q8 = try Engine.init(mode, 4, .q8, &diag);
    defer gpu_q8.deinit();

    const wq_c = try cpu_q8.makeWeightFromF32(w_c.slice(f32)[0 .. N * K], N, K, &diag);
    defer wq_c.deinit();
    const wq_g = try gpu_q8.makeWeightFromF32(w_c.slice(f32)[0 .. N * K], N, K, &diag);
    defer wq_g.deinit();

    const yq_c = try cpu_q8.allocF32(M * N, &diag);
    defer yq_c.deinit();
    const yq_g = try gpu_q8.allocF32(M * N, &diag);
    defer yq_g.deinit();
    const xq_g = try gpu_q8.allocF32(M * K, &diag);
    defer xq_g.deinit();
    @memcpy(xq_g.slice(f32)[0 .. M * K], x_c.slice(f32)[0 .. M * K]);

    try cpu_q8.gemm(x_c, wq_c, null, yq_c, M, false, &diag);
    try gpu_q8.gemm(xq_g, wq_g, null, yq_g, M, false, &diag);
    try gpu_q8.sync(&diag);

    var q8_diff: f32 = 0;
    for (0..M * N) |i| q8_diff = @max(q8_diff, @abs(yq_c.slice(f32)[i] - yq_g.slice(f32)[i]));
    try std.testing.expect(q8_diff < 5e-2);

    // 5. transposeRce & sliceKvHeads parity (Metal vs CPU)
    const tr_c = try cpu.allocF32(4 * 5 * 8, &diag);
    defer tr_c.deinit();
    const tr_g = try gpu.allocF32(4 * 5 * 8, &diag);
    defer tr_g.deinit();
    try cpu.transposeRce(x_c, tr_c, 4, 5, 8, &diag);
    try gpu.transposeRce(x_g, tr_g, 4, 5, 8, &diag);
    try gpu.sync(&diag);
    for (0..4 * 5 * 8) |i| try std.testing.expectEqual(tr_c.slice(f32)[i], tr_g.slice(f32)[i]);

    // 6. swigluMul, rmsNormClamp, qassmaxApplyMode(2) parity
    const sw_c = try cpu.allocF32(M * K, &diag);
    defer sw_c.deinit();
    const sw_g = try gpu.allocF32(M * K, &diag);
    defer sw_g.deinit();
    try cpu.swigluMul(x_c, y_c, sw_c, M * K, &diag);
    try gpu.swigluMul(x_g, y_g, sw_g, M * K, &diag);
    try gpu.sync(&diag);
    var rel_num: f64 = 0;
    var rel_den: f64 = 0;
    for (0..M * K) |i| {
        const d: f64 = sw_c.slice(f32)[i] - sw_g.slice(f32)[i];
        rel_num += d * d;
        rel_den += @as(f64, sw_c.slice(f32)[i]) * sw_c.slice(f32)[i];
    }
    try std.testing.expect(@sqrt(rel_num / (rel_den + 1e-30)) < 1e-5);

    const rn_c = try cpu.allocF32(M * K, &diag);
    defer rn_c.deinit();
    const rn_g = try gpu.allocF32(M * K, &diag);
    defer rn_g.deinit();
    try cpu.rmsNormClamp(x_c, null, rn_c, M, K, 1.1920929e-7, true, &diag);
    try gpu.rmsNormClamp(x_g, null, rn_g, M, K, 1.1920929e-7, true, &diag);
    try gpu.sync(&diag);
    rel_num = 0;
    rel_den = 0;
    for (0..M * K) |i| {
        const d: f64 = rn_c.slice(f32)[i] - rn_g.slice(f32)[i];
        rel_num += d * d;
        rel_den += @as(f64, rn_c.slice(f32)[i]) * rn_c.slice(f32)[i];
    }
    try std.testing.expect(@sqrt(rel_num / (rel_den + 1e-30)) < 1e-5);

    // Bounded QASSMax mode 2
    const qm_c = try cpu.allocF32(2 * 4 * 8, &diag);
    defer qm_c.deinit();
    const qm_g = try gpu.allocF32(2 * 4 * 8, &diag);
    defer qm_g.deinit();
    const qb_c = try cpu.allocF32(4 * 8, &diag);
    defer qb_c.deinit();
    const qb_g = try gpu.allocF32(4 * 8, &diag);
    defer qb_g.deinit();
    const qin_c = try cpu.allocF32(2 * 4 * 8, &diag);
    defer qin_c.deinit();
    const qin_g = try gpu.allocF32(2 * 4 * 8, &diag);
    defer qin_g.deinit();
    for (0..2 * 4 * 8) |i| {
        const v = (rand.float(f32) - 0.5) * 3.0;
        const m = (rand.float(f32) - 0.5) * 4.0;
        qin_c.slice(f32)[i] = v;
        qin_g.slice(f32)[i] = v;
        qm_c.slice(f32)[i] = m;
        qm_g.slice(f32)[i] = m;
    }
    for (0..4 * 8) |i| {
        const b = 0.5 + rand.float(f32) * 2.0;
        qb_c.slice(f32)[i] = b;
        qb_g.slice(f32)[i] = b;
    }
    try cpu.qassmaxApplyMode(qin_c, qb_c, qm_c, 2, 4, 8, 2, &diag);
    try gpu.qassmaxApplyMode(qin_g, qb_g, qm_g, 2, 4, 8, 2, &diag);
    try gpu.sync(&diag);
    rel_num = 0;
    rel_den = 0;
    for (0..2 * 4 * 8) |i| {
        const d: f64 = qin_c.slice(f32)[i] - qin_g.slice(f32)[i];
        rel_num += d * d;
        rel_den += @as(f64, qin_c.slice(f32)[i]) * qin_c.slice(f32)[i];
    }
    try std.testing.expect(@sqrt(rel_num / (rel_den + 1e-30)) < 1e-5);

    // 7. FlashAttention-2 D=64 tiled SDPA parity (MHA & GQA, Lq=96, Lk=128, k_limit=100)
    const fB: usize = 2;
    const fLq: usize = 96;
    const fLk: usize = 128;
    const fHq: usize = 4;
    const fD: usize = 64;
    inline for ([_]usize{ 4, 2 }) |fHkv| {
        const fq_c = try cpu.allocF32(fB * fLq * fHq * fD, &diag);
        defer fq_c.deinit();
        const fk_c = try cpu.allocF32(fB * fLk * fHkv * fD, &diag);
        defer fk_c.deinit();
        const fv_c = try cpu.allocF32(fB * fLk * fHkv * fD, &diag);
        defer fv_c.deinit();
        const fo_c = try cpu.allocF32(fB * fLq * fHq * fD, &diag);
        defer fo_c.deinit();

        const fq_g = try gpu.allocF32(fB * fLq * fHq * fD, &diag);
        defer fq_g.deinit();
        const fk_g = try gpu.allocF32(fB * fLk * fHkv * fD, &diag);
        defer fk_g.deinit();
        const fv_g = try gpu.allocF32(fB * fLk * fHkv * fD, &diag);
        defer fv_g.deinit();
        const fo_g = try gpu.allocF32(fB * fLq * fHq * fD, &diag);
        defer fo_g.deinit();

        for (0..fB * fLq * fHq * fD) |i| {
            const v = (rand.float(f32) - 0.5) * 1.5;
            fq_c.slice(f32)[i] = v;
            fq_g.slice(f32)[i] = v;
        }
        for (0..fB * fLk * fHkv * fD) |i| {
            const vk = (rand.float(f32) - 0.5) * 1.5;
            const vv = (rand.float(f32) - 0.5) * 1.5;
            fk_c.slice(f32)[i] = vk;
            fk_g.slice(f32)[i] = vk;
            fv_c.slice(f32)[i] = vv;
            fv_g.slice(f32)[i] = vv;
        }
        const fscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(fD)));
        try cpu.sdpaBatched(fq_c, fk_c, fv_c, fo_c, fB, fLq, fLk, fHq, fHkv, fD, fscale, 100, &diag);
        try gpu.sdpaBatched(fq_g, fk_g, fv_g, fo_g, fB, fLq, fLk, fHq, fHkv, fD, fscale, 100, &diag);
        try gpu.sync(&diag);
        rel_num = 0;
        rel_den = 0;
        for (0..fB * fLq * fHq * fD) |i| {
            const d: f64 = fo_c.slice(f32)[i] - fo_g.slice(f32)[i];
            rel_num += d * d;
            rel_den += @as(f64, fo_c.slice(f32)[i]) * fo_c.slice(f32)[i];
        }
        try std.testing.expect(@sqrt(rel_num / (rel_den + 1e-30)) < 1e-5);
    }

    // 8. FP16 & BF16 GEMM & Generalized FlashAttention-2 (D=32, 64, 128; FP32 & FP16 MMA) + layout kernels
    var gpu_f16 = try Engine.init(mode, 4, .f16, &diag);
    defer gpu_f16.deinit();
    var cpu_f16 = try Engine.init(.cpu, 4, .f16, &diag);
    defer cpu_f16.deinit();

    // 8a. BF16 GEMM parity
    {
        var gpu_bf16 = try Engine.init(mode, 4, .bf16, &diag);
        defer gpu_bf16.deinit();
        var cpu_bf16 = try Engine.init(.cpu, 4, .bf16, &diag);
        defer cpu_bf16.deinit();

        const wbf_c = try cpu_bf16.makeWeightFromF32(w_c.slice(f32)[0 .. N * K], N, K, &diag);
        defer wbf_c.deinit();
        const wbf_g = try gpu_bf16.makeWeightFromF32(w_c.slice(f32)[0 .. N * K], N, K, &diag);
        defer wbf_g.deinit();
        const xbf_g = try gpu_bf16.allocF32(M * K, &diag);
        defer xbf_g.deinit();
        @memcpy(xbf_g.slice(f32)[0 .. M * K], x_c.slice(f32)[0 .. M * K]);
        const ybf_c = try cpu_bf16.allocF32(M * N, &diag);
        defer ybf_c.deinit();
        const ybf_g = try gpu_bf16.allocF32(M * N, &diag);
        defer ybf_g.deinit();
        try cpu_bf16.gemm(x_c, wbf_c, null, ybf_c, M, false, &diag);
        try gpu_bf16.gemm(xbf_g, wbf_g, null, ybf_g, M, false, &diag);
        try gpu_bf16.sync(&diag);
        var bf_num: f64 = 0;
        var bf_den: f64 = 0;
        for (0..M * N) |i| {
            const d: f64 = ybf_c.slice(f32)[i] - ybf_g.slice(f32)[i];
            bf_num += d * d;
            bf_den += @as(f64, ybf_c.slice(f32)[i]) * ybf_c.slice(f32)[i];
        }
        try std.testing.expect(@sqrt(bf_num / (bf_den + 1e-30)) < 1e-2);
    }

    const wf16_c = try cpu_f16.makeWeightFromF32(w_c.slice(f32)[0 .. N * K], N, K, &diag);
    defer wf16_c.deinit();
    const wf16_g = try gpu_f16.makeWeightFromF32(w_c.slice(f32)[0 .. N * K], N, K, &diag);
    defer wf16_g.deinit();
    const xf16_g = try gpu_f16.allocF32(M * K, &diag);
    defer xf16_g.deinit();
    @memcpy(xf16_g.slice(f32)[0 .. M * K], x_c.slice(f32)[0 .. M * K]);
    const yf16_c = try cpu_f16.allocF32(M * N, &diag);
    defer yf16_c.deinit();
    const yf16_g = try gpu_f16.allocF32(M * N, &diag);
    defer yf16_g.deinit();
    try cpu_f16.gemm(x_c, wf16_c, null, yf16_c, M, false, &diag);
    try gpu_f16.gemm(xf16_g, wf16_g, null, yf16_g, M, false, &diag);
    try gpu_f16.sync(&diag);
    rel_num = 0;
    rel_den = 0;
    for (0..M * N) |i| {
        const d: f64 = yf16_c.slice(f32)[i] - yf16_g.slice(f32)[i];
        rel_num += d * d;
        rel_den += @as(f64, yf16_c.slice(f32)[i]) * yf16_c.slice(f32)[i];
    }
    try std.testing.expect(@sqrt(rel_num / (rel_den + 1e-30)) < 5e-3);

    inline for ([_]usize{ 32, 64, 128 }) |d_head| {
        const sB: usize = 1;
        const sLq: usize = 40;
        const sLk: usize = 50;
        const sHq: usize = 4;
        const sHkv: usize = 2;
        const sq_c = try cpu.allocF32(sB * sLq * sHq * d_head, &diag);
        defer sq_c.deinit();
        const sk_c = try cpu.allocF32(sB * sLk * sHkv * d_head, &diag);
        defer sk_c.deinit();
        const sv_c = try cpu.allocF32(sB * sLk * sHkv * d_head, &diag);
        defer sv_c.deinit();
        const so_c = try cpu.allocF32(sB * sLq * sHq * d_head, &diag);
        defer so_c.deinit();
        const sq_g = try gpu.allocF32(sB * sLq * sHq * d_head, &diag);
        defer sq_g.deinit();
        const sk_g = try gpu.allocF32(sB * sLk * sHkv * d_head, &diag);
        defer sk_g.deinit();
        const sv_g = try gpu.allocF32(sB * sLk * sHkv * d_head, &diag);
        defer sv_g.deinit();
        const so_g = try gpu.allocF32(sB * sLq * sHq * d_head, &diag);
        defer so_g.deinit();
        const sq_h = try gpu_f16.allocF32(sB * sLq * sHq * d_head, &diag);
        defer sq_h.deinit();
        const sk_h = try gpu_f16.allocF32(sB * sLk * sHkv * d_head, &diag);
        defer sk_h.deinit();
        const sv_h = try gpu_f16.allocF32(sB * sLk * sHkv * d_head, &diag);
        defer sv_h.deinit();
        const so_h = try gpu_f16.allocF32(sB * sLq * sHq * d_head, &diag);
        defer so_h.deinit();

        for (0..sB * sLq * sHq * d_head) |i| {
            const v = (rand.float(f32) - 0.5) * 1.5;
            sq_c.slice(f32)[i] = v;
            sq_g.slice(f32)[i] = v;
            sq_h.slice(f32)[i] = v;
        }
        for (0..sB * sLk * sHkv * d_head) |i| {
            const vk = (rand.float(f32) - 0.5) * 1.5;
            const vv = (rand.float(f32) - 0.5) * 1.5;
            sk_c.slice(f32)[i] = vk;
            sk_g.slice(f32)[i] = vk;
            sk_h.slice(f32)[i] = vk;
            sv_c.slice(f32)[i] = vv;
            sv_g.slice(f32)[i] = vv;
            sv_h.slice(f32)[i] = vv;
        }
        const sc: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d_head)));
        try cpu.sdpaBatched(sq_c, sk_c, sv_c, so_c, sB, sLq, sLk, sHq, sHkv, d_head, sc, 42, &diag);
        try gpu.sdpaBatched(sq_g, sk_g, sv_g, so_g, sB, sLq, sLk, sHq, sHkv, d_head, sc, 42, &diag);
        try gpu_f16.sdpaBatched(sq_h, sk_h, sv_h, so_h, sB, sLq, sLk, sHq, sHkv, d_head, sc, 42, &diag);
        try gpu.sync(&diag);
        try gpu_f16.sync(&diag);

        rel_num = 0;
        rel_den = 0;
        var rel_h: f64 = 0;
        for (0..sB * sLq * sHq * d_head) |i| {
            const d32: f64 = so_c.slice(f32)[i] - so_g.slice(f32)[i];
            const d16: f64 = so_c.slice(f32)[i] - so_h.slice(f32)[i];
            rel_num += d32 * d32;
            rel_h += d16 * d16;
            rel_den += @as(f64, so_c.slice(f32)[i]) * so_c.slice(f32)[i];
        }
        try std.testing.expect(@sqrt(rel_num / (rel_den + 1e-30)) < 1e-5);
        try std.testing.expect(@sqrt(rel_h / (rel_den + 1e-30)) < 5e-3);
    }

    // 9. Zero-sync layout & logScaleApply parity (exact Metal vs CPU)
    const lB: usize = 3;
    const La: usize = 2;
    const Lb: usize = 5;
    const lD: usize = 8;
    const la_c = try cpu.allocF32(lB * La * lD, &diag);
    defer la_c.deinit();
    const lb_c = try cpu.allocF32(lB * Lb * lD, &diag);
    defer lb_c.deinit();
    const lc_c = try cpu.allocF32(lB * (La + Lb) * lD, &diag);
    defer lc_c.deinit();
    const la2_c = try cpu.allocF32(lB * La * lD, &diag);
    defer la2_c.deinit();
    const lb2_c = try cpu.allocF32(lB * Lb * lD, &diag);
    defer lb2_c.deinit();
    const la_g = try gpu.allocF32(lB * La * lD, &diag);
    defer la_g.deinit();
    const lb_g = try gpu.allocF32(lB * Lb * lD, &diag);
    defer lb_g.deinit();
    const lc_g = try gpu.allocF32(lB * (La + Lb) * lD, &diag);
    defer lc_g.deinit();
    const la2_g = try gpu.allocF32(lB * La * lD, &diag);
    defer la2_g.deinit();
    const lb2_g = try gpu.allocF32(lB * Lb * lD, &diag);
    defer lb2_g.deinit();
    for (0..lB * La * lD) |i| {
        const v = rand.float(f32);
        la_c.slice(f32)[i] = v;
        la_g.slice(f32)[i] = v;
    }
    for (0..lB * Lb * lD) |i| {
        const v = rand.float(f32);
        lb_c.slice(f32)[i] = v;
        lb_g.slice(f32)[i] = v;
    }
    try cpu.concat3dTokens(la_c, lb_c, lc_c, lB, La, Lb, lD, &diag);
    try gpu.concat3dTokens(la_g, lb_g, lc_g, lB, La, Lb, lD, &diag);
    try cpu.split3dTokens(lc_c, la2_c, lb2_c, lB, La, Lb, lD, &diag);
    try gpu.split3dTokens(lc_g, la2_g, lb2_g, lB, La, Lb, lD, &diag);
    try gpu.sync(&diag);
    for (0..lB * La * lD) |i| try std.testing.expectEqual(la2_c.slice(f32)[i], la2_g.slice(f32)[i]);
    for (0..lB * Lb * lD) |i| try std.testing.expectEqual(lb2_c.slice(f32)[i], lb2_g.slice(f32)[i]);

    const hs_c = try cpu.allocF32(4, &diag);
    defer hs_c.deinit();
    const hs_g = try gpu.allocF32(4, &diag);
    defer hs_g.deinit();
    for (0..4) |i| {
        const v = 0.2 + rand.float(f32);
        hs_c.slice(f32)[i] = v;
        hs_g.slice(f32)[i] = v;
    }
    try cpu.logScaleApply(qin_c, hs_c, qm_c, 2, 4, 8, 17, &diag);
    try gpu.logScaleApply(qin_g, hs_g, qm_g, 2, 4, 8, 17, &diag);
    try gpu.sync(&diag);
    for (0..2 * 4 * 8) |i| try std.testing.expect(@abs(qin_c.slice(f32)[i] - qin_g.slice(f32)[i]) < 1e-5);

    // 10. Fused linearGelu (non-multiple-of-64 M/N, FP32 & FP16) and causiloEmbPost parity
    const gM: usize = 37;
    const gN: usize = 53;
    const gK: usize = 32;
    const gx_data = try std.testing.allocator.alloc(f32, gM * gK);
    defer std.testing.allocator.free(gx_data);
    const gw_data = try std.testing.allocator.alloc(f32, gN * gK);
    defer std.testing.allocator.free(gw_data);
    const gb_data = try std.testing.allocator.alloc(f32, gN);
    defer std.testing.allocator.free(gb_data);
    for (gx_data) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
    for (gw_data) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
    for (gb_data) |*v| v.* = (rand.float(f32) - 0.5) * 0.3;

    const gx_c = try cpu.allocF32(gM * gK, &diag);
    defer gx_c.deinit();
    const gx_g = try gpu.allocF32(gM * gK, &diag);
    defer gx_g.deinit();
    const gx_h = try gpu_f16.allocF32(gM * gK, &diag);
    defer gx_h.deinit();
    @memcpy(gx_c.slice(f32)[0 .. gM * gK], gx_data);
    @memcpy(gx_g.slice(f32)[0 .. gM * gK], gx_data);
    @memcpy(gx_h.slice(f32)[0 .. gM * gK], gx_data);

    const gy_c = try cpu.allocF32(gM * gN, &diag);
    defer gy_c.deinit();
    const gy_g = try gpu.allocF32(gM * gN, &diag);
    defer gy_g.deinit();
    const gy_h = try gpu_f16.allocF32(gM * gN, &diag);
    defer gy_h.deinit();

    const gwc = try cpu.makeWeightFromF32(gw_data, gN, gK, &diag);
    defer gwc.deinit();
    const gwg = try gpu.makeWeightFromF32(gw_data, gN, gK, &diag);
    defer gwg.deinit();
    const gwh = try gpu_f16.makeWeightFromF32(gw_data, gN, gK, &diag);
    defer gwh.deinit();

    const gbc = try cpu.allocF32(gN, &diag);
    defer gbc.deinit();
    const gbg = try gpu.allocF32(gN, &diag);
    defer gbg.deinit();
    const gbh = try gpu_f16.allocF32(gN, &diag);
    defer gbh.deinit();
    @memcpy(gbc.slice(f32)[0..gN], gb_data);
    @memcpy(gbg.slice(f32)[0..gN], gb_data);
    @memcpy(gbh.slice(f32)[0..gN], gb_data);

    try cpu.linearGelu(gx_c, .{ .w = gwc, .b = gbc }, gy_c, gM, &diag);
    try gpu.linearGelu(gx_g, .{ .w = gwg, .b = gbg }, gy_g, gM, &diag);
    try gpu_f16.linearGelu(gx_h, .{ .w = gwh, .b = gbh }, gy_h, gM, &diag);
    try gpu.sync(&diag);
    try gpu_f16.sync(&diag);

    var num32: f64 = 0;
    var num16: f64 = 0;
    var den: f64 = 0;
    for (0..gM * gN) |i| {
        const ref: f64 = gy_c.slice(f32)[i];
        const d32 = ref - @as(f64, gy_g.slice(f32)[i]);
        const d16 = ref - @as(f64, gy_h.slice(f32)[i]);
        num32 += d32 * d32;
        num16 += d16 * d16;
        den += ref * ref;
    }
    try std.testing.expect(@sqrt(num32 / (den + 1e-30)) < 1e-5);
    try std.testing.expect(@sqrt(num16 / (den + 1e-30)) < 5e-3);

    const eR: usize = 7;
    const eC: usize = 5;
    const eW: usize = 16;
    const eNtr: usize = 4;
    const ef_c = try cpu.allocF32(eR * eC * eW, &diag);
    defer ef_c.deinit();
    const ef_g = try gpu.allocF32(eR * eC * eW, &diag);
    defer ef_g.deinit();
    const enm_c = try cpu.allocF32(eR * eC, &diag);
    defer enm_c.deinit();
    const enm_g = try gpu.allocF32(eR * eC, &diag);
    defer enm_g.deinit();
    const eme_c = try cpu.allocF32(eW, &diag);
    defer eme_c.deinit();
    const eme_g = try gpu.allocF32(eW, &diag);
    defer eme_g.deinit();
    const eye_c = try cpu.allocF32(eNtr * eW, &diag);
    defer eye_c.deinit();
    const eye_g = try gpu.allocF32(eNtr * eW, &diag);
    defer eye_g.deinit();
    for (0..eR * eC * eW) |i| {
        const v = rand.float(f32) - 0.5;
        ef_c.slice(f32)[i] = v;
        ef_g.slice(f32)[i] = v;
    }
    for (0..eR * eC) |i| {
        const v: f32 = if (i % 3 == 0) 1.0 else 0.0;
        enm_c.slice(f32)[i] = v;
        enm_g.slice(f32)[i] = v;
    }
    for (0..eW) |i| {
        const v = rand.float(f32);
        eme_c.slice(f32)[i] = v;
        eme_g.slice(f32)[i] = v;
    }
    for (0..eNtr * eW) |i| {
        const v = rand.float(f32) - 0.5;
        eye_c.slice(f32)[i] = v;
        eye_g.slice(f32)[i] = v;
    }
    try cpu.causiloEmbPost(ef_c, enm_c, eme_c, eye_c, eR, eC, eW, eNtr, &diag);
    try gpu.causiloEmbPost(ef_g, enm_g, eme_g, eye_g, eR, eC, eW, eNtr, &diag);
    try gpu.sync(&diag);
    for (0..eR * eC * eW) |i| try std.testing.expect(@abs(ef_c.slice(f32)[i] - ef_g.slice(f32)[i]) < 1e-6);

    // 11. Warp norms (dim=32, 192, 256), fused Add+Norm, FP16 AMP FFN, splitQkv/splitKv, swigluSplitMulAct
    inline for ([_]usize{ 32, 192, 256 }) |nd| {
        const nr: usize = 5;
        const nx_c = try cpu.allocF32(nr * nd, &diag);
        defer nx_c.deinit();
        const nx_g = try gpu.allocF32(nr * nd, &diag);
        defer nx_g.deinit();
        const nd_c = try cpu.allocF32(nr * nd, &diag);
        defer nd_c.deinit();
        const nd_g = try gpu.allocF32(nr * nd, &diag);
        defer nd_g.deinit();
        const nw_c = try cpu.allocF32(nd, &diag);
        defer nw_c.deinit();
        const nw_g = try gpu.allocF32(nd, &diag);
        defer nw_g.deinit();
        const nb_c = try cpu.allocF32(nd, &diag);
        defer nb_c.deinit();
        const nb_g = try gpu.allocF32(nd, &diag);
        defer nb_g.deinit();
        const ny_c = try cpu.allocF32(nr * nd, &diag);
        defer ny_c.deinit();
        const ny_g = try gpu.allocF32(nr * nd, &diag);
        defer ny_g.deinit();
        for (0..nr * nd) |i| {
            const v = (rand.float(f32) - 0.5) * 2.0;
            const d = (rand.float(f32) - 0.5) * 0.5;
            nx_c.slice(f32)[i] = v;
            nx_g.slice(f32)[i] = v;
            nd_c.slice(f32)[i] = d;
            nd_g.slice(f32)[i] = d;
        }
        for (0..nd) |i| {
            const wv = 0.5 + rand.float(f32);
            const bv = (rand.float(f32) - 0.5) * 0.2;
            nw_c.slice(f32)[i] = wv;
            nw_g.slice(f32)[i] = wv;
            nb_c.slice(f32)[i] = bv;
            nb_g.slice(f32)[i] = bv;
        }
        try cpu.addRmsNormAct(nx_c, nd_c, nw_c, ny_c, nr, nd, 1e-5, &diag);
        try gpu.addRmsNormAct(nx_g, nd_g, nw_g, ny_g, nr, nd, 1e-5, &diag);
        try gpu.sync(&diag);
        for (0..nr * nd) |i| try std.testing.expect(@abs(ny_c.slice(f32)[i] - ny_g.slice(f32)[i]) < 1e-5);
        for (0..nr * nd) |i| try std.testing.expect(@abs(nx_c.slice(f32)[i] - nx_g.slice(f32)[i]) < 1e-5);

        try cpu.addLayerNormAct(nx_c, nd_c, nw_c, nb_c, ny_c, nr, nd, 1e-5, &diag);
        try gpu.addLayerNormAct(nx_g, nd_g, nw_g, nb_g, ny_g, nr, nd, 1e-5, &diag);
        try gpu.sync(&diag);
        for (0..nr * nd) |i| try std.testing.expect(@abs(ny_c.slice(f32)[i] - ny_g.slice(f32)[i]) < 1e-5);
    }

    // FP16 AMP FFN: addRmsNormAct -> linearActInOutGelu -> linearActIn (accum)
    const aM: usize = 33;
    const aD: usize = 64;
    const aF: usize = 128;
    const ax_c = try cpu.allocF32(aM * aD, &diag);
    defer ax_c.deinit();
    const ax_h = try gpu_f16.allocF32(aM * aD, &diag);
    defer ax_h.deinit();
    const ad_c = try cpu.allocF32(aM * aD, &diag);
    defer ad_c.deinit();
    const ad_h = try gpu_f16.allocF32(aM * aD, &diag);
    defer ad_h.deinit();
    const aw1 = try std.testing.allocator.alloc(f32, aF * aD);
    defer std.testing.allocator.free(aw1);
    const aw2 = try std.testing.allocator.alloc(f32, aD * aF);
    defer std.testing.allocator.free(aw2);
    for (0..aM * aD) |i| {
        const v = (rand.float(f32) - 0.5) * 1.5;
        const d = (rand.float(f32) - 0.5) * 0.5;
        ax_c.slice(f32)[i] = v;
        ax_h.slice(f32)[i] = v;
        ad_c.slice(f32)[i] = d;
        ad_h.slice(f32)[i] = d;
    }
    for (aw1) |*v| v.* = (rand.float(f32) - 0.5) * 0.3;
    for (aw2) |*v| v.* = (rand.float(f32) - 0.5) * 0.3;
    const lw1_c = try cpu.makeWeightFromF32(aw1, aF, aD, &diag);
    defer lw1_c.deinit();
    const lw1_h = try gpu_f16.makeWeightFromF32(aw1, aF, aD, &diag);
    defer lw1_h.deinit();
    const lw2_c = try cpu.makeWeightFromF32(aw2, aD, aF, &diag);
    defer lw2_c.deinit();
    const lw2_h = try gpu_f16.makeWeightFromF32(aw2, aD, aF, &diag);
    defer lw2_h.deinit();
    const an_c = try cpu.allocActUninit(aM * aD, &diag);
    defer an_c.deinit();
    const an_h = try gpu_f16.allocActUninit(aM * aD, &diag);
    defer an_h.deinit();
    const ah_c = try cpu.allocActUninit(aM * aF, &diag);
    defer ah_c.deinit();
    const ah_h = try gpu_f16.allocActUninit(aM * aF, &diag);
    defer ah_h.deinit();
    try cpu.addRmsNormAct(ax_c, ad_c, null, an_c, aM, aD, 1e-5, &diag);
    try cpu.linearActInOutGelu(an_c, .{ .w = lw1_c }, ah_c, aM, &diag);
    try cpu.linearActIn(ah_c, .{ .w = lw2_c }, ax_c, aM, true, &diag);
    try gpu_f16.addRmsNormAct(ax_h, ad_h, null, an_h, aM, aD, 1e-5, &diag);
    try gpu_f16.linearActInOutGelu(an_h, .{ .w = lw1_h }, ah_h, aM, &diag);
    try gpu_f16.linearActIn(ah_h, .{ .w = lw2_h }, ax_h, aM, true, &diag);
    try gpu_f16.sync(&diag);
    var amp_num: f64 = 0;
    var amp_den: f64 = 0;
    for (0..aM * aD) |i| {
        const ref: f64 = ax_c.slice(f32)[i];
        const d = ref - @as(f64, ax_h.slice(f32)[i]);
        amp_num += d * d;
        amp_den += ref * ref;
    }
    try std.testing.expect(@sqrt(amp_num / (amp_den + 1e-30)) < 5e-3);

    // splitQkv / splitKv / swigluSplitMulAct
    const sqM: usize = 5;
    const sqD: usize = 16;
    const sqkv_c = try cpu.allocF32(sqM * 3 * sqD, &diag);
    defer sqkv_c.deinit();
    const sqkv_g = try gpu.allocF32(sqM * 3 * sqD, &diag);
    defer sqkv_g.deinit();
    const sq_c = try cpu.allocF32(sqM * sqD, &diag);
    defer sq_c.deinit();
    const sk_c = try cpu.allocF32(sqM * sqD, &diag);
    defer sk_c.deinit();
    const sv_c = try cpu.allocF32(sqM * sqD, &diag);
    defer sv_c.deinit();
    const sq_g = try gpu.allocF32(sqM * sqD, &diag);
    defer sq_g.deinit();
    const sk_g = try gpu.allocF32(sqM * sqD, &diag);
    defer sk_g.deinit();
    const sv_g = try gpu.allocF32(sqM * sqD, &diag);
    defer sv_g.deinit();
    for (0..sqM * 3 * sqD) |i| {
        const v = rand.float(f32) - 0.5;
        sqkv_c.slice(f32)[i] = v;
        sqkv_g.slice(f32)[i] = v;
    }
    try cpu.splitQkv(sqkv_c, sq_c, sk_c, sv_c, sqM, sqD, &diag);
    try gpu.splitQkv(sqkv_g, sq_g, sk_g, sv_g, sqM, sqD, &diag);
    try gpu.sync(&diag);
    for (0..sqM * sqD) |i| {
        try std.testing.expectEqual(sq_c.slice(f32)[i], sq_g.slice(f32)[i]);
        try std.testing.expectEqual(sk_c.slice(f32)[i], sk_g.slice(f32)[i]);
        try std.testing.expectEqual(sv_c.slice(f32)[i], sv_g.slice(f32)[i]);
    }
    const swh_c = try cpu.allocF32(sqM * 2 * sqD, &diag);
    defer swh_c.deinit();
    const swh_g = try gpu.allocF32(sqM * 2 * sqD, &diag);
    defer swh_g.deinit();
    const swo_c = try cpu.allocF32(sqM * sqD, &diag);
    defer swo_c.deinit();
    const swo_g = try gpu.allocF32(sqM * sqD, &diag);
    defer swo_g.deinit();
    for (0..sqM * 2 * sqD) |i| {
        const v = (rand.float(f32) - 0.5) * 2.0;
        swh_c.slice(f32)[i] = v;
        swh_g.slice(f32)[i] = v;
    }
    try cpu.swigluSplitMulAct(swh_c, swo_c, sqM, sqD, &diag);
    try gpu.swigluSplitMulAct(swh_g, swo_g, sqM, sqD, &diag);
    try gpu.sync(&diag);
    for (0..sqM * sqD) |i| try std.testing.expect(@abs(swo_c.slice(f32)[i] - swo_g.slice(f32)[i]) < 1e-5);

    // Phase 4: SDPA FlashAttention-2 D=16 & D=128 (f32 & f16, register-only rescale)
    for ([_]usize{ 16, 128 }) |hd| {
        const sB: usize = 2;
        const sH: usize = 2;
        const sLq: usize = 37;
        const sLk: usize = 69;
        const nq_tot = sB * sLq * sH * hd;
        const nk_tot = sB * sLk * sH * hd;
        const p4_qc = try cpu.allocF32(nq_tot, &diag);
        defer p4_qc.deinit();
        const p4_kc = try cpu.allocF32(nk_tot, &diag);
        defer p4_kc.deinit();
        const p4_vc = try cpu.allocF32(nk_tot, &diag);
        defer p4_vc.deinit();
        const p4_oc = try cpu.allocF32(nq_tot, &diag);
        defer p4_oc.deinit();
        const p4_qg = try gpu.allocF32(nq_tot, &diag);
        defer p4_qg.deinit();
        const p4_kg = try gpu.allocF32(nk_tot, &diag);
        defer p4_kg.deinit();
        const p4_vg = try gpu.allocF32(nk_tot, &diag);
        defer p4_vg.deinit();
        const p4_og = try gpu.allocF32(nq_tot, &diag);
        defer p4_og.deinit();
        const p4_oh = try gpu_f16.allocF32(nq_tot, &diag);
        defer p4_oh.deinit();
        const p4_qh = try gpu_f16.allocF32(nq_tot, &diag);
        defer p4_qh.deinit();
        const p4_kh = try gpu_f16.allocF32(nk_tot, &diag);
        defer p4_kh.deinit();
        const p4_vh = try gpu_f16.allocF32(nk_tot, &diag);
        defer p4_vh.deinit();
        for (0..nq_tot) |i| {
            const val = (rand.float(f32) - 0.5) * 1.5;
            p4_qc.slice(f32)[i] = val;
            p4_qg.slice(f32)[i] = val;
            p4_qh.slice(f32)[i] = val;
        }
        for (0..nk_tot) |i| {
            const kv = (rand.float(f32) - 0.5) * 1.5;
            const vv = (rand.float(f32) - 0.5) * 1.5;
            p4_kc.slice(f32)[i] = kv;
            p4_kg.slice(f32)[i] = kv;
            p4_kh.slice(f32)[i] = kv;
            p4_vc.slice(f32)[i] = vv;
            p4_vg.slice(f32)[i] = vv;
            p4_vh.slice(f32)[i] = vv;
        }
        const sc_val: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        try cpu.sdpaBatched(p4_qc, p4_kc, p4_vc, p4_oc, sB, sLq, sLk, sH, sH, hd, sc_val, 0, &diag);
        try gpu.sdpaBatched(p4_qg, p4_kg, p4_vg, p4_og, sB, sLq, sLk, sH, sH, hd, sc_val, 0, &diag);
        try gpu.sync(&diag);
        try gpu_f16.sdpaBatched(p4_qh, p4_kh, p4_vh, p4_oh, sB, sLq, sLk, sH, sH, hd, sc_val, 0, &diag);
        try gpu_f16.sync(&diag);
        for (0..nq_tot) |i| {
            try std.testing.expect(@abs(p4_oc.slice(f32)[i] - p4_og.slice(f32)[i]) < 1e-4);
            try std.testing.expect(@abs(p4_oc.slice(f32)[i] - p4_oh.slice(f32)[i]) < 5e-3);
        }
    }

    // Phase 4 Theorem 2: fused splitKvRopeRmsNorm & qRopeRmsNormScale
    {
        const t2B: usize = 2;
        const t2L: usize = 7;
        const t2H: usize = 3;
        const t2D: usize = 64;
        const t2BL = t2B * t2L;
        const fkv_c = try cpu.allocF32(t2BL * 2 * t2H * t2D, &diag);
        defer fkv_c.deinit();
        const fkv_g = try gpu.allocF32(t2BL * 2 * t2H * t2D, &diag);
        defer fkv_g.deinit();
        const fk_c = try cpu.allocF32(t2BL * t2H * t2D, &diag);
        defer fk_c.deinit();
        const fv_c = try cpu.allocF32(t2BL * t2H * t2D, &diag);
        defer fv_c.deinit();
        const fk_g = try gpu.allocF32(t2BL * t2H * t2D, &diag);
        defer fk_g.deinit();
        const fv_g = try gpu.allocF32(t2BL * t2H * t2D, &diag);
        defer fv_g.deinit();
        const fq_c = try cpu.allocF32(t2BL * t2H * t2D, &diag);
        defer fq_c.deinit();
        const fq_g = try gpu.allocF32(t2BL * t2H * t2D, &diag);
        defer fq_g.deinit();
        const fhs_c = try cpu.allocF32(t2H, &diag);
        defer fhs_c.deinit();
        const fhs_g = try gpu.allocF32(t2H, &diag);
        defer fhs_g.deinit();
        for (0..t2BL * 2 * t2H * t2D) |i| {
            const v = (rand.float(f32) - 0.5) * 2.0;
            fkv_c.slice(f32)[i] = v;
            fkv_g.slice(f32)[i] = v;
        }
        for (0..t2BL * t2H * t2D) |i| {
            const v = (rand.float(f32) - 0.5) * 2.0;
            fq_c.slice(f32)[i] = v;
            fq_g.slice(f32)[i] = v;
        }
        for (0..t2H) |i| {
            const v = 0.5 + rand.float(f32);
            fhs_c.slice(f32)[i] = v;
            fhs_g.slice(f32)[i] = v;
        }
        try cpu.splitKvRopeRmsNorm(fkv_c, fk_c, fv_c, t2B, t2L, t2H, t2D, true, 10000.0, true, 1e-6, false, &diag);
        try gpu.splitKvRopeRmsNorm(fkv_g, fk_g, fv_g, t2B, t2L, t2H, t2D, true, 10000.0, true, 1e-6, false, &diag);
        try cpu.qRopeRmsNormScale(fq_c, fhs_c, t2B, t2L, t2H, t2D, true, 10000.0, true, 1e-6, false, 128, &diag);
        try gpu.qRopeRmsNormScale(fq_g, fhs_g, t2B, t2L, t2H, t2D, true, 10000.0, true, 1e-6, false, 128, &diag);
        try gpu.sync(&diag);
        for (0..t2BL * t2H * t2D) |i| {
            try std.testing.expect(@abs(fk_c.slice(f32)[i] - fk_g.slice(f32)[i]) < 1e-5);
            try std.testing.expectEqual(fv_c.slice(f32)[i], fv_g.slice(f32)[i]);
            try std.testing.expect(@abs(fq_c.slice(f32)[i] - fq_g.slice(f32)[i]) < 1e-5);
        }
    }

    // Phase 5: MPP FlashAttention-2 (f32 & f16 out), GQA, non-multiple, k_limit, short-seq f16out
    for ([_]usize{ 16, 32, 64, 128 }) |hd| {
        const sB: usize = 1;
        const sLq: usize = 37;
        const sLk: usize = 53;
        const sHq: usize = 8;
        const sHkv: usize = 2;
        const k_lim: usize = 42;
        const nq_tot = sB * sLq * sHq * hd;
        const nk_tot = sB * sLk * sHkv * hd;
        const p5_qc = try cpu.allocF32(nq_tot, &diag);
        defer p5_qc.deinit();
        const p5_kc = try cpu.allocF32(nk_tot, &diag);
        defer p5_kc.deinit();
        const p5_vc = try cpu.allocF32(nk_tot, &diag);
        defer p5_vc.deinit();
        const p5_oc = try cpu.allocF32(nq_tot, &diag);
        defer p5_oc.deinit();
        const p5_qh = try gpu_f16.allocF32(nq_tot, &diag);
        defer p5_qh.deinit();
        const p5_kh = try gpu_f16.allocF32(nk_tot, &diag);
        defer p5_kh.deinit();
        const p5_vh = try gpu_f16.allocF32(nk_tot, &diag);
        defer p5_vh.deinit();
        const p5_o32 = try gpu_f16.allocF32(nq_tot, &diag);
        defer p5_o32.deinit();
        const p5_o16 = try gpu_f16.allocActUninit(nq_tot, &diag);
        defer p5_o16.deinit();
        for (0..nq_tot) |i| {
            const val = (rand.float(f32) - 0.5) * 1.5;
            p5_qc.slice(f32)[i] = val;
            p5_qh.slice(f32)[i] = val;
        }
        for (0..nk_tot) |i| {
            const kv = (rand.float(f32) - 0.5) * 1.5;
            const vv = (rand.float(f32) - 0.5) * 1.5;
            p5_kc.slice(f32)[i] = kv;
            p5_kh.slice(f32)[i] = kv;
            p5_vc.slice(f32)[i] = vv;
            p5_vh.slice(f32)[i] = vv;
        }
        const sc_val: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        try cpu.sdpaBatched(p5_qc, p5_kc, p5_vc, p5_oc, sB, sLq, sLk, sHq, sHkv, hd, sc_val, k_lim, &diag);
        try gpu_f16.sdpaBatched(p5_qh, p5_kh, p5_vh, p5_o32, sB, sLq, sLk, sHq, sHkv, hd, sc_val, k_lim, &diag);
        try gpu_f16.sdpaBatchedActOut(p5_qh, p5_kh, p5_vh, p5_o16, sB, sLq, sLk, sHq, sHkv, hd, sc_val, k_lim, &diag);
        try gpu_f16.sync(&diag);
        for (0..nq_tot) |i| {
            const ref = p5_oc.slice(f32)[i];
            try std.testing.expect(@abs(ref - p5_o32.slice(f32)[i]) < 5e-3);
            const h_val: f32 = @floatCast(@as(f16, @bitCast(p5_o16.slice(u16)[i])));
            try std.testing.expect(@abs(ref - h_val) < 5e-3);
        }
    }

    // Phase 5: short-seq sdpa_batched_f16out
    {
        const sB: usize = 2;
        const sLq: usize = 4;
        const sLk: usize = 12;
        const sHq: usize = 4;
        const sHkv: usize = 2;
        const hd: usize = 32;
        const nq_tot = sB * sLq * sHq * hd;
        const nk_tot = sB * sLk * sHkv * hd;
        const ss_qc = try cpu.allocF32(nq_tot, &diag);
        defer ss_qc.deinit();
        const ss_kc = try cpu.allocF32(nk_tot, &diag);
        defer ss_kc.deinit();
        const ss_vc = try cpu.allocF32(nk_tot, &diag);
        defer ss_vc.deinit();
        const ss_oc = try cpu.allocF32(nq_tot, &diag);
        defer ss_oc.deinit();
        const ss_qh = try gpu_f16.allocF32(nq_tot, &diag);
        defer ss_qh.deinit();
        const ss_kh = try gpu_f16.allocF32(nk_tot, &diag);
        defer ss_kh.deinit();
        const ss_vh = try gpu_f16.allocF32(nk_tot, &diag);
        defer ss_vh.deinit();
        const ss_oh = try gpu_f16.allocActUninit(nq_tot, &diag);
        defer ss_oh.deinit();
        for (0..nq_tot) |i| {
            const v = (rand.float(f32) - 0.5) * 1.5;
            ss_qc.slice(f32)[i] = v;
            ss_qh.slice(f32)[i] = v;
        }
        for (0..nk_tot) |i| {
            const kv = (rand.float(f32) - 0.5) * 1.5;
            const vv = (rand.float(f32) - 0.5) * 1.5;
            ss_kc.slice(f32)[i] = kv;
            ss_kh.slice(f32)[i] = kv;
            ss_vc.slice(f32)[i] = vv;
            ss_vh.slice(f32)[i] = vv;
        }
        const sc_val: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        try cpu.sdpaBatched(ss_qc, ss_kc, ss_vc, ss_oc, sB, sLq, sLk, sHq, sHkv, hd, sc_val, 0, &diag);
        try gpu_f16.sdpaBatchedActOut(ss_qh, ss_kh, ss_vh, ss_oh, sB, sLq, sLk, sHq, sHkv, hd, sc_val, 0, &diag);
        try gpu_f16.sync(&diag);
        for (0..nq_tot) |i| {
            const h_val: f32 = @floatCast(@as(f16, @bitCast(ss_oh.slice(u16)[i])));
            try std.testing.expect(@abs(ss_oc.slice(f32)[i] - h_val) < 5e-3);
        }
    }

    // Phase 5: concat3dTokensAct, slice3dPrefixAct, addColYEmb, colToRowCls, assembleTabPfnV26, extractColSlice
    {
        const p5B: usize = 2;
        const p5_la: usize = 3;
        const p5_lb: usize = 5;
        const p5D: usize = 8;
        const p5_ac = try cpu.allocF32(p5B * p5_la * p5D, &diag);
        defer p5_ac.deinit();
        const p5_bc = try cpu.allocF32(p5B * p5_lb * p5D, &diag);
        defer p5_bc.deinit();
        const p5_dc = try cpu.allocF32(p5B * (p5_la + p5_lb) * p5D, &diag);
        defer p5_dc.deinit();
        const p5_sc = try cpu.allocF32(p5B * p5_la * p5D, &diag);
        defer p5_sc.deinit();
        const p5_ah = try gpu_f16.allocActUninit(p5B * p5_la * p5D, &diag);
        defer p5_ah.deinit();
        const p5_bh = try gpu_f16.allocActUninit(p5B * p5_lb * p5D, &diag);
        defer p5_bh.deinit();
        const p5_dh = try gpu_f16.allocActUninit(p5B * (p5_la + p5_lb) * p5D, &diag);
        defer p5_dh.deinit();
        const p5_sh = try gpu_f16.allocActUninit(p5B * p5_la * p5D, &diag);
        defer p5_sh.deinit();
        for (0..p5B * p5_la * p5D) |i| {
            const v = (rand.float(f32) - 0.5) * 2.0;
            p5_ac.slice(f32)[i] = v;
            p5_ah.slice(u16)[i] = @bitCast(@as(f16, @floatCast(v)));
        }
        for (0..p5B * p5_lb * p5D) |i| {
            const v = (rand.float(f32) - 0.5) * 2.0;
            p5_bc.slice(f32)[i] = v;
            p5_bh.slice(u16)[i] = @bitCast(@as(f16, @floatCast(v)));
        }
        try cpu.concat3dTokens(p5_ac, p5_bc, p5_dc, p5B, p5_la, p5_lb, p5D, &diag);
        try cpu.slice3dPrefix(p5_dc, p5_sc, p5B, p5_la + p5_lb, p5_la, p5D, &diag);
        try gpu_f16.concat3dTokensAct(p5_ah, p5_bh, p5_dh, p5B, p5_la, p5_lb, p5D, &diag);
        try gpu_f16.slice3dPrefixAct(p5_dh, p5_sh, p5B, p5_la + p5_lb, p5_la, p5D, &diag);
        try gpu_f16.sync(&diag);
        for (0..p5B * (p5_la + p5_lb) * p5D) |i| {
            const h_val: f32 = @floatCast(@as(f16, @bitCast(p5_dh.slice(u16)[i])));
            try std.testing.expect(@abs(p5_dc.slice(f32)[i] - h_val) < 5e-3);
        }
        for (0..p5B * p5_la * p5D) |i| {
            const h_val: f32 = @floatCast(@as(f16, @bitCast(p5_sh.slice(u16)[i])));
            try std.testing.expect(@abs(p5_sc.slice(f32)[i] - h_val) < 5e-3);
        }

        // addColYEmb + colToRowCls
        const p5_g: usize = 3;
        const p5_t: usize = 5;
        const p5_ntr: usize = 3;
        const p5_ncls: usize = 2;
        const p5_e: usize = 4;
        const col_c = try cpu.allocF32(p5_g * p5_t * p5_e, &diag);
        defer col_c.deinit();
        const col_g = try gpu.allocF32(p5_g * p5_t * p5_e, &diag);
        defer col_g.deinit();
        const ye_c = try cpu.allocF32(p5_ntr * p5_e, &diag);
        defer ye_c.deinit();
        const ye_g = try gpu.allocF32(p5_ntr * p5_e, &diag);
        defer ye_g.deinit();
        const cls_c = try cpu.allocF32(p5_ncls * p5_e, &diag);
        defer cls_c.deinit();
        const cls_g = try gpu.allocF32(p5_ncls * p5_e, &diag);
        defer cls_g.deinit();
        const row_c = try cpu.allocF32(p5_t * (p5_ncls + p5_g) * p5_e, &diag);
        defer row_c.deinit();
        const row_g = try gpu.allocF32(p5_t * (p5_ncls + p5_g) * p5_e, &diag);
        defer row_g.deinit();
        for (0..p5_g * p5_t * p5_e) |i| {
            const v = rand.float(f32);
            col_c.slice(f32)[i] = v;
            col_g.slice(f32)[i] = v;
        }
        for (0..p5_ntr * p5_e) |i| {
            const v = rand.float(f32);
            ye_c.slice(f32)[i] = v;
            ye_g.slice(f32)[i] = v;
        }
        for (0..p5_ncls * p5_e) |i| {
            const v = rand.float(f32);
            cls_c.slice(f32)[i] = v;
            cls_g.slice(f32)[i] = v;
        }
        try cpu.addColYEmb(col_c, ye_c, p5_g, p5_t, p5_ntr, p5_e, &diag);
        try gpu.addColYEmb(col_g, ye_g, p5_g, p5_t, p5_ntr, p5_e, &diag);
        try cpu.colToRowCls(col_c, cls_c, row_c, p5_g, p5_t, p5_ncls, p5_e, &diag);
        try gpu.colToRowCls(col_g, cls_g, row_g, p5_g, p5_t, p5_ncls, p5_e, &diag);
        try gpu.sync(&diag);
        for (0..p5_g * p5_t * p5_e) |i| try std.testing.expect(@abs(col_c.slice(f32)[i] - col_g.slice(f32)[i]) < 1e-6);
        for (0..p5_t * (p5_ncls + p5_g) * p5_e) |i| try std.testing.expectEqual(row_c.slice(f32)[i], row_g.slice(f32)[i]);

        // assembleTabPfnV26 + extractColSlice
        const p5_tth: usize = 2;
        const p5_ri: usize = 4;
        const p5_ctot = p5_g + 1;
        const th_c = try cpu.allocF32(p5_tth * p5_e, &diag);
        defer th_c.deinit();
        const th_g = try gpu.allocF32(p5_tth * p5_e, &diag);
        defer th_g.deinit();
        const fe_c = try cpu.allocF32(p5_ri * p5_g * p5_e, &diag);
        defer fe_c.deinit();
        const fe_g = try gpu.allocF32(p5_ri * p5_g * p5_e, &diag);
        defer fe_g.deinit();
        const cp_c = try cpu.allocF32(p5_g * p5_e, &diag);
        defer cp_c.deinit();
        const cp_g = try gpu.allocF32(p5_g * p5_e, &diag);
        defer cp_g.deinit();
        const vy_c = try cpu.allocF32(p5_ri * p5_e, &diag);
        defer vy_c.deinit();
        const vy_g = try gpu.allocF32(p5_ri * p5_e, &diag);
        defer vy_g.deinit();
        const xr_c = try cpu.allocF32((p5_tth + p5_ri) * p5_ctot * p5_e, &diag);
        defer xr_c.deinit();
        const xr_g = try gpu.allocF32((p5_tth + p5_ri) * p5_ctot * p5_e, &diag);
        defer xr_g.deinit();
        const ex_c = try cpu.allocF32(2 * p5_e, &diag);
        defer ex_c.deinit();
        const ex_g = try gpu.allocF32(2 * p5_e, &diag);
        defer ex_g.deinit();
        for (0..p5_tth * p5_e) |i| {
            const v = rand.float(f32);
            th_c.slice(f32)[i] = v;
            th_g.slice(f32)[i] = v;
        }
        for (0..p5_ri * p5_g * p5_e) |i| {
            const v = rand.float(f32);
            fe_c.slice(f32)[i] = v;
            fe_g.slice(f32)[i] = v;
        }
        for (0..p5_g * p5_e) |i| {
            const v = rand.float(f32);
            cp_c.slice(f32)[i] = v;
            cp_g.slice(f32)[i] = v;
        }
        for (0..p5_ri * p5_e) |i| {
            const v = rand.float(f32);
            vy_c.slice(f32)[i] = v;
            vy_g.slice(f32)[i] = v;
        }
        try cpu.assembleTabPfnV26(th_c, fe_c, cp_c, vy_c, xr_c, p5_tth, p5_ri, p5_g, p5_e, &diag);
        try gpu.assembleTabPfnV26(th_g, fe_g, cp_g, vy_g, xr_g, p5_tth, p5_ri, p5_g, p5_e, &diag);
        try cpu.extractColSlice(xr_c, ex_c, p5_tth + 2, 2, p5_ctot, p5_g, p5_e, &diag);
        try gpu.extractColSlice(xr_g, ex_g, p5_tth + 2, 2, p5_ctot, p5_g, p5_e, &diag);
        try gpu.sync(&diag);
        for (0..(p5_tth + p5_ri) * p5_ctot * p5_e) |i| try std.testing.expect(@abs(xr_c.slice(f32)[i] - xr_g.slice(f32)[i]) < 1e-6);
        for (0..2 * p5_e) |i| try std.testing.expectEqual(ex_c.slice(f32)[i], ex_g.slice(f32)[i]);
    }
}

test "Engine GEMM, LayerNorm, GELU, RoPE, SDPA Metal vs CPU parity" {
    try runGpuParityTest(.metal);
}

test "Engine GEMM, LayerNorm, GELU, RoPE, SDPA CUDA vs CPU parity" {
    try runGpuParityTest(.cuda);
}
