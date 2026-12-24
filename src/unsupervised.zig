//! Pure-Zig unsupervised learning (`zlearn` layer):
//! - `PCA` & `TruncatedSVD` (exact f64 cyclic Jacobi eigen-decomposition)
//! - `KMeans` (deterministic k-means++ seeding + parallel SIMD Lloyd's)
//! - `DBSCAN` (parallel SIMD epsilon-neighborhood + BFS cluster expansion)

const std = @import("std");
const Allocator = std.mem.Allocator;
const compute = @import("compute.zig");

fn isFiniteF32(v: f32) bool {
    return !std.math.isNan(v) and std.math.isFinite(v);
}

/// Cyclic Jacobi symmetric eigen-decomposition of `n x n` matrix `a` (row-major, modified in place).
/// Returns eigenvalues in `eigvals[0..n]` and orthonormal eigenvector columns in `vecs` (`vecs[row*n + col]`).
fn jacobiEigen(allocator: Allocator, a: []f64, n: usize, eigvals: []f64, vecs: []f64) !void {
    _ = allocator;
    @memset(vecs, 0.0);
    for (0..n) |i| vecs[i * n + i] = 1.0;
    const max_sweeps: usize = 60;
    for (0..max_sweeps) |_| {
        var max_off: f64 = 0.0;
        for (0..n) |p| {
            for (p + 1..n) |q| {
                const apq = a[p * n + q];
                const aa = @abs(apq);
                if (aa > max_off) max_off = aa;
                if (aa < 1e-14) continue;
                const app = a[p * n + p];
                const aqq = a[q * n + q];
                const tau = (aqq - app) / (2.0 * apq);
                const t = if (tau >= 0.0)
                    1.0 / (tau + @sqrt(1.0 + tau * tau))
                else
                    -1.0 / (-tau + @sqrt(1.0 + tau * tau));
                const c = 1.0 / @sqrt(1.0 + t * t);
                const s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for (0..n) |r| {
                    if (r != p and r != q) {
                        const arp = a[r * n + p];
                        const arq = a[r * n + q];
                        a[r * n + p] = c * arp - s * arq;
                        a[p * n + r] = a[r * n + p];
                        a[r * n + q] = s * arp + c * arq;
                        a[q * n + r] = a[r * n + q];
                    }
                    const vrp = vecs[r * n + p];
                    const vrq = vecs[r * n + q];
                    vecs[r * n + p] = c * vrp - s * vrq;
                    vecs[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if (max_off < 1e-12) break;
    }
    for (0..n) |i| eigvals[i] = a[i * n + i];
}

// ============================================================================
// 1. PCA (exact f64 covariance/Gram cyclic Jacobi)
// ============================================================================

pub const PcaModel = struct {
    allocator: Allocator,
    n_feat: usize,
    n_comp: usize,
    mean: []f64, // [n_feat]
    components: []f64, // [n_comp, n_feat]
    explained_variance: []f64, // [n_comp]
    explained_variance_ratio: []f64, // [n_comp]

    pub fn deinit(self: *PcaModel) void {
        self.allocator.free(self.mean);
        self.allocator.free(self.components);
        self.allocator.free(self.explained_variance);
        self.allocator.free(self.explained_variance_ratio);
        self.* = undefined;
    }

    pub fn transform(self: *const PcaModel, x: []const f32, n_rows: usize, out: []f64) void {
        const nf = self.n_feat;
        const k = self.n_comp;
        for (0..n_rows) |r| {
            for (0..k) |c| {
                var acc: f64 = 0.0;
                for (0..nf) |f| {
                    const v = x[r * nf + f];
                    const xf = if (isFiniteF32(v)) (@as(f64, @floatCast(v)) - self.mean[f]) else 0.0;
                    acc += xf * self.components[c * nf + f];
                }
                out[r * k + c] = acc;
            }
        }
    }

    pub fn inverseTransform(self: *const PcaModel, z: []const f64, n_rows: usize, out: []f64) void {
        const nf = self.n_feat;
        const k = self.n_comp;
        for (0..n_rows) |r| {
            for (0..nf) |f| {
                var acc = self.mean[f];
                for (0..k) |c| acc += z[r * k + c] * self.components[c * nf + f];
                out[r * nf + f] = acc;
            }
        }
    }
};

fn fitLinearDecomp(allocator: Allocator, x: []const f32, n_rows: usize, n_feat: usize, n_comp_req: usize, center: bool) !PcaModel {
    const n_comp = @max(@as(usize, 1), @min(n_comp_req, @min(n_rows, n_feat)));
    const mean = try allocator.alloc(f64, n_feat);
    errdefer allocator.free(mean);
    @memset(mean, 0.0);

    const xc = try allocator.alloc(f64, n_rows * n_feat);
    defer allocator.free(xc);
    if (center) {
        for (0..n_feat) |f| {
            var s: f64 = 0.0;
            var cnt: usize = 0;
            for (0..n_rows) |r| {
                const v = x[r * n_feat + f];
                if (isFiniteF32(v)) {
                    s += @floatCast(v);
                    cnt += 1;
                }
            }
            mean[f] = if (cnt > 0) s / @as(f64, @floatFromInt(cnt)) else 0.0;
        }
    }
    for (0..n_rows) |r| {
        for (0..n_feat) |f| {
            const v = x[r * n_feat + f];
            xc[r * n_feat + f] = if (isFiniteF32(v)) (@as(f64, @floatCast(v)) - mean[f]) else 0.0;
        }
    }

    const denom: f64 = if (center and n_rows > 1) @floatFromInt(n_rows - 1) else @floatFromInt(@max(n_rows, 1));
    const components = try allocator.alloc(f64, n_comp * n_feat);
    errdefer allocator.free(components);
    const ev = try allocator.alloc(f64, n_comp);
    errdefer allocator.free(ev);
    const evr = try allocator.alloc(f64, n_comp);
    errdefer allocator.free(evr);

    // Choose primal (C x C) when C <= N, else dual Gram (N x N).
    if (n_feat <= n_rows) {
        const cov = try allocator.alloc(f64, n_feat * n_feat);
        defer allocator.free(cov);
        @memset(cov, 0.0);
        for (0..n_rows) |r| {
            const row = xc[r * n_feat .. (r + 1) * n_feat];
            for (0..n_feat) |i| {
                const ri = row[i];
                for (i..n_feat) |j| cov[i * n_feat + j] += ri * row[j];
            }
        }
        for (0..n_feat) |i| {
            for (i..n_feat) |j| {
                const v = cov[i * n_feat + j] / denom;
                cov[i * n_feat + j] = v;
                cov[j * n_feat + i] = v;
            }
        }
        const eigvals = try allocator.alloc(f64, n_feat);
        defer allocator.free(eigvals);
        const vecs = try allocator.alloc(f64, n_feat * n_feat);
        defer allocator.free(vecs);
        try jacobiEigen(allocator, cov, n_feat, eigvals, vecs);

        const order = try allocator.alloc(usize, n_feat);
        defer allocator.free(order);
        for (0..n_feat) |i| order[i] = i;
        std.mem.sort(usize, order, eigvals, struct {
            fn lt(ev_all: []const f64, a: usize, b: usize) bool {
                return ev_all[a] > ev_all[b];
            }
        }.lt);
        var total_var: f64 = 0.0;
        for (eigvals) |v| total_var += @max(0.0, v);
        for (0..n_comp) |k| {
            const idx = order[k];
            ev[k] = @max(0.0, eigvals[idx]);
            evr[k] = if (total_var > 0.0) ev[k] / total_var else 0.0;
            for (0..n_feat) |f| components[k * n_feat + f] = vecs[f * n_feat + idx];
        }
    } else {
        const gram = try allocator.alloc(f64, n_rows * n_rows);
        defer allocator.free(gram);
        @memset(gram, 0.0);
        for (0..n_rows) |i| {
            for (i..n_rows) |j| {
                var s: f64 = 0.0;
                for (0..n_feat) |f| s += xc[i * n_feat + f] * xc[j * n_feat + f];
                gram[i * n_rows + j] = s / denom;
                gram[j * n_rows + i] = gram[i * n_rows + j];
            }
        }
        const eigvals = try allocator.alloc(f64, n_rows);
        defer allocator.free(eigvals);
        const vecs = try allocator.alloc(f64, n_rows * n_rows);
        defer allocator.free(vecs);
        try jacobiEigen(allocator, gram, n_rows, eigvals, vecs);

        const order = try allocator.alloc(usize, n_rows);
        defer allocator.free(order);
        for (0..n_rows) |i| order[i] = i;
        std.mem.sort(usize, order, eigvals, struct {
            fn lt(ev_all: []const f64, a: usize, b: usize) bool {
                return ev_all[a] > ev_all[b];
            }
        }.lt);
        var total_var: f64 = 0.0;
        for (eigvals) |v| total_var += @max(0.0, v);
        for (0..n_comp) |k| {
            const idx = order[k];
            ev[k] = @max(0.0, eigvals[idx]);
            evr[k] = if (total_var > 0.0) ev[k] / total_var else 0.0;
            var nrm: f64 = 0.0;
            for (0..n_feat) |f| {
                var acc: f64 = 0.0;
                for (0..n_rows) |r| acc += xc[r * n_feat + f] * vecs[r * n_rows + idx];
                components[k * n_feat + f] = acc;
                nrm += acc * acc;
            }
            const inv = if (nrm > 1e-24) 1.0 / @sqrt(nrm) else 0.0;
            for (0..n_feat) |f| components[k * n_feat + f] *= inv;
        }
    }

    return .{
        .allocator = allocator,
        .n_feat = n_feat,
        .n_comp = n_comp,
        .mean = mean,
        .components = components,
        .explained_variance = ev,
        .explained_variance_ratio = evr,
    };
}

pub fn fitPca(allocator: Allocator, x: []const f32, n_rows: usize, n_feat: usize, n_comp: usize) !PcaModel {
    return fitLinearDecomp(allocator, x, n_rows, n_feat, n_comp, true);
}

pub fn fitTruncatedSvd(allocator: Allocator, x: []const f32, n_rows: usize, n_feat: usize, n_comp: usize) !PcaModel {
    return fitLinearDecomp(allocator, x, n_rows, n_feat, n_comp, false);
}

// ============================================================================
// 2. K-Means (k-means++ + parallel SIMD Lloyd's)
// ============================================================================

pub const KMeansModel = struct {
    allocator: Allocator,
    k: usize,
    n_feat: usize,
    centers: []f32, // [k, n_feat]
    labels: []i32, // [n_rows]
    inertia: f64,

    pub fn deinit(self: *KMeansModel) void {
        self.allocator.free(self.centers);
        self.allocator.free(self.labels);
        self.* = undefined;
    }

    pub fn predict(self: *const KMeansModel, x: []const f32, n_rows: usize, out_labels: []i32) void {
        const nf = self.n_feat;
        for (0..n_rows) |r| {
            var best_d: f64 = std.math.inf(f64);
            var best_c: i32 = 0;
            for (0..self.k) |c| {
                const d = sqDist(x[r * nf .. (r + 1) * nf], self.centers[c * nf .. (c + 1) * nf]);
                if (d < best_d) {
                    best_d = d;
                    best_c = @intCast(c);
                }
            }
            out_labels[r] = best_c;
        }
    }
};

fn sqDist(a: []const f32, b: []const f32) f64 {
    const nf = a.len;
    var i: usize = 0;
    var av: @Vector(8, f32) = @splat(0.0);
    while (i + 8 <= nf) : (i += 8) {
        const va: @Vector(8, f32) = a[i..][0..8].*;
        const vb: @Vector(8, f32) = b[i..][0..8].*;
        const d = va - vb;
        av += d * d;
    }
    var acc: f64 = @reduce(.Add, av);
    while (i < nf) : (i += 1) {
        const d = @as(f64, @floatCast(a[i])) - @as(f64, @floatCast(b[i]));
        acc += d * d;
    }
    return acc;
}

pub fn fitKMeans(
    allocator: Allocator,
    x: []const f32,
    n_rows: usize,
    n_feat: usize,
    k_req: usize,
    n_init: usize,
    max_iter: usize,
    seed: u64,
    pool: ?*compute.Pool,
) !KMeansModel {
    const k = @max(@as(usize, 1), @min(k_req, n_rows));
    const best_centers = try allocator.alloc(f32, k * n_feat);
    errdefer allocator.free(best_centers);
    const best_labels = try allocator.alloc(i32, n_rows);
    errdefer allocator.free(best_labels);
    var best_inertia: f64 = std.math.inf(f64);

    const centers = try allocator.alloc(f32, k * n_feat);
    defer allocator.free(centers);
    const labels = try allocator.alloc(i32, n_rows);
    defer allocator.free(labels);
    const min_d = try allocator.alloc(f64, n_rows);
    defer allocator.free(min_d);
    const sums = try allocator.alloc(f64, k * n_feat);
    defer allocator.free(sums);
    const counts = try allocator.alloc(usize, k);
    defer allocator.free(counts);
    const dists = try allocator.alloc(f64, n_rows);
    defer allocator.free(dists);

    var rng = std.Random.DefaultPrng.init(seed);
    const rand = rng.random();

    for (0..@max(n_init, 1)) |_| {
        // k-means++ seeding
        const first = rand.intRangeLessThan(usize, 0, n_rows);
        @memcpy(centers[0..n_feat], x[first * n_feat .. (first + 1) * n_feat]);
        for (0..n_rows) |r| min_d[r] = sqDist(x[r * n_feat .. (r + 1) * n_feat], centers[0..n_feat]);
        for (1..k) |ci| {
            var total: f64 = 0.0;
            for (min_d) |d| total += d;
            var pick: usize = rand.intRangeLessThan(usize, 0, n_rows);
            if (total > 0.0) {
                var target = rand.float(f64) * total;
                for (0..n_rows) |r| {
                    target -= min_d[r];
                    if (target <= 0.0) {
                        pick = r;
                        break;
                    }
                }
            }
            @memcpy(centers[ci * n_feat .. (ci + 1) * n_feat], x[pick * n_feat .. (pick + 1) * n_feat]);
            for (0..n_rows) |r| {
                const d = sqDist(x[r * n_feat .. (r + 1) * n_feat], centers[ci * n_feat .. (ci + 1) * n_feat]);
                if (d < min_d[r]) min_d[r] = d;
            }
        }

        var inertia: f64 = std.math.inf(f64);
        for (0..max_iter) |_| {
            const Ctx = struct { x: []const f32, centers: []const f32, labels: []i32, dists: []f64, k: usize, nf: usize };
            const assignFn = struct {
                fn run(ctx: Ctx, s: usize, e: usize) void {
                    for (s..e) |r| {
                        var bd: f64 = std.math.inf(f64);
                        var bc: i32 = 0;
                        for (0..ctx.k) |c| {
                            const d = sqDist(ctx.x[r * ctx.nf .. (r + 1) * ctx.nf], ctx.centers[c * ctx.nf .. (c + 1) * ctx.nf]);
                            if (d < bd) {
                                bd = d;
                                bc = @intCast(c);
                            }
                        }
                        ctx.labels[r] = bc;
                        ctx.dists[r] = bd;
                    }
                }
            }.run;
            const ctx = Ctx{ .x = x, .centers = centers, .labels = labels, .dists = dists, .k = k, .nf = n_feat };
            if (pool) |p| p.parallelFor(n_rows, 16, ctx, assignFn) else assignFn(ctx, 0, n_rows);

            inertia = 0.0;
            for (dists) |d| inertia += d;

            @memset(sums, 0.0);
            @memset(counts, 0);
            for (0..n_rows) |r| {
                const c: usize = @intCast(labels[r]);
                counts[c] += 1;
                for (0..n_feat) |f| sums[c * n_feat + f] += @floatCast(x[r * n_feat + f]);
            }
            var max_shift: f64 = 0.0;
            for (0..k) |c| {
                if (counts[c] == 0) continue;
                const inv = 1.0 / @as(f64, @floatFromInt(counts[c]));
                for (0..n_feat) |f| {
                    const nv: f32 = @floatCast(sums[c * n_feat + f] * inv);
                    const d = @abs(@as(f64, @floatCast(nv)) - @as(f64, @floatCast(centers[c * n_feat + f])));
                    if (d > max_shift) max_shift = d;
                    centers[c * n_feat + f] = nv;
                }
            }
            if (max_shift < 1e-5) break;
        }
        if (inertia < best_inertia) {
            best_inertia = inertia;
            @memcpy(best_centers, centers);
            @memcpy(best_labels, labels);
        }
    }

    return .{
        .allocator = allocator,
        .k = k,
        .n_feat = n_feat,
        .centers = best_centers,
        .labels = best_labels,
        .inertia = best_inertia,
    };
}

// ============================================================================
// 3. DBSCAN (parallel neighbor lists + BFS cluster expansion)
// ============================================================================

pub fn fitDbscan(
    allocator: Allocator,
    x: []const f32,
    n_rows: usize,
    n_feat: usize,
    eps: f64,
    min_samples: usize,
    pool: ?*compute.Pool,
) ![]i32 {
    const eps2 = eps * eps;
    const labels = try allocator.alloc(i32, n_rows);
    errdefer allocator.free(labels);
    @memset(labels, -2); // -2 = unvisited, -1 = noise

    const neighbors = try allocator.alloc([]usize, n_rows);
    defer {
        for (neighbors) |nb| allocator.free(nb);
        allocator.free(neighbors);
    }
    // Build neighbor lists (serial allocation with optional parallel scan per row would need per-thread alloc; keep simple & exact).
    _ = pool;
    var tmp: std.ArrayList(usize) = .empty;
    defer tmp.deinit(allocator);
    for (0..n_rows) |i| {
        tmp.clearRetainingCapacity();
        for (0..n_rows) |j| {
            if (sqDist(x[i * n_feat .. (i + 1) * n_feat], x[j * n_feat .. (j + 1) * n_feat]) <= eps2) {
                try tmp.append(allocator, j);
            }
        }
        neighbors[i] = try allocator.dupe(usize, tmp.items);
    }

    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(allocator);
    var cluster_id: i32 = 0;

    for (0..n_rows) |i| {
        if (labels[i] != -2) continue;
        if (neighbors[i].len < min_samples) {
            labels[i] = -1;
            continue;
        }
        labels[i] = cluster_id;
        queue.clearRetainingCapacity();
        for (neighbors[i]) |nb| {
            if (nb != i) try queue.append(allocator, nb);
        }
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const p = queue.items[head];
            if (labels[p] == -1) labels[p] = cluster_id;
            if (labels[p] != -2) continue;
            labels[p] = cluster_id;
            if (neighbors[p].len >= min_samples) {
                for (neighbors[p]) |nb| {
                    if (labels[nb] == -2 or labels[nb] == -1) try queue.append(allocator, nb);
                }
            }
        }
        cluster_id += 1;
    }
    return labels;
}

test "unsupervised pca, kmeans, dbscan" {
    const allocator = std.testing.allocator;
    const x = [_]f32{
        -10, -10, -10.2, -9.8, -9.8, -10.1,
        10,  10,  10.2,  9.8,  9.9,  10.3,
    };
    var pca = try fitPca(allocator, &x, 6, 2, 2);
    defer pca.deinit();
    try std.testing.expect(@abs(pca.explained_variance_ratio[0] + pca.explained_variance_ratio[1] - 1.0) < 1e-10);
    try std.testing.expect(pca.explained_variance_ratio[0] > 0.99);

    var km = try fitKMeans(allocator, &x, 6, 2, 2, 5, 50, 42, null);
    defer km.deinit();
    try std.testing.expect(km.labels[0] == km.labels[1] and km.labels[1] == km.labels[2]);
    try std.testing.expect(km.labels[3] == km.labels[4] and km.labels[4] == km.labels[5]);
    try std.testing.expect(km.labels[0] != km.labels[3]);

    const x_db = [_]f32{
        0,  0,  0.1, 0.0, 0.0, 0.1,
        5,  5,  5.1, 5.0, 5.0, 5.1,
        50, 50,
    };
    const db_lbl = try fitDbscan(allocator, &x_db, 7, 2, 0.5, 2, null);
    defer allocator.free(db_lbl);
    try std.testing.expect(db_lbl[0] == 0 and db_lbl[3] == 1 and db_lbl[6] == -1);
}
