//! Pure-Zig CSV/TSV tabular dataset reader, categorical encoder, and prediction writer.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Table = struct {
    allocator: Allocator,
    n_rows: usize,
    n_features: usize,
    feature_names: [][]u8,
    /// Row-major feature matrix [n_rows, n_features]; missing values encoded as NaN.
    x: []f32,
    /// Optional target column [n_rows].
    y: ?[]f32 = null,
    /// Number of distinct classes if classification target was encoded.
    n_classes: usize = 0,
    /// Class label names (if classification target was encoded from strings or integers).
    class_names: [][]u8 = &.{},

    pub fn deinit(self: *Table) void {
        for (self.feature_names) |s| self.allocator.free(s);
        self.allocator.free(self.feature_names);
        self.allocator.free(self.x);
        if (self.y) |yv| self.allocator.free(yv);
        for (self.class_names) |s| self.allocator.free(s);
        if (self.class_names.len > 0) self.allocator.free(self.class_names);
        self.* = undefined;
    }
};

pub const CategoryMap = struct {
    allocator: Allocator,
    /// Per-column string -> float index map (empty for purely numeric columns).
    col_maps: []std.StringHashMapUnmanaged(f32),
    class_map: std.StringHashMapUnmanaged(usize) = .empty,
    class_names: std.ArrayList([]u8) = .empty,

    pub fn init(allocator: Allocator, n_features: usize) !CategoryMap {
        const maps = try allocator.alloc(std.StringHashMapUnmanaged(f32), n_features);
        for (maps) |*m| m.* = .empty;
        return .{ .allocator = allocator, .col_maps = maps };
    }

    pub fn deinit(self: *CategoryMap) void {
        for (self.col_maps) |*m| {
            var it = m.keyIterator();
            while (it.next()) |k| self.allocator.free(k.*);
            m.deinit(self.allocator);
        }
        self.allocator.free(self.col_maps);
        var cit = self.class_map.keyIterator();
        while (cit.next()) |k| self.allocator.free(k.*);
        self.class_map.deinit(self.allocator);
        for (self.class_names.items) |s| self.allocator.free(s);
        self.class_names.deinit(self.allocator);
    }

    pub fn encodeFeature(self: *CategoryMap, col: usize, tok: []const u8, allow_new: bool) !f32 {
        const trimmed = std.mem.trim(u8, tok, " \t\r\"'");
        if (trimmed.len == 0 or std.ascii.eqlIgnoreCase(trimmed, "nan") or std.ascii.eqlIgnoreCase(trimmed, "na") or std.ascii.eqlIgnoreCase(trimmed, "null") or std.mem.eql(u8, trimmed, "?")) {
            return std.math.nan(f32);
        }
        if (std.fmt.parseFloat(f32, trimmed)) |v| {
            return v;
        } else |_| {}
        if (self.col_maps[col].get(trimmed)) |id| return id;
        if (!allow_new) return std.math.nan(f32);
        const id: f32 = @floatFromInt(self.col_maps[col].count());
        const key = try self.allocator.dupe(u8, trimmed);
        try self.col_maps[col].put(self.allocator, key, id);
        return id;
    }

    pub fn encodeClass(self: *CategoryMap, tok: []const u8, allow_new: bool) !f32 {
        const trimmed = std.mem.trim(u8, tok, " \t\r\"'");
        if (self.class_map.get(trimmed)) |id| return @floatFromInt(id);
        if (!allow_new) return std.math.nan(f32);
        const id = self.class_names.items.len;
        const k1 = try self.allocator.dupe(u8, trimmed);
        const k2 = try self.allocator.dupe(u8, trimmed);
        try self.class_map.put(self.allocator, k1, id);
        try self.class_names.append(self.allocator, k2);
        return @floatFromInt(id);
    }
};

fn readAllFile(allocator: Allocator, path: []const u8) ![]u8 {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    const size: usize = @intCast(stat.size);
    const buf = try allocator.alloc(u8, size);
    errdefer allocator.free(buf);
    var total: usize = 0;
    while (total < size) {
        const n = try file.readPositionalAll(io, buf[total..], total);
        if (n == 0) break;
        total += n;
    }
    return buf[0..total];
}

fn splitLine(allocator: Allocator, line: []const u8, delim: u8) ![][]const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    var start: usize = 0;
    var in_quotes = false;
    while (i < line.len) : (i += 1) {
        if (line[i] == '"') {
            in_quotes = !in_quotes;
        } else if (line[i] == delim and !in_quotes) {
            try out.append(allocator, line[start..i]);
            start = i + 1;
        }
    }
    try out.append(allocator, line[start..]);
    return out.toOwnedSlice(allocator);
}

pub const LoadOptions = struct {
    target_col: ?[]const u8 = null,
    is_classification: bool = false,
    allow_new_categories: bool = true,
};

pub fn loadCsv(allocator: Allocator, path: []const u8, cat_map: ?*CategoryMap, opts: LoadOptions) !struct { table: Table, owned_map: ?CategoryMap } {
    const raw = try readAllFile(allocator, path);
    defer allocator.free(raw);

    var lines: std.ArrayList([]const u8) = .empty;
    defer lines.deinit(allocator);
    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |line_raw| {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        if (line.len > 0) try lines.append(allocator, line);
    }
    if (lines.items.len < 2) return error.EmptyCsv;

    const header_line = lines.items[0];
    const delim: u8 = if (std.mem.indexOfScalar(u8, header_line, '\t') != null) '\t' else ',';
    const headers = try splitLine(allocator, header_line, delim);
    defer allocator.free(headers);

    var target_idx: ?usize = null;
    if (opts.target_col) |tc| {
        for (headers, 0..) |h, idx| {
            const ht = std.mem.trim(u8, h, " \t\r\"'");
            if (std.mem.eql(u8, ht, tc)) {
                target_idx = idx;
                break;
            }
        }
    }

    const n_cols = headers.len;
    const n_features = if (target_idx != null) n_cols - 1 else n_cols;
    const n_rows = lines.items.len - 1;

    var owned_map: ?CategoryMap = null;
    const cmap: *CategoryMap = if (cat_map) |m| m else blk: {
        owned_map = try CategoryMap.init(allocator, n_features);
        break :blk &owned_map.?;
    };
    errdefer if (owned_map) |*m| m.deinit();

    const feat_names = try allocator.alloc([]u8, n_features);
    errdefer allocator.free(feat_names);
    {
        var f: usize = 0;
        for (headers, 0..) |h, idx| {
            if (target_idx != null and idx == target_idx.?) continue;
            feat_names[f] = try allocator.dupe(u8, std.mem.trim(u8, h, " \t\r\"'"));
            f += 1;
        }
    }

    const x = try allocator.alloc(f32, n_rows * n_features);
    errdefer allocator.free(x);
    const y: ?[]f32 = if (target_idx != null) try allocator.alloc(f32, n_rows) else null;
    errdefer if (y) |yv| allocator.free(yv);

    for (lines.items[1..], 0..) |line, r| {
        const toks = try splitLine(allocator, line, delim);
        defer allocator.free(toks);
        var f: usize = 0;
        for (0..n_cols) |c| {
            const tok = if (c < toks.len) toks[c] else "";
            if (target_idx != null and c == target_idx.?) {
                if (opts.is_classification) {
                    y.?[r] = try cmap.encodeClass(tok, opts.allow_new_categories);
                } else {
                    const trimmed = std.mem.trim(u8, tok, " \t\r\"'");
                    y.?[r] = std.fmt.parseFloat(f32, trimmed) catch std.math.nan(f32);
                }
            } else {
                x[r * n_features + f] = try cmap.encodeFeature(f, tok, opts.allow_new_categories);
                f += 1;
            }
        }
    }

    var class_names: [][]u8 = &.{};
    if (opts.is_classification and cmap.class_names.items.len > 0) {
        // Canonicalize class ordering on fit (numeric ascending if all parse as numbers, else lexicographic)
        // matching sklearn.preprocessing.LabelEncoder so class IDs match label order deterministically.
        if (opts.allow_new_categories and cmap.class_names.items.len > 1) {
            const nc = cmap.class_names.items.len;
            const order = try allocator.alloc(usize, nc);
            defer allocator.free(order);
            for (0..nc) |i| order[i] = i;

            var all_num = true;
            const num_vals = try allocator.alloc(f64, nc);
            defer allocator.free(num_vals);
            for (cmap.class_names.items, 0..) |cn, i| {
                if (std.fmt.parseFloat(f64, cn)) |fv| {
                    num_vals[i] = fv;
                } else |_| {
                    all_num = false;
                    break;
                }
            }

            if (all_num) {
                const SortCtx = struct { vals: []const f64 };
                std.mem.sort(usize, order, SortCtx{ .vals = num_vals }, struct {
                    fn lt(ctx: SortCtx, a: usize, b: usize) bool {
                        return ctx.vals[a] < ctx.vals[b];
                    }
                }.lt);
            } else {
                const SortCtx = struct { names: []const []u8 };
                std.mem.sort(usize, order, SortCtx{ .names = cmap.class_names.items }, struct {
                    fn lt(ctx: SortCtx, a: usize, b: usize) bool {
                        return std.mem.lessThan(u8, ctx.names[a], ctx.names[b]);
                    }
                }.lt);
            }

            // Build old_id -> new_id map, reorder cmap.class_names & cmap.class_map, and remap y
            const old_to_new = try allocator.alloc(usize, nc);
            defer allocator.free(old_to_new);
            const new_names = try allocator.alloc([]u8, nc);
            defer allocator.free(new_names);
            for (order, 0..) |old_id, new_id| {
                old_to_new[old_id] = new_id;
                new_names[new_id] = cmap.class_names.items[old_id];
            }
            @memcpy(cmap.class_names.items, new_names);
            for (cmap.class_names.items, 0..) |cn, new_id| {
                if (cmap.class_map.getPtr(cn)) |ptr| ptr.* = new_id;
            }
            if (y) |yv| {
                for (yv) |*v| {
                    if (std.math.isFinite(v.*)) {
                        const old_id: usize = @intFromFloat(@round(v.*));
                        if (old_id < nc) v.* = @floatFromInt(old_to_new[old_id]);
                    }
                }
            }
        }

        class_names = try allocator.alloc([]u8, cmap.class_names.items.len);
        for (cmap.class_names.items, 0..) |cn, i| class_names[i] = try allocator.dupe(u8, cn);
    }

    return .{
        .table = .{
            .allocator = allocator,
            .n_rows = n_rows,
            .n_features = n_features,
            .feature_names = feat_names,
            .x = x,
            .y = y,
            .n_classes = class_names.len,
            .class_names = class_names,
        },
        .owned_map = owned_map,
    };
}

test "csv loader handles numeric, missing, and categorical columns" {
    const allocator = std.testing.allocator;
    var cm = try CategoryMap.init(allocator, 2);
    defer cm.deinit();
    try std.testing.expectEqual(@as(f32, 1.5), try cm.encodeFeature(0, "1.5", true));
    try std.testing.expect(std.math.isNan(try cm.encodeFeature(0, "NA", true)));
    try std.testing.expectEqual(@as(f32, 0.0), try cm.encodeFeature(1, "cat", true));
    try std.testing.expectEqual(@as(f32, 1.0), try cm.encodeFeature(1, "dog", true));
    try std.testing.expectEqual(@as(f32, 0.0), try cm.encodeFeature(1, "cat", false));
}
