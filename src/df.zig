//! Pure-Zig columnar DataFrame with native CSV, Apache Parquet, Arrow IPC/Feather,
//! NumPy `.npy`, and `.npz` I/O (zero external Zig dependencies; self-contained
//! codecs vendored under `src/io/`).
//!
//! Provides core Pandas/Polars operations (`select`, `drop`, `rename`, `slice`,
//! `head`, `tail`, `filter`, `sortBy`, `groupByAgg`, `join`, `describe`,
//! `fillNullF64`, `dropNulls`, `formatTable`) and zero-friction bridging to
//! `csv.Table` (`toTable`) for all ztab classic ML & foundation models.

const std = @import("std");
const Allocator = std.mem.Allocator;
const csv = @import("csv.zig");

const parquet = @import("io/parquet.zig");
const arrow_ipc = @import("io/arrow_ipc.zig");
const ml = @import("io/ml.zig");

pub const DType = enum(u8) {
    f64 = 0,
    i64 = 1,
    bool_ = 2,
    str = 3,
};

pub const FilterOp = enum(u8) {
    eq = 0,
    ne = 1,
    lt = 2,
    le = 3,
    gt = 4,
    ge = 5,
    is_null = 6,
    not_null = 7,
};

pub const AggOp = enum(u8) {
    count = 0,
    sum = 1,
    mean = 2,
    min = 3,
    max = 4,
    std = 5,
};

pub const AggSpec = struct {
    col: []const u8,
    op: AggOp,
    alias: ?[]const u8 = null,
};

pub const JoinHow = enum(u8) {
    inner = 0,
    left = 1,
};

pub const ColumnValues = union(DType) {
    f64: []f64,
    i64: []i64,
    bool_: []bool,
    str: [][]u8,
};

pub const Column = struct {
    name: []u8,
    values: ColumnValues,
    /// Optional null mask (`true` = null). For `.f64`, NaN is also treated as null.
    nulls: ?[]bool = null,

    pub fn dtype(self: *const Column) DType {
        return std.meta.activeTag(self.values);
    }

    pub fn len(self: *const Column) usize {
        return switch (self.values) {
            inline else => |s| s.len,
        };
    }

    pub fn isNull(self: *const Column, row: usize) bool {
        if (self.nulls) |nm| {
            if (nm[row]) return true;
        }
        return switch (self.values) {
            .f64 => |s| std.math.isNan(s[row]),
            else => false,
        };
    }

    pub fn asF64(self: *const Column, row: usize) ?f64 {
        if (self.isNull(row)) return null;
        return switch (self.values) {
            .f64 => |s| s[row],
            .i64 => |s| @floatFromInt(s[row]),
            .bool_ => |s| if (s[row]) 1.0 else 0.0,
            .str => null,
        };
    }

    pub fn deinit(self: *Column, allocator: Allocator) void {
        allocator.free(self.name);
        switch (self.values) {
            .f64 => |s| allocator.free(s),
            .i64 => |s| allocator.free(s),
            .bool_ => |s| allocator.free(s),
            .str => |s| {
                for (s) |item| allocator.free(item);
                allocator.free(s);
            },
        }
        if (self.nulls) |nm| allocator.free(nm);
        self.* = undefined;
    }

    pub fn take(self: *const Column, allocator: Allocator, indices: []const usize) !Column {
        const n = indices.len;
        const name_copy = try allocator.dupe(u8, self.name);
        errdefer allocator.free(name_copy);

        const has_nulls = self.nulls != null;
        const out_nulls: ?[]bool = if (has_nulls) try allocator.alloc(bool, n) else null;
        errdefer if (out_nulls) |nm| allocator.free(nm);

        if (out_nulls) |nm| {
            const src_nm = self.nulls.?;
            for (indices, 0..) |ri, i| nm[i] = src_nm[ri];
        }

        const out_vals: ColumnValues = switch (self.values) {
            .f64 => |s| blk: {
                const dst = try allocator.alloc(f64, n);
                for (indices, 0..) |ri, i| dst[i] = s[ri];
                break :blk .{ .f64 = dst };
            },
            .i64 => |s| blk: {
                const dst = try allocator.alloc(i64, n);
                for (indices, 0..) |ri, i| dst[i] = s[ri];
                break :blk .{ .i64 = dst };
            },
            .bool_ => |s| blk: {
                const dst = try allocator.alloc(bool, n);
                for (indices, 0..) |ri, i| dst[i] = s[ri];
                break :blk .{ .bool_ = dst };
            },
            .str => |s| blk: {
                const dst = try allocator.alloc([]u8, n);
                var done: usize = 0;
                errdefer {
                    for (dst[0..done]) |item| allocator.free(item);
                    allocator.free(dst);
                }
                for (indices, 0..) |ri, i| {
                    dst[i] = try allocator.dupe(u8, s[ri]);
                    done += 1;
                }
                break :blk .{ .str = dst };
            },
        };
        return .{ .name = name_copy, .values = out_vals, .nulls = out_nulls };
    }

    pub fn clone(self: *const Column, allocator: Allocator) !Column {
        const n = self.len();
        const name_copy = try allocator.dupe(u8, self.name);
        errdefer allocator.free(name_copy);
        const out_nulls: ?[]bool = if (self.nulls) |nm| try allocator.dupe(bool, nm) else null;
        errdefer if (out_nulls) |nm| allocator.free(nm);
        const out_vals: ColumnValues = switch (self.values) {
            .f64 => |s| .{ .f64 = try allocator.dupe(f64, s) },
            .i64 => |s| .{ .i64 = try allocator.dupe(i64, s) },
            .bool_ => |s| .{ .bool_ = try allocator.dupe(bool, s) },
            .str => |s| blk: {
                const dst = try allocator.alloc([]u8, n);
                var done: usize = 0;
                errdefer {
                    for (dst[0..done]) |item| allocator.free(item);
                    allocator.free(dst);
                }
                for (s, 0..) |item, i| {
                    dst[i] = try allocator.dupe(u8, item);
                    done += 1;
                }
                break :blk .{ .str = dst };
            },
        };
        return .{ .name = name_copy, .values = out_vals, .nulls = out_nulls };
    }

    fn keyInto(self: *const Column, row: usize, buf: *std.ArrayList(u8), allocator: Allocator) ![]const u8 {
        buf.clearRetainingCapacity();
        if (self.isNull(row)) {
            try buf.appendSlice(allocator, "\x00__NULL__");
            return buf.items;
        }
        switch (self.values) {
            .str => |s| {
                try buf.append(allocator, 'S');
                try buf.appendSlice(allocator, s[row]);
            },
            .i64 => |s| {
                try buf.append(allocator, 'I');
                try buf.appendSlice(allocator, &std.mem.toBytes(s[row]));
            },
            .bool_ => |s| {
                try buf.append(allocator, if (s[row]) 'T' else 'F');
            },
            .f64 => |s| {
                try buf.append(allocator, 'D');
                const v: f64 = if (s[row] == 0.0) 0.0 else s[row];
                try buf.appendSlice(allocator, &std.mem.toBytes(@as(u64, @bitCast(v))));
            },
        }
        return buf.items;
    }

    fn takeOpt(self: *const Column, allocator: Allocator, indices: []const ?usize) !Column {
        const n = indices.len;
        const name_copy = try allocator.dupe(u8, self.name);
        errdefer allocator.free(name_copy);
        const nm = try allocator.alloc(bool, n);
        errdefer allocator.free(nm);
        var any_null = false;

        const out_vals: ColumnValues = switch (self.values) {
            .f64 => |s| blk: {
                const dst = try allocator.alloc(f64, n);
                for (indices, 0..) |opt_ri, i| {
                    if (opt_ri) |ri| {
                        dst[i] = s[ri];
                        const isn = self.isNull(ri);
                        nm[i] = isn;
                        if (isn) any_null = true;
                    } else {
                        dst[i] = std.math.nan(f64);
                        nm[i] = true;
                        any_null = true;
                    }
                }
                break :blk .{ .f64 = dst };
            },
            .i64 => |s| blk: {
                const dst = try allocator.alloc(i64, n);
                for (indices, 0..) |opt_ri, i| {
                    if (opt_ri) |ri| {
                        dst[i] = s[ri];
                        const isn = self.isNull(ri);
                        nm[i] = isn;
                        if (isn) any_null = true;
                    } else {
                        dst[i] = 0;
                        nm[i] = true;
                        any_null = true;
                    }
                }
                break :blk .{ .i64 = dst };
            },
            .bool_ => |s| blk: {
                const dst = try allocator.alloc(bool, n);
                for (indices, 0..) |opt_ri, i| {
                    if (opt_ri) |ri| {
                        dst[i] = s[ri];
                        const isn = self.isNull(ri);
                        nm[i] = isn;
                        if (isn) any_null = true;
                    } else {
                        dst[i] = false;
                        nm[i] = true;
                        any_null = true;
                    }
                }
                break :blk .{ .bool_ = dst };
            },
            .str => |s| blk: {
                const dst = try allocator.alloc([]u8, n);
                var done: usize = 0;
                errdefer {
                    for (dst[0..done]) |item| allocator.free(item);
                    allocator.free(dst);
                }
                for (indices, 0..) |opt_ri, i| {
                    if (opt_ri) |ri| {
                        dst[i] = try allocator.dupe(u8, s[ri]);
                        const isn = self.isNull(ri);
                        nm[i] = isn;
                        if (isn) any_null = true;
                    } else {
                        dst[i] = try allocator.dupe(u8, "");
                        nm[i] = true;
                        any_null = true;
                    }
                    done += 1;
                }
                break :blk .{ .str = dst };
            },
        };
        if (!any_null) {
            allocator.free(nm);
            return .{ .name = name_copy, .values = out_vals, .nulls = null };
        }
        return .{ .name = name_copy, .values = out_vals, .nulls = nm };
    }
};

fn readAllBytes(allocator: Allocator, path: []const u8) ![]u8 {
    var threaded = std.Io.Threaded.init_single_threaded;
    const io = threaded.io();
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    const size: usize = @intCast(st.size);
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

fn writeAllBytes(path: []const u8, data: []const u8) !void {
    var threaded = std.Io.Threaded.init_single_threaded;
    const io = threaded.io();
    const file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, data);
}

fn isMissingToken(tok: []const u8) bool {
    const t = std.mem.trim(u8, tok, " \t\r");
    return t.len == 0 or
        std.ascii.eqlIgnoreCase(t, "nan") or
        std.ascii.eqlIgnoreCase(t, "na") or
        std.ascii.eqlIgnoreCase(t, "null") or
        std.ascii.eqlIgnoreCase(t, "none") or
        std.mem.eql(u8, t, "?");
}

fn splitCsvRow(allocator: Allocator, line: []const u8, delim: u8) ![][]const u8 {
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

fn parseBoolToken(tok: []const u8) ?bool {
    if (std.ascii.eqlIgnoreCase(tok, "true")) return true;
    if (std.ascii.eqlIgnoreCase(tok, "false")) return false;
    return null;
}

fn unquoteField(tok: []const u8) []const u8 {
    const t = std.mem.trim(u8, tok, " \t\r");
    if (t.len >= 2 and t[0] == '"' and t[t.len - 1] == '"') {
        return t[1 .. t.len - 1];
    }
    return t;
}

fn validityToNulls(allocator: Allocator, validity: ?[]const bool, n: usize) !?[]bool {
    const val = validity orelse return null;
    var any_null = false;
    for (val[0..n]) |v| {
        if (!v) {
            any_null = true;
            break;
        }
    }
    if (!any_null) return null;
    const nm = try allocator.alloc(bool, n);
    for (0..n) |i| nm[i] = !val[i];
    return nm;
}

fn nullsToValidity(allocator: Allocator, col: *const Column) !?[]bool {
    var any_null = false;
    const n = col.len();
    for (0..n) |i| {
        if (col.isNull(i)) {
            any_null = true;
            break;
        }
    }
    if (!any_null) return null;
    const val = try allocator.alloc(bool, n);
    for (0..n) |i| val[i] = !col.isNull(i);
    return val;
}

fn lowerExt(buf: *[16]u8, path: []const u8) []const u8 {
    const ext = std.fs.path.extension(path);
    const len = @min(ext.len, buf.len);
    for (0..len) |i| buf[i] = std.ascii.toLower(ext[i]);
    return buf[0..len];
}

pub const DataFrame = struct {
    allocator: Allocator,
    columns: std.ArrayList(Column) = .empty,
    n_rows: usize = 0,

    pub fn init(allocator: Allocator) DataFrame {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *DataFrame) void {
        for (self.columns.items) |*c| c.deinit(self.allocator);
        self.columns.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn numRows(self: *const DataFrame) usize {
        return self.n_rows;
    }

    pub fn numCols(self: *const DataFrame) usize {
        return self.columns.items.len;
    }

    pub fn columnIndex(self: *const DataFrame, name: []const u8) ?usize {
        for (self.columns.items, 0..) |c, i| {
            if (std.mem.eql(u8, c.name, name)) return i;
        }
        return null;
    }

    pub fn column(self: *const DataFrame, name: []const u8) ?*const Column {
        const idx = self.columnIndex(name) orelse return null;
        return &self.columns.items[idx];
    }

    pub fn addColumn(self: *DataFrame, col: Column) !void {
        if (self.columns.items.len == 0) {
            self.n_rows = col.len();
        } else if (col.len() != self.n_rows) {
            return error.RowCountMismatch;
        }
        try self.columns.append(self.allocator, col);
    }

    pub fn clone(self: *const DataFrame) !DataFrame {
        var out = DataFrame.init(self.allocator);
        errdefer out.deinit();
        out.n_rows = self.n_rows;
        try out.columns.ensureTotalCapacity(self.allocator, self.columns.items.len);
        for (self.columns.items) |*c| {
            out.columns.appendAssumeCapacity(try c.clone(self.allocator));
        }
        return out;
    }

    // ========================================================================
    // Native I/O: CSV, Parquet, Arrow IPC/Feather, NumPy `.npy` / `.npz`
    // ========================================================================

    pub fn readAuto(allocator: Allocator, path: []const u8) !DataFrame {
        var ebuf: [16]u8 = undefined;
        const ext = lowerExt(&ebuf, path);
        if (std.mem.eql(u8, ext, ".parquet") or std.mem.eql(u8, ext, ".pq")) {
            return readParquet(allocator, path);
        } else if (std.mem.eql(u8, ext, ".arrow") or std.mem.eql(u8, ext, ".feather")) {
            return readArrow(allocator, path);
        } else if (std.mem.eql(u8, ext, ".npy")) {
            return readNpy(allocator, path, "f");
        } else if (std.mem.eql(u8, ext, ".npz")) {
            return readNpz(allocator, path, null);
        } else {
            return readCsv(allocator, path);
        }
    }

    pub fn readCsv(allocator: Allocator, path: []const u8) !DataFrame {
        const raw = try readAllBytes(allocator, path);
        defer allocator.free(raw);
        return parseCsvSlice(allocator, raw);
    }

    pub fn parseCsvSlice(allocator: Allocator, raw: []const u8) !DataFrame {
        var lines: std.ArrayList([]const u8) = .empty;
        defer lines.deinit(allocator);
        var it = std.mem.splitScalar(u8, raw, '\n');
        while (it.next()) |line_raw| {
            const line = std.mem.trimEnd(u8, line_raw, "\r");
            if (line.len > 0) try lines.append(allocator, line);
        }
        if (lines.items.len == 0) return error.EmptyCsv;

        const delim: u8 = if (std.mem.indexOfScalar(u8, lines.items[0], '\t') != null) '\t' else ',';
        const header = try splitCsvRow(allocator, lines.items[0], delim);
        defer allocator.free(header);
        const n_cols = header.len;
        const n_rows = lines.items.len - 1;

        var raw_cols = try allocator.alloc([][]const u8, n_cols);
        defer {
            for (raw_cols) |rc| allocator.free(rc);
            allocator.free(raw_cols);
        }
        for (0..n_cols) |c| raw_cols[c] = try allocator.alloc([]const u8, n_rows);

        for (0..n_rows) |r| {
            const fields = try splitCsvRow(allocator, lines.items[r + 1], delim);
            defer allocator.free(fields);
            for (0..n_cols) |c| {
                raw_cols[c][r] = if (c < fields.len) unquoteField(fields[c]) else "";
            }
        }

        var df = DataFrame.init(allocator);
        errdefer df.deinit();
        df.n_rows = n_rows;

        for (0..n_cols) |c| {
            const cname = try allocator.dupe(u8, unquoteField(header[c]));
            errdefer allocator.free(cname);
            const vals = raw_cols[c];

            var all_i64 = true;
            var all_f64 = true;
            var all_bool = true;
            var non_null: usize = 0;
            var any_null = false;

            for (vals) |tok| {
                if (isMissingToken(tok)) {
                    any_null = true;
                    continue;
                }
                non_null += 1;
                if (all_i64) {
                    _ = std.fmt.parseInt(i64, tok, 10) catch {
                        all_i64 = false;
                    };
                }
                if (all_f64) {
                    _ = std.fmt.parseFloat(f64, tok) catch {
                        all_f64 = false;
                    };
                }
                if (all_bool and parseBoolToken(tok) == null) all_bool = false;
            }

            if (non_null > 0 and all_i64) {
                const dst = try allocator.alloc(i64, n_rows);
                const nm: ?[]bool = if (any_null) try allocator.alloc(bool, n_rows) else null;
                for (vals, 0..) |tok, r| {
                    if (isMissingToken(tok)) {
                        dst[r] = 0;
                        nm.?[r] = true;
                    } else {
                        dst[r] = std.fmt.parseInt(i64, tok, 10) catch 0;
                        if (nm) |m| m[r] = false;
                    }
                }
                try df.columns.append(allocator, .{ .name = cname, .values = .{ .i64 = dst }, .nulls = nm });
            } else if (non_null > 0 and all_f64) {
                const dst = try allocator.alloc(f64, n_rows);
                const nm: ?[]bool = if (any_null) try allocator.alloc(bool, n_rows) else null;
                for (vals, 0..) |tok, r| {
                    if (isMissingToken(tok)) {
                        dst[r] = std.math.nan(f64);
                        nm.?[r] = true;
                    } else {
                        dst[r] = std.fmt.parseFloat(f64, tok) catch std.math.nan(f64);
                        if (nm) |m| m[r] = std.math.isNan(dst[r]);
                    }
                }
                try df.columns.append(allocator, .{ .name = cname, .values = .{ .f64 = dst }, .nulls = nm });
            } else if (non_null > 0 and all_bool) {
                const dst = try allocator.alloc(bool, n_rows);
                const nm: ?[]bool = if (any_null) try allocator.alloc(bool, n_rows) else null;
                for (vals, 0..) |tok, r| {
                    if (isMissingToken(tok)) {
                        dst[r] = false;
                        nm.?[r] = true;
                    } else {
                        dst[r] = parseBoolToken(tok) orelse false;
                        if (nm) |m| m[r] = false;
                    }
                }
                try df.columns.append(allocator, .{ .name = cname, .values = .{ .bool_ = dst }, .nulls = nm });
            } else {
                const dst = try allocator.alloc([]u8, n_rows);
                var done: usize = 0;
                errdefer {
                    for (dst[0..done]) |s| allocator.free(s);
                    allocator.free(dst);
                }
                const nm: ?[]bool = if (any_null) try allocator.alloc(bool, n_rows) else null;
                errdefer if (nm) |m| allocator.free(m);
                for (vals, 0..) |tok, r| {
                    if (isMissingToken(tok)) {
                        dst[r] = try allocator.dupe(u8, "");
                        nm.?[r] = true;
                    } else {
                        dst[r] = try allocator.dupe(u8, tok);
                        if (nm) |m| m[r] = false;
                    }
                    done += 1;
                }
                try df.columns.append(allocator, .{ .name = cname, .values = .{ .str = dst }, .nulls = nm });
            }
        }
        return df;
    }

    pub fn writeCsv(self: *const DataFrame, path: []const u8) !void {
        var out: std.Io.Writer.Allocating = .init(self.allocator);
        defer out.deinit();
        const w = &out.writer;
        for (self.columns.items, 0..) |c, ci| {
            if (ci > 0) try w.writeByte(',');
            try w.writeAll(c.name);
        }
        try w.writeByte('\n');
        for (0..self.n_rows) |r| {
            for (self.columns.items, 0..) |c, ci| {
                if (ci > 0) try w.writeByte(',');
                if (c.isNull(r)) continue;
                switch (c.values) {
                    .f64 => |s| try w.print("{d}", .{s[r]}),
                    .i64 => |s| try w.print("{d}", .{s[r]}),
                    .bool_ => |s| try w.writeAll(if (s[r]) "true" else "false"),
                    .str => |s| {
                        const need_q = std.mem.indexOfAny(u8, s[r], ",\"\n\r") != null;
                        if (need_q) {
                            try w.writeByte('"');
                            try w.writeAll(s[r]);
                            try w.writeByte('"');
                        } else {
                            try w.writeAll(s[r]);
                        }
                    },
                }
            }
            try w.writeByte('\n');
        }
        try writeAllBytes(path, out.written());
    }

    pub fn readParquet(allocator: Allocator, path: []const u8) !DataFrame {
        const bytes = try readAllBytes(allocator, path);
        defer allocator.free(bytes);
        return readParquetSlice(allocator, bytes);
    }

    pub fn readParquetSlice(allocator: Allocator, bytes: []const u8) !DataFrame {
        var pf = try parquet.ParquetFile.openSlice(allocator, bytes);
        defer pf.deinit();

        var df = DataFrame.init(allocator);
        errdefer df.deinit();
        df.n_rows = pf.numRows();
        const leaves = pf.columns();

        for (leaves, 0..) |leaf, ci| {
            var cd = try pf.readColumn(ci);
            defer cd.deinit();
            const n = cd.len();
            const cname = try allocator.dupe(u8, leaf.name);
            errdefer allocator.free(cname);
            const nm = try validityToNulls(allocator, cd.validity, n);
            errdefer if (nm) |m| allocator.free(m);

            switch (cd.values) {
                .float => |s| {
                    const dst = try allocator.alloc(f64, n);
                    for (0..n) |i| dst[i] = @floatCast(s[i]);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .f64 = dst }, .nulls = nm });
                },
                .double => |s| {
                    const dst = try allocator.dupe(f64, s);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .f64 = dst }, .nulls = nm });
                },
                .int32 => |s| {
                    const dst = try allocator.alloc(i64, n);
                    for (0..n) |i| dst[i] = @intCast(s[i]);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .i64 = dst }, .nulls = nm });
                },
                .int64 => |s| {
                    const dst = try allocator.dupe(i64, s);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .i64 = dst }, .nulls = nm });
                },
                .boolean => |s| {
                    const dst = try allocator.dupe(bool, s);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .bool_ = dst }, .nulls = nm });
                },
                .byte_array, .fixed_len_byte_array => |s| {
                    const dst = try allocator.alloc([]u8, n);
                    var done: usize = 0;
                    errdefer {
                        for (dst[0..done]) |item| allocator.free(item);
                        allocator.free(dst);
                    }
                    for (0..n) |i| {
                        dst[i] = try allocator.dupe(u8, s[i]);
                        done += 1;
                    }
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .str = dst }, .nulls = nm });
                },
                .int96 => {
                    allocator.free(cname);
                    if (nm) |m| allocator.free(m);
                    return error.UnsupportedParquetType;
                },
            }
        }
        return df;
    }

    pub fn writeParquet(self: *const DataFrame, path: []const u8, codec: parquet.metadata.CompressionCodec) !void {
        const specs = try self.allocator.alloc(parquet.writer.ColumnSpec, self.columns.items.len);
        defer self.allocator.free(specs);
        var val_bufs = try self.allocator.alloc(?[]bool, self.columns.items.len);
        defer {
            for (val_bufs) |vb| if (vb) |b| self.allocator.free(b);
            self.allocator.free(val_bufs);
        }
        var str_views = try self.allocator.alloc(?[][]const u8, self.columns.items.len);
        defer {
            for (str_views) |sv| if (sv) |b| self.allocator.free(b);
            self.allocator.free(str_views);
        }
        for (self.columns.items, 0..) |*c, i| {
            val_bufs[i] = try nullsToValidity(self.allocator, c);
            str_views[i] = null;
            const vals: parquet.writer.ColumnValues = switch (c.values) {
                .f64 => |s| .{ .double = s },
                .i64 => |s| .{ .int64 = s },
                .bool_ => |s| .{ .boolean = s },
                .str => |s| blk: {
                    const view = try self.allocator.alloc([]const u8, s.len);
                    for (s, 0..) |item, r| view[r] = item;
                    str_views[i] = view;
                    break :blk .{ .string = view };
                },
            };
            specs[i] = .{ .name = c.name, .values = vals, .validity = val_bufs[i] };
        }

        var out: std.Io.Writer.Allocating = .init(self.allocator);
        defer out.deinit();
        try parquet.writeTable(self.allocator, &out.writer, specs, .{
            .codec = codec,
            .created_by = "ztab",
        });
        try writeAllBytes(path, out.written());
    }

    pub fn readArrow(allocator: Allocator, path: []const u8) !DataFrame {
        const bytes = try readAllBytes(allocator, path);
        defer allocator.free(bytes);
        return readArrowSlice(allocator, bytes);
    }

    pub fn readArrowSlice(allocator: Allocator, bytes: []const u8) !DataFrame {
        var af = try arrow_ipc.ArrowFile.openSlice(allocator, bytes);
        defer af.deinit();

        var df = DataFrame.init(allocator);
        errdefer df.deinit();
        df.n_rows = af.total_rows;

        for (af.fields, 0..) |field, ci| {
            var cd = try af.readColumn(ci);
            defer cd.deinit();
            const n = af.total_rows;
            const cname = try allocator.dupe(u8, field.name);
            errdefer allocator.free(cname);
            const nm = try validityToNulls(allocator, cd.validity, n);
            errdefer if (nm) |m| allocator.free(m);

            switch (cd.values) {
                .float32 => |s| {
                    const dst = try allocator.alloc(f64, n);
                    for (0..n) |i| dst[i] = @floatCast(s[i]);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .f64 = dst }, .nulls = nm });
                },
                .float64 => |s| {
                    const dst = try allocator.dupe(f64, s);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .f64 = dst }, .nulls = nm });
                },
                .int8 => |s| {
                    const dst = try allocator.alloc(i64, n);
                    for (0..n) |i| dst[i] = @intCast(s[i]);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .i64 = dst }, .nulls = nm });
                },
                .int16 => |s| {
                    const dst = try allocator.alloc(i64, n);
                    for (0..n) |i| dst[i] = @intCast(s[i]);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .i64 = dst }, .nulls = nm });
                },
                .int32 => |s| {
                    const dst = try allocator.alloc(i64, n);
                    for (0..n) |i| dst[i] = @intCast(s[i]);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .i64 = dst }, .nulls = nm });
                },
                .int64 => |s| {
                    const dst = try allocator.dupe(i64, s);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .i64 = dst }, .nulls = nm });
                },
                .uint8 => |s| {
                    const dst = try allocator.alloc(i64, n);
                    for (0..n) |i| dst[i] = @intCast(s[i]);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .i64 = dst }, .nulls = nm });
                },
                .uint16 => |s| {
                    const dst = try allocator.alloc(i64, n);
                    for (0..n) |i| dst[i] = @intCast(s[i]);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .i64 = dst }, .nulls = nm });
                },
                .uint32 => |s| {
                    const dst = try allocator.alloc(i64, n);
                    for (0..n) |i| dst[i] = @intCast(s[i]);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .i64 = dst }, .nulls = nm });
                },
                .uint64 => |s| {
                    const dst = try allocator.alloc(i64, n);
                    for (0..n) |i| dst[i] = @intCast(@min(s[i], @as(u64, std.math.maxInt(i64))));
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .i64 = dst }, .nulls = nm });
                },
                .boolean => |s| {
                    const dst = try allocator.dupe(bool, s);
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .bool_ = dst }, .nulls = nm });
                },
                .utf8, .binary, .fixed_size_binary => |s| {
                    const dst = try allocator.alloc([]u8, n);
                    var done: usize = 0;
                    errdefer {
                        for (dst[0..done]) |item| allocator.free(item);
                        allocator.free(dst);
                    }
                    for (0..n) |i| {
                        dst[i] = try allocator.dupe(u8, s[i]);
                        done += 1;
                    }
                    try df.columns.append(allocator, .{ .name = cname, .values = .{ .str = dst }, .nulls = nm });
                },
            }
        }
        return df;
    }

    pub fn readNpy(allocator: Allocator, path: []const u8, col_prefix: []const u8) !DataFrame {
        const bytes = try readAllBytes(allocator, path);
        defer allocator.free(bytes);
        return readNpySlice(allocator, bytes, col_prefix);
    }

    pub fn readNpySlice(allocator: Allocator, bytes: []const u8, col_prefix: []const u8) !DataFrame {
        const view = try ml.npy.parse(bytes);
        const shape = view.shapeSlice();
        if (shape.len == 0 or shape.len > 2) return error.UnsupportedNpyShape;
        const n_rows = shape[0];
        const n_cols = if (shape.len == 2) shape[1] else 1;
        const is_f = view.fortran_order;

        var df = DataFrame.init(allocator);
        errdefer df.deinit();
        df.n_rows = n_rows;

        const elem_is_int = std.mem.eql(u8, view.descr, "<i4") or std.mem.eql(u8, view.descr, "<i8");
        for (0..n_cols) |c| {
            var nbuf: [64]u8 = undefined;
            const cname = try allocator.dupe(u8, std.fmt.bufPrint(&nbuf, "{s}{d}", .{ col_prefix, c }) catch "col");
            errdefer allocator.free(cname);
            if (elem_is_int) {
                const dst = try allocator.alloc(i64, n_rows);
                for (0..n_rows) |r| {
                    const idx = if (is_f) c * n_rows + r else r * n_cols + c;
                    if (std.mem.eql(u8, view.descr, "<i4")) {
                        dst[r] = @intCast(std.mem.readInt(i32, view.data[idx * 4 ..][0..4], .little));
                    } else {
                        dst[r] = std.mem.readInt(i64, view.data[idx * 8 ..][0..8], .little);
                    }
                }
                try df.columns.append(allocator, .{ .name = cname, .values = .{ .i64 = dst } });
            } else {
                const dst = try allocator.alloc(f64, n_rows);
                for (0..n_rows) |r| {
                    const idx = if (is_f) c * n_rows + r else r * n_cols + c;
                    if (std.mem.eql(u8, view.descr, "<f4")) {
                        const v: f32 = @bitCast(std.mem.readInt(u32, view.data[idx * 4 ..][0..4], .little));
                        dst[r] = @floatCast(v);
                    } else if (std.mem.eql(u8, view.descr, "<f8")) {
                        dst[r] = @bitCast(std.mem.readInt(u64, view.data[idx * 8 ..][0..8], .little));
                    } else {
                        allocator.free(dst);
                        return error.UnsupportedNpyDType;
                    }
                }
                try df.columns.append(allocator, .{ .name = cname, .values = .{ .f64 = dst } });
            }
        }
        return df;
    }

    pub fn readNpz(allocator: Allocator, path: []const u8, array_name: ?[]const u8) !DataFrame {
        const bytes = try readAllBytes(allocator, path);
        defer allocator.free(bytes);
        var arc = try ml.zip.open(allocator, bytes);
        defer arc.deinit(allocator);
        if (arc.entries.len == 0) return error.EmptyNpz;

        var chosen: ml.zip.Entry = arc.entries[0];
        if (array_name) |aname| {
            var nbuf: [128]u8 = undefined;
            const target = if (std.mem.endsWith(u8, aname, ".npy")) aname else std.fmt.bufPrint(&nbuf, "{s}.npy", .{aname}) catch aname;
            chosen = arc.find(target) orelse return error.NpzEntryNotFound;
        }
        const entry_bytes = try chosen.readAlloc(allocator, 512 * 1024 * 1024);
        defer allocator.free(entry_bytes);
        return readNpySlice(allocator, entry_bytes, "f");
    }

    pub fn writeNpyF32(self: *const DataFrame, path: []const u8) !void {
        const n_cols = self.columns.items.len;
        const dense = try self.allocator.alloc(f32, self.n_rows * n_cols);
        defer self.allocator.free(dense);
        for (0..self.n_rows) |r| {
            for (self.columns.items, 0..) |*c, ci| {
                dense[r * n_cols + ci] = if (c.asF64(r)) |v| @floatCast(v) else std.math.nan(f32);
            }
        }
        var out: std.Io.Writer.Allocating = .init(self.allocator);
        defer out.deinit();
        const shape = [_]usize{ self.n_rows, n_cols };
        try ml.npy.writeTyped(f32, &out.writer, &shape, dense);
        try writeAllBytes(path, out.written());
    }

    // ========================================================================
    // Pandas / Polars Core Operations
    // ========================================================================

    pub fn select(self: *const DataFrame, col_names: []const []const u8) !DataFrame {
        var out = DataFrame.init(self.allocator);
        errdefer out.deinit();
        out.n_rows = self.n_rows;
        for (col_names) |name| {
            const c = self.column(name) orelse return error.ColumnNotFound;
            try out.columns.append(self.allocator, try c.clone(self.allocator));
        }
        return out;
    }

    pub fn drop(self: *const DataFrame, col_names: []const []const u8) !DataFrame {
        var out = DataFrame.init(self.allocator);
        errdefer out.deinit();
        out.n_rows = self.n_rows;
        for (self.columns.items) |*c| {
            var skip = false;
            for (col_names) |d| {
                if (std.mem.eql(u8, c.name, d)) {
                    skip = true;
                    break;
                }
            }
            if (!skip) try out.columns.append(self.allocator, try c.clone(self.allocator));
        }
        return out;
    }

    pub fn rename(self: *DataFrame, old_name: []const u8, new_name: []const u8) !void {
        const idx = self.columnIndex(old_name) orelse return error.ColumnNotFound;
        const copy = try self.allocator.dupe(u8, new_name);
        self.allocator.free(self.columns.items[idx].name);
        self.columns.items[idx].name = copy;
    }

    pub fn take(self: *const DataFrame, indices: []const usize) !DataFrame {
        var out = DataFrame.init(self.allocator);
        errdefer out.deinit();
        out.n_rows = indices.len;
        try out.columns.ensureTotalCapacity(self.allocator, self.columns.items.len);
        for (self.columns.items) |*c| {
            out.columns.appendAssumeCapacity(try c.take(self.allocator, indices));
        }
        return out;
    }

    pub fn slice(self: *const DataFrame, offset: usize, count: usize) !DataFrame {
        const start = @min(offset, self.n_rows);
        const end = @min(start + count, self.n_rows);
        const idx = try self.allocator.alloc(usize, end - start);
        defer self.allocator.free(idx);
        for (0..end - start) |i| idx[i] = start + i;
        return self.take(idx);
    }

    pub fn head(self: *const DataFrame, n: usize) !DataFrame {
        return self.slice(0, n);
    }

    pub fn tail(self: *const DataFrame, n: usize) !DataFrame {
        const start = if (n >= self.n_rows) 0 else self.n_rows - n;
        return self.slice(start, self.n_rows - start);
    }

    pub fn withColumnF64(self: *DataFrame, name: []const u8, vals: []const f64, nulls: ?[]const bool) !void {
        if (self.columns.items.len > 0 and vals.len != self.n_rows) return error.RowCountMismatch;
        const nm: ?[]bool = if (nulls) |b| try self.allocator.dupe(bool, b) else null;
        errdefer if (nm) |m| self.allocator.free(m);
        const copy = try self.allocator.dupe(f64, vals);
        errdefer self.allocator.free(copy);
        if (self.columnIndex(name)) |idx| {
            const cname = self.columns.items[idx].name;
            const kept = try self.allocator.dupe(u8, cname);
            self.columns.items[idx].deinit(self.allocator);
            self.columns.items[idx] = .{ .name = kept, .values = .{ .f64 = copy }, .nulls = nm };
        } else {
            const cname = try self.allocator.dupe(u8, name);
            try self.addColumn(.{ .name = cname, .values = .{ .f64 = copy }, .nulls = nm });
        }
    }

    pub fn fillNullF64(self: *DataFrame, col_name: []const u8, fill_val: f64) !void {
        const idx = self.columnIndex(col_name) orelse return error.ColumnNotFound;
        var col = &self.columns.items[idx];
        switch (col.values) {
            .f64 => |s| {
                for (0..s.len) |r| {
                    if (col.isNull(r)) s[r] = fill_val;
                }
                if (col.nulls) |nm| {
                    self.allocator.free(nm);
                    col.nulls = null;
                }
            },
            .i64 => |s| {
                if (col.nulls) |nm| {
                    const iv: i64 = @intFromFloat(@round(fill_val));
                    for (0..s.len) |r| {
                        if (nm[r]) s[r] = iv;
                    }
                    self.allocator.free(nm);
                    col.nulls = null;
                }
            },
            else => return error.IncompatibleDType,
        }
    }

    pub fn dropNulls(self: *const DataFrame) !DataFrame {
        var keep: std.ArrayList(usize) = .empty;
        defer keep.deinit(self.allocator);
        for (0..self.n_rows) |r| {
            var ok = true;
            for (self.columns.items) |*c| {
                if (c.isNull(r)) {
                    ok = false;
                    break;
                }
            }
            if (ok) try keep.append(self.allocator, r);
        }
        return self.take(keep.items);
    }

    pub fn filterMask(self: *const DataFrame, mask: []const bool) !DataFrame {
        if (mask.len != self.n_rows) return error.RowCountMismatch;
        var keep: std.ArrayList(usize) = .empty;
        defer keep.deinit(self.allocator);
        for (mask, 0..) |m, r| {
            if (m) try keep.append(self.allocator, r);
        }
        return self.take(keep.items);
    }

    pub fn filterF64(self: *const DataFrame, col_name: []const u8, op: FilterOp, val: f64) !DataFrame {
        const col = self.column(col_name) orelse return error.ColumnNotFound;
        var keep: std.ArrayList(usize) = .empty;
        defer keep.deinit(self.allocator);
        for (0..self.n_rows) |r| {
            const is_n = col.isNull(r);
            const pass = switch (op) {
                .is_null => is_n,
                .not_null => !is_n,
                else => blk: {
                    const v = col.asF64(r) orelse break :blk false;
                    break :blk switch (op) {
                        .eq => v == val,
                        .ne => v != val,
                        .lt => v < val,
                        .le => v <= val,
                        .gt => v > val,
                        .ge => v >= val,
                        else => false,
                    };
                },
            };
            if (pass) try keep.append(self.allocator, r);
        }
        return self.take(keep.items);
    }

    pub fn filterStr(self: *const DataFrame, col_name: []const u8, op: FilterOp, val: []const u8) !DataFrame {
        const col = self.column(col_name) orelse return error.ColumnNotFound;
        const strs = switch (col.values) {
            .str => |s| s,
            else => return error.IncompatibleDType,
        };
        var keep: std.ArrayList(usize) = .empty;
        defer keep.deinit(self.allocator);
        for (0..self.n_rows) |r| {
            const is_n = col.isNull(r);
            const pass = switch (op) {
                .is_null => is_n,
                .not_null => !is_n,
                .eq => !is_n and std.mem.eql(u8, strs[r], val),
                .ne => !is_n and !std.mem.eql(u8, strs[r], val),
                else => false,
            };
            if (pass) try keep.append(self.allocator, r);
        }
        return self.take(keep.items);
    }

    pub fn sortBy(self: *const DataFrame, col_name: []const u8, descending: bool) !DataFrame {
        const col = self.column(col_name) orelse return error.ColumnNotFound;
        const idx = try self.allocator.alloc(usize, self.n_rows);
        defer self.allocator.free(idx);
        for (0..self.n_rows) |i| idx[i] = i;

        const Ctx = struct { col: *const Column, desc: bool };
        std.mem.sort(usize, idx, Ctx{ .col = col, .desc = descending }, struct {
            fn lt(ctx: Ctx, a: usize, b: usize) bool {
                const na = ctx.col.isNull(a);
                const nb = ctx.col.isNull(b);
                if (na != nb) return !na; // nulls always last
                if (na and nb) return a < b;
                const ord: std.math.Order = switch (ctx.col.values) {
                    .f64 => |s| std.math.order(s[a], s[b]),
                    .i64 => |s| std.math.order(s[a], s[b]),
                    .bool_ => |s| std.math.order(@intFromBool(s[a]), @intFromBool(s[b])),
                    .str => |s| std.mem.order(u8, s[a], s[b]),
                };
                if (ord == .eq) return a < b;
                return if (ctx.desc) ord == .gt else ord == .lt;
            }
        }.lt);
        return self.take(idx);
    }

    pub fn groupByAgg(self: *const DataFrame, key_col_name: []const u8, aggs: []const AggSpec) !DataFrame {
        const key_col = self.column(key_col_name) orelse return error.ColumnNotFound;
        var val_cols = try self.allocator.alloc(*const Column, aggs.len);
        defer self.allocator.free(val_cols);
        for (aggs, 0..) |a, i| val_cols[i] = self.column(a.col) orelse return error.ColumnNotFound;

        var map: std.StringHashMapUnmanaged(usize) = .empty;
        defer {
            var it = map.keyIterator();
            while (it.next()) |k| self.allocator.free(k.*);
            map.deinit(self.allocator);
        }
        var first_rows: std.ArrayList(usize) = .empty;
        defer first_rows.deinit(self.allocator);
        var groups: std.ArrayList(std.ArrayList(usize)) = .empty;
        defer {
            for (groups.items) |*g| g.deinit(self.allocator);
            groups.deinit(self.allocator);
        }

        var kbuf: std.ArrayList(u8) = .empty;
        defer kbuf.deinit(self.allocator);

        for (0..self.n_rows) |r| {
            const key = try key_col.keyInto(r, &kbuf, self.allocator);
            if (map.get(key)) |gid| {
                try groups.items[gid].append(self.allocator, r);
            } else {
                const owned = try self.allocator.dupe(u8, key);
                const gid = groups.items.len;
                try map.put(self.allocator, owned, gid);
                try first_rows.append(self.allocator, r);
                try groups.append(self.allocator, .empty);
                try groups.items[gid].append(self.allocator, r);
            }
        }

        var out = DataFrame.init(self.allocator);
        errdefer out.deinit();
        try out.addColumn(try key_col.take(self.allocator, first_rows.items));

        const ng = groups.items.len;
        for (aggs, 0..) |spec, ai| {
            const vc = val_cols[ai];
            const dst = try self.allocator.alloc(f64, ng);
            var nbuf: [128]u8 = undefined;
            const out_name = if (spec.alias) |al|
                al
            else
                std.fmt.bufPrint(&nbuf, "{s}_{s}", .{ spec.col, @tagName(spec.op) }) catch spec.col;
            const cname = try self.allocator.dupe(u8, out_name);

            for (groups.items, 0..) |g, gid| {
                var cnt: usize = 0;
                var sum: f64 = 0.0;
                var mn: f64 = std.math.inf(f64);
                var mx: f64 = -std.math.inf(f64);
                for (g.items) |r| {
                    if (spec.op == .count) {
                        if (!vc.isNull(r)) cnt += 1;
                        continue;
                    }
                    const v = vc.asF64(r) orelse continue;
                    cnt += 1;
                    sum += v;
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                dst[gid] = switch (spec.op) {
                    .count => @floatFromInt(cnt),
                    .sum => sum,
                    .mean => if (cnt > 0) sum / @as(f64, @floatFromInt(cnt)) else std.math.nan(f64),
                    .min => if (cnt > 0) mn else std.math.nan(f64),
                    .max => if (cnt > 0) mx else std.math.nan(f64),
                    .std => blk: {
                        if (cnt <= 1) break :blk 0.0;
                        const mean = sum / @as(f64, @floatFromInt(cnt));
                        var vs: f64 = 0.0;
                        for (g.items) |r| {
                            const v = vc.asF64(r) orelse continue;
                            const d = v - mean;
                            vs += d * d;
                        }
                        break :blk @sqrt(vs / @as(f64, @floatFromInt(cnt - 1)));
                    },
                };
            }
            try out.addColumn(.{ .name = cname, .values = .{ .f64 = dst } });
        }
        return out;
    }

    pub fn join(self: *const DataFrame, right: *const DataFrame, left_key_name: []const u8, right_key_name: []const u8, how: JoinHow) !DataFrame {
        const lk = self.column(left_key_name) orelse return error.ColumnNotFound;
        const rk = right.column(right_key_name) orelse return error.ColumnNotFound;

        var rmap: std.StringHashMapUnmanaged(std.ArrayList(usize)) = .empty;
        defer {
            var it = rmap.iterator();
            while (it.next()) |e| {
                self.allocator.free(e.key_ptr.*);
                e.value_ptr.deinit(self.allocator);
            }
            rmap.deinit(self.allocator);
        }
        var kbuf: std.ArrayList(u8) = .empty;
        defer kbuf.deinit(self.allocator);

        for (0..right.n_rows) |rr| {
            const key = try rk.keyInto(rr, &kbuf, self.allocator);
            if (rmap.getPtr(key)) |list| {
                try list.append(self.allocator, rr);
            } else {
                const owned = try self.allocator.dupe(u8, key);
                var list: std.ArrayList(usize) = .empty;
                try list.append(self.allocator, rr);
                try rmap.put(self.allocator, owned, list);
            }
        }

        var l_idx: std.ArrayList(usize) = .empty;
        defer l_idx.deinit(self.allocator);
        var r_idx: std.ArrayList(?usize) = .empty;
        defer r_idx.deinit(self.allocator);

        for (0..self.n_rows) |lr| {
            const key = try lk.keyInto(lr, &kbuf, self.allocator);
            if (rmap.get(key)) |list| {
                for (list.items) |rr| {
                    try l_idx.append(self.allocator, lr);
                    try r_idx.append(self.allocator, rr);
                }
            } else if (how == .left) {
                try l_idx.append(self.allocator, lr);
                try r_idx.append(self.allocator, null);
            }
        }

        var out = DataFrame.init(self.allocator);
        errdefer out.deinit();
        out.n_rows = l_idx.items.len;

        for (self.columns.items) |*c| {
            try out.columns.append(self.allocator, try c.take(self.allocator, l_idx.items));
        }
        for (right.columns.items) |*c| {
            if (std.mem.eql(u8, c.name, right_key_name)) continue;
            var new_col = try c.takeOpt(self.allocator, r_idx.items);
            if (out.columnIndex(new_col.name) != null) {
                var nbuf: [160]u8 = undefined;
                const renamed = try self.allocator.dupe(u8, std.fmt.bufPrint(&nbuf, "{s}_right", .{new_col.name}) catch new_col.name);
                self.allocator.free(new_col.name);
                new_col.name = renamed;
            }
            try out.columns.append(self.allocator, new_col);
        }
        return out;
    }

    pub fn describe(self: *const DataFrame) !DataFrame {
        var out = DataFrame.init(self.allocator);
        errdefer out.deinit();
        var num_cols: std.ArrayList(*const Column) = .empty;
        defer num_cols.deinit(self.allocator);
        for (self.columns.items) |*c| {
            if (c.dtype() != .str) try num_cols.append(self.allocator, c);
        }
        const m = num_cols.items.len;
        const names = try self.allocator.alloc([]u8, m);
        const counts = try self.allocator.alloc(f64, m);
        const nulls_arr = try self.allocator.alloc(f64, m);
        const means = try self.allocator.alloc(f64, m);
        const stds = try self.allocator.alloc(f64, m);
        const mins = try self.allocator.alloc(f64, m);
        const p25 = try self.allocator.alloc(f64, m);
        const p50 = try self.allocator.alloc(f64, m);
        const p75 = try self.allocator.alloc(f64, m);
        const maxs = try self.allocator.alloc(f64, m);

        var vals: std.ArrayList(f64) = .empty;
        defer vals.deinit(self.allocator);
        for (num_cols.items, 0..) |c, i| {
            names[i] = try self.allocator.dupe(u8, c.name);
            vals.clearRetainingCapacity();
            var null_cnt: usize = 0;
            var sum: f64 = 0.0;
            for (0..self.n_rows) |r| {
                if (c.asF64(r)) |v| {
                    try vals.append(self.allocator, v);
                    sum += v;
                } else {
                    null_cnt += 1;
                }
            }
            const cnt = vals.items.len;
            counts[i] = @floatFromInt(cnt);
            nulls_arr[i] = @floatFromInt(null_cnt);
            if (cnt == 0) {
                means[i] = std.math.nan(f64);
                stds[i] = std.math.nan(f64);
                mins[i] = std.math.nan(f64);
                p25[i] = std.math.nan(f64);
                p50[i] = std.math.nan(f64);
                p75[i] = std.math.nan(f64);
                maxs[i] = std.math.nan(f64);
                continue;
            }
            const mean = sum / @as(f64, @floatFromInt(cnt));
            means[i] = mean;
            var vs: f64 = 0.0;
            for (vals.items) |v| {
                const d = v - mean;
                vs += d * d;
            }
            stds[i] = if (cnt > 1) @sqrt(vs / @as(f64, @floatFromInt(cnt - 1))) else 0.0;
            std.mem.sort(f64, vals.items, {}, std.sort.asc(f64));
            mins[i] = vals.items[0];
            maxs[i] = vals.items[cnt - 1];
            p25[i] = quantileSorted(vals.items, 0.25);
            p50[i] = quantileSorted(vals.items, 0.50);
            p75[i] = quantileSorted(vals.items, 0.75);
        }

        out.n_rows = m;
        try out.columns.append(self.allocator, .{ .name = try self.allocator.dupe(u8, "column"), .values = .{ .str = names } });
        try out.columns.append(self.allocator, .{ .name = try self.allocator.dupe(u8, "count"), .values = .{ .f64 = counts } });
        try out.columns.append(self.allocator, .{ .name = try self.allocator.dupe(u8, "nulls"), .values = .{ .f64 = nulls_arr } });
        try out.columns.append(self.allocator, .{ .name = try self.allocator.dupe(u8, "mean"), .values = .{ .f64 = means } });
        try out.columns.append(self.allocator, .{ .name = try self.allocator.dupe(u8, "std"), .values = .{ .f64 = stds } });
        try out.columns.append(self.allocator, .{ .name = try self.allocator.dupe(u8, "min"), .values = .{ .f64 = mins } });
        try out.columns.append(self.allocator, .{ .name = try self.allocator.dupe(u8, "p25"), .values = .{ .f64 = p25 } });
        try out.columns.append(self.allocator, .{ .name = try self.allocator.dupe(u8, "p50"), .values = .{ .f64 = p50 } });
        try out.columns.append(self.allocator, .{ .name = try self.allocator.dupe(u8, "p75"), .values = .{ .f64 = p75 } });
        try out.columns.append(self.allocator, .{ .name = try self.allocator.dupe(u8, "max"), .values = .{ .f64 = maxs } });
        return out;
    }

    pub fn formatTable(self: *const DataFrame, allocator: Allocator, max_rows: usize) ![]u8 {
        var out: std.Io.Writer.Allocating = .init(allocator);
        defer out.deinit();
        const w = &out.writer;
        const show = @min(self.n_rows, max_rows);
        try w.print("DataFrame({d} rows x {d} cols)\n", .{ self.n_rows, self.columns.items.len });
        for (self.columns.items, 0..) |c, ci| {
            if (ci > 0) try w.writeAll(" | ");
            try w.print("{s}({s})", .{ c.name, @tagName(c.dtype()) });
        }
        try w.writeByte('\n');
        for (0..show) |r| {
            for (self.columns.items, 0..) |c, ci| {
                if (ci > 0) try w.writeAll(" | ");
                if (c.isNull(r)) {
                    try w.writeAll("null");
                } else switch (c.values) {
                    .f64 => |s| try w.print("{d:.4}", .{s[r]}),
                    .i64 => |s| try w.print("{d}", .{s[r]}),
                    .bool_ => |s| try w.writeAll(if (s[r]) "true" else "false"),
                    .str => |s| try w.writeAll(s[r]),
                }
            }
            try w.writeByte('\n');
        }
        if (self.n_rows > show) try w.print("... ({d} more rows)\n", .{self.n_rows - show});
        return out.toOwnedSlice();
    }

    /// Convert directly into `csv.Table` (`x: []f32`, `y: ?[]f32`) for all ztab ML & foundation models.
    pub fn toTable(
        self: *const DataFrame,
        target_col: ?[]const u8,
        cat_map: ?*csv.CategoryMap,
        is_classification: bool,
        allow_new_categories: bool,
    ) !struct { table: csv.Table, owned_map: ?csv.CategoryMap } {
        const allocator = self.allocator;
        var target_idx: ?usize = null;
        if (target_col) |tc| target_idx = self.columnIndex(tc);

        const n_feat = if (target_idx != null) self.columns.items.len - 1 else self.columns.items.len;
        const feat_cols = try allocator.alloc(usize, n_feat);
        defer allocator.free(feat_cols);
        const feat_names = try allocator.alloc([]u8, n_feat);
        var fi: usize = 0;
        for (self.columns.items, 0..) |c, ci| {
            if (target_idx != null and ci == target_idx.?) continue;
            feat_cols[fi] = ci;
            feat_names[fi] = try allocator.dupe(u8, c.name);
            fi += 1;
        }

        var owned_map: ?csv.CategoryMap = null;
        const cmap: *csv.CategoryMap = if (cat_map) |m| m else blk: {
            owned_map = try csv.CategoryMap.init(allocator, n_feat);
            break :blk &owned_map.?;
        };
        errdefer if (owned_map) |*m| m.deinit();

        const x = try allocator.alloc(f32, self.n_rows * n_feat);
        errdefer allocator.free(x);
        var str_buf: [64]u8 = undefined;
        for (feat_cols, 0..) |ci, col_i| {
            const c = &self.columns.items[ci];
            for (0..self.n_rows) |r| {
                const dst = &x[r * n_feat + col_i];
                if (c.isNull(r)) {
                    dst.* = std.math.nan(f32);
                } else switch (c.values) {
                    .f64 => |s| dst.* = @floatCast(s[r]),
                    .i64 => |s| dst.* = @floatFromInt(s[r]),
                    .bool_ => |s| dst.* = if (s[r]) 1.0 else 0.0,
                    .str => |s| dst.* = try cmap.encodeFeature(col_i, s[r], allow_new_categories),
                }
            }
        }

        var y: ?[]f32 = null;
        if (target_idx) |ti| {
            const tc = &self.columns.items[ti];
            const ya = try allocator.alloc(f32, self.n_rows);
            errdefer allocator.free(ya);
            for (0..self.n_rows) |r| {
                if (tc.isNull(r)) {
                    ya[r] = std.math.nan(f32);
                } else if (is_classification) {
                    const tok: []const u8 = switch (tc.values) {
                        .str => |s| s[r],
                        .i64 => |s| std.fmt.bufPrint(&str_buf, "{d}", .{s[r]}) catch "0",
                        .bool_ => |s| if (s[r]) "1" else "0",
                        .f64 => |s| std.fmt.bufPrint(&str_buf, "{d}", .{s[r]}) catch "0",
                    };
                    ya[r] = try cmap.encodeClass(tok, allow_new_categories);
                } else {
                    ya[r] = if (tc.asF64(r)) |v| @floatCast(v) else std.math.nan(f32);
                }
            }
            y = ya;
        }

        var class_names: [][]u8 = &.{};
        if (is_classification and cmap.class_names.items.len > 0) {
            if (cat_map == null) {
                const nc = cmap.class_names.items.len;
                var all_num = true;
                for (cmap.class_names.items) |cn| {
                    _ = std.fmt.parseFloat(f64, cn) catch {
                        all_num = false;
                        break;
                    };
                }
                const order = try allocator.alloc(usize, nc);
                defer allocator.free(order);
                for (0..nc) |i| order[i] = i;
                const SortCtx = struct { names: [][]u8, numeric: bool };
                std.mem.sort(usize, order, SortCtx{ .names = cmap.class_names.items, .numeric = all_num }, struct {
                    fn lt(ctx: SortCtx, a: usize, b: usize) bool {
                        if (ctx.numeric) {
                            const fa = std.fmt.parseFloat(f64, ctx.names[a]) catch 0.0;
                            const fb = std.fmt.parseFloat(f64, ctx.names[b]) catch 0.0;
                            return fa < fb;
                        }
                        return std.mem.lessThan(u8, ctx.names[a], ctx.names[b]);
                    }
                }.lt);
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
                            const oid: usize = @intFromFloat(@round(v.*));
                            if (oid < nc) v.* = @floatFromInt(old_to_new[oid]);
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
                .n_rows = self.n_rows,
                .n_features = n_feat,
                .feature_names = feat_names,
                .x = x,
                .y = y,
                .n_classes = class_names.len,
                .class_names = class_names,
            },
            .owned_map = owned_map,
        };
    }
};

fn quantileSorted(sorted: []const f64, q: f64) f64 {
    if (sorted.len == 0) return std.math.nan(f64);
    if (sorted.len == 1) return sorted[0];
    const pos = q * @as(f64, @floatFromInt(sorted.len - 1));
    const lo: usize = @intFromFloat(@floor(pos));
    const hi: usize = @min(lo + 1, sorted.len - 1);
    const frac = pos - @as(f64, @floatFromInt(lo));
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "dataframe csv, filter, sort, groupby, join, describe, toTable" {
    const allocator = std.testing.allocator;
    const csv_text =
        \\grp,x,y
        \\b,3.0,10
        \\a,1.0,20
        \\b,5.0,30
        \\a,2.0,40
        \\
    ;
    var df = try DataFrame.parseCsvSlice(allocator, csv_text);
    defer df.deinit();
    try std.testing.expectEqual(@as(usize, 4), df.numRows());
    try std.testing.expectEqual(@as(usize, 3), df.numCols());
    try std.testing.expectEqual(DType.str, df.column("grp").?.dtype());
    try std.testing.expectEqual(DType.f64, df.column("x").?.dtype());
    try std.testing.expectEqual(DType.i64, df.column("y").?.dtype());

    var filtered = try df.filterF64("x", .ge, 2.5);
    defer filtered.deinit();
    try std.testing.expectEqual(@as(usize, 2), filtered.numRows());

    var sorted = try df.sortBy("x", true);
    defer sorted.deinit();
    try std.testing.expectEqual(@as(f64, 5.0), sorted.column("x").?.values.f64[0]);

    var grouped = try df.groupByAgg("grp", &.{
        .{ .col = "x", .op = .mean },
        .{ .col = "y", .op = .sum },
        .{ .col = "x", .op = .count },
    });
    defer grouped.deinit();
    try std.testing.expectEqual(@as(usize, 2), grouped.numRows());
    try std.testing.expectEqualStrings("b", grouped.column("grp").?.values.str[0]);
    try std.testing.expect(@abs(grouped.column("x_mean").?.values.f64[0] - 4.0) < 1e-12);
    try std.testing.expect(@abs(grouped.column("y_sum").?.values.f64[1] - 60.0) < 1e-12);

    var right = try DataFrame.parseCsvSlice(allocator, "grp,label\na,alpha\n");
    defer right.deinit();
    var joined_inner = try df.join(&right, "grp", "grp", .inner);
    defer joined_inner.deinit();
    try std.testing.expectEqual(@as(usize, 2), joined_inner.numRows());
    var joined_left = try df.join(&right, "grp", "grp", .left);
    defer joined_left.deinit();
    try std.testing.expectEqual(@as(usize, 4), joined_left.numRows());
    try std.testing.expect(joined_left.column("label").?.isNull(0));
    try std.testing.expect(!joined_left.column("label").?.isNull(1));

    var desc = try df.describe();
    defer desc.deinit();
    try std.testing.expectEqual(@as(usize, 2), desc.numRows());

    var tbl = try df.toTable("grp", null, true, true);
    defer tbl.table.deinit();
    defer if (tbl.owned_map) |*m| m.deinit();
    try std.testing.expectEqual(@as(usize, 2), tbl.table.n_features);
    try std.testing.expectEqual(@as(usize, 2), tbl.table.n_classes);
}

test "dataframe parquet and npy roundtrip" {
    const allocator = std.testing.allocator;
    var df = try DataFrame.parseCsvSlice(allocator, "a,b,c\n1,2.5,foo\n2,3.5,bar\n");
    defer df.deinit();

    const pq_path = "/tmp/ztab_df_test.parquet";
    const npy_path = "/tmp/ztab_df_test.npy";
    defer {
        var th = std.Io.Threaded.init_single_threaded;
        std.Io.Dir.cwd().deleteFile(th.io(), pq_path) catch {};
        std.Io.Dir.cwd().deleteFile(th.io(), npy_path) catch {};
    }
    try df.writeParquet(pq_path, .snappy);
    var df2 = try DataFrame.readParquet(allocator, pq_path);
    defer df2.deinit();
    try std.testing.expectEqual(@as(usize, 2), df2.numRows());
    try std.testing.expectEqual(@as(i64, 2), df2.column("a").?.values.i64[1]);
    try std.testing.expectEqual(@as(f64, 3.5), df2.column("b").?.values.f64[1]);
    try std.testing.expectEqualStrings("bar", df2.column("c").?.values.str[1]);

    try df.writeNpyF32(npy_path);
    var df3 = try DataFrame.readNpy(allocator, npy_path, "x");
    defer df3.deinit();
    try std.testing.expectEqual(@as(usize, 2), df3.numRows());
    try std.testing.expectEqual(@as(usize, 3), df3.numCols());
    try std.testing.expectEqual(@as(f64, 2.5), df3.column("x1").?.values.f64[0]);
}
