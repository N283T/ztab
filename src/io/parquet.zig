//! Pure-Zig, zero-dependency Apache Parquet reader and writer.
//!
//! Supports:
//! - Footer metadata & schema inspection (`FileMetaData`, `LeafColumn`, key-value metadata)
//! - Column projection (read only the columns and row groups you need)
//! - Compression codecs: `UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`, `LZ4_RAW` (bounded allocation)
//! - Page formats: `DataPage` (v1), `DataPageV2`, and `DictionaryPage`
//! - Encodings: `PLAIN`, `RLE_DICTIONARY` / `PLAIN_DICTIONARY`, `RLE`,
//!   `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`,
//!   `BYTE_STREAM_SPLIT`
//! - Physical types: `BOOLEAN`, `INT32`, `INT64`, `INT96`, `FLOAT`, `DOUBLE`,
//!   `BYTE_ARRAY`, `FIXED_LEN_BYTE_ARRAY` with nullable validity masks
//! - Repeated (list) columns via `def_levels` / `rep_levels` and `listRowOffsets`
//! - Pure-Zig Parquet table writer (`writer.writeTable`) with `UNCOMPRESSED`/`SNAPPY`/`GZIP`/`LZ4_RAW`
//!
//! Slice API (`openSlice`, `writeTable`) is WASM-safe.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const thrift = @import("parquet/thrift.zig");
pub const metadata = @import("parquet/metadata.zig");
pub const encoding = @import("parquet/encoding.zig");
pub const writer = @import("parquet/writer.zig");
pub const writeTable = writer.writeTable;

const snappy = @import("snappy.zig");
const gzip = @import("gzip.zig");
const zstd = @import("zstd.zig");
const lz4 = @import("lz4.zig");

pub const Error = error{
    NotParquet,
    CorruptFooter,
    CorruptPage,
    PageTooLarge,
    UnsupportedCodec,
    UnsupportedEncoding,
    InvalidColumnIndex,
    InvalidRowGroupIndex,
    MissingDictionary,
    InvalidDictionaryIndex,
    OpenFailed,
    ReadFailed,
    FileTooLarge,
} || metadata.Error || encoding.Error || snappy.Error || gzip.Error || zstd.Error || lz4.Error;

/// Default per-page decompression bound (256 MiB).
pub const default_max_page_size: usize = 256 * 1024 * 1024;

/// Decoded typed column values. Owns its backing buffers via an internal arena.
pub const ColumnData = struct {
    arena: std.heap.ArenaAllocator,
    values: Values,
    /// Present when the column is optional (`max_def_level > 0`).
    /// `validity[i] == true` means entry `i` has a non-null leaf value (`def_level == max_def_level`).
    validity: ?[]bool = null,
    /// Present when `max_def_level > 0`. Exact per-entry definition levels.
    def_levels: ?[]u16 = null,
    /// Present for repeated (list) columns (`max_rep_level > 0`).
    /// `rep_levels[i] == 0` marks the start of a new top-level row.
    rep_levels: ?[]u16 = null,
    max_def_level: u16 = 0,
    max_rep_level: u16 = 0,

    pub const Values = union(enum) {
        boolean: []bool,
        int32: []i32,
        int64: []i64,
        int96: [][12]u8,
        float: []f32,
        double: []f64,
        byte_array: [][]const u8,
        fixed_len_byte_array: [][]const u8,
    };

    pub fn deinit(self: *ColumnData) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn len(self: *const ColumnData) usize {
        return switch (self.values) {
            inline else => |s| s.len,
        };
    }

    pub fn isNull(self: *const ColumnData, idx: usize) bool {
        if (self.validity) |v| return !v[idx];
        return false;
    }

    /// For a 1-level repeated (list) column, compute `[row_start, row_end)` offsets
    /// into the flat entry arrays (`values` / `validity` / `def_levels`) for each top-level row.
    /// Caller owns the returned slice of length `num_rows + 1`.
    pub fn listRowOffsets(self: *const ColumnData, allocator: Allocator) Allocator.Error![]usize {
        var offs: std.ArrayList(usize) = .empty;
        errdefer offs.deinit(allocator);
        if (self.rep_levels) |reps| {
            for (reps, 0..) |r, i| {
                if (r == 0) try offs.append(allocator, i);
            }
            try offs.append(allocator, reps.len);
        } else {
            const n = self.len();
            try offs.ensureTotalCapacity(allocator, n + 1);
            for (0..n + 1) |i| offs.appendAssumeCapacity(i);
        }
        return offs.toOwnedSlice(allocator);
    }
};

/// Opened Parquet file handle. Borrows `data` (or owns it when opened via `openFile`).
pub const ParquetFile = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    data: []const u8,
    owned_data: ?[]u8 = null,
    meta: metadata.FileMetaData,
    max_page_size: usize = default_max_page_size,

    /// Open a Parquet buffer already in memory. WASM-safe.
    pub fn openSlice(allocator: Allocator, data: []const u8) Error!ParquetFile {
        if (data.len < 12) return error.NotParquet;
        if (!std.mem.eql(u8, data[0..4], "PAR1")) return error.NotParquet;
        if (!std.mem.eql(u8, data[data.len - 4 ..], "PAR1")) return error.NotParquet;

        const footer_len: usize = std.mem.readInt(u32, data[data.len - 8 ..][0..4], .little);
        if (footer_len > data.len - 12) return error.CorruptFooter;
        const footer_bytes = data[data.len - 8 - footer_len .. data.len - 8];

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const meta = try metadata.parseFileMetaData(arena.allocator(), footer_bytes);

        return .{
            .allocator = allocator,
            .arena = arena,
            .data = data,
            .owned_data = null,
            .meta = meta,
        };
    }

    /// Read a Parquet file from disk into memory and open it.
    pub fn openFile(allocator: Allocator, io: std.Io, path: []const u8, max_file_size: usize) Error!ParquetFile {
        const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return error.OpenFailed;
        defer file.close(io);

        var file_buf: [64 * 1024]u8 = undefined;
        var fr = file.reader(io, &file_buf);
        var out: std.Io.Writer.Allocating = .init(allocator);
        errdefer out.deinit();
        var limited = fr.interface.limited(.limited(max_file_size + 1), &.{});
        const n = limited.interface.streamRemaining(&out.writer) catch |err| switch (err) {
            error.WriteFailed => return error.OutOfMemory,
            error.ReadFailed => return error.ReadFailed,
        };
        if (n > max_file_size) return error.FileTooLarge;
        const owned = try out.toOwnedSlice();
        errdefer allocator.free(owned);

        var pf = try openSlice(allocator, owned);
        pf.owned_data = owned;
        return pf;
    }

    pub fn deinit(self: *ParquetFile) void {
        self.arena.deinit();
        if (self.owned_data) |buf| self.allocator.free(buf);
        self.* = undefined;
    }

    pub fn numRows(self: *const ParquetFile) usize {
        return std.math.cast(usize, self.meta.num_rows) orelse 0;
    }

    pub fn numRowGroups(self: *const ParquetFile) usize {
        return self.meta.row_groups.len;
    }

    pub fn numColumns(self: *const ParquetFile) usize {
        return self.meta.leaf_columns.len;
    }

    pub fn columns(self: *const ParquetFile) []const metadata.LeafColumn {
        return self.meta.leaf_columns;
    }

    pub fn createdBy(self: *const ParquetFile) ?[]const u8 {
        return self.meta.created_by;
    }

    pub fn keyValueMetadata(self: *const ParquetFile) []const metadata.KeyValue {
        return self.meta.key_value_metadata;
    }

    /// Find a leaf column index by exact path or leaf name.
    pub fn findColumn(self: *const ParquetFile, name: []const u8) ?usize {
        for (self.meta.leaf_columns, 0..) |col, i| {
            if (std.mem.eql(u8, col.path, name) or std.mem.eql(u8, col.name, name)) return i;
        }
        return null;
    }

    /// Read a single column from a specific row group (column projection).
    pub fn readRowGroupColumn(self: *const ParquetFile, row_group_idx: usize, col_idx: usize) Error!ColumnData {
        if (row_group_idx >= self.meta.row_groups.len) return error.InvalidRowGroupIndex;
        if (col_idx >= self.meta.leaf_columns.len) return error.InvalidColumnIndex;

        const leaf = self.meta.leaf_columns[col_idx];
        const rg = self.meta.row_groups[row_group_idx];
        if (col_idx >= rg.columns.len) return error.InvalidColumnIndex;
        const cc = rg.columns[col_idx];
        const cm = cc.meta_data orelse return error.CorruptFooter;

        const total_entries: usize = std.math.cast(usize, cm.num_values) orelse return error.CorruptFooter;

        var out_arena = std.heap.ArenaAllocator.init(self.allocator);
        errdefer out_arena.deinit();
        const aa = out_arena.allocator();

        var col_data = try initColumnData(aa, leaf.physical_type, total_entries, leaf.max_def_level, leaf.max_rep_level);
        try self.decodeColumnChunk(aa, leaf, cm, &col_data, 0);
        col_data.arena = out_arena;
        return col_data;
    }

    /// Read a single column across all row groups concatenated into one `ColumnData`.
    pub fn readColumn(self: *const ParquetFile, col_idx: usize) Error!ColumnData {
        if (col_idx >= self.meta.leaf_columns.len) return error.InvalidColumnIndex;
        const leaf = self.meta.leaf_columns[col_idx];

        var total_entries: usize = 0;
        for (self.meta.row_groups) |rg| {
            if (col_idx >= rg.columns.len) return error.InvalidColumnIndex;
            const cm = rg.columns[col_idx].meta_data orelse return error.CorruptFooter;
            const n = std.math.cast(usize, cm.num_values) orelse return error.CorruptFooter;
            total_entries = std.math.add(usize, total_entries, n) catch return error.CorruptFooter;
        }

        var out_arena = std.heap.ArenaAllocator.init(self.allocator);
        errdefer out_arena.deinit();
        const aa = out_arena.allocator();

        var col_data = try initColumnData(aa, leaf.physical_type, total_entries, leaf.max_def_level, leaf.max_rep_level);
        var row_offset: usize = 0;
        for (self.meta.row_groups) |rg| {
            const cm = rg.columns[col_idx].meta_data orelse return error.CorruptFooter;
            const n = std.math.cast(usize, cm.num_values) orelse return error.CorruptFooter;
            try self.decodeColumnChunk(aa, leaf, cm, &col_data, row_offset);
            row_offset += n;
        }
        col_data.arena = out_arena;
        return col_data;
    }

    /// Convenience wrapper: look up column by name/path and read across all row groups.
    pub fn readColumnByName(self: *const ParquetFile, name: []const u8) Error!ColumnData {
        const idx = self.findColumn(name) orelse return error.InvalidColumnIndex;
        return self.readColumn(idx);
    }

    fn decodeColumnChunk(
        self: *const ParquetFile,
        aa: Allocator,
        leaf: metadata.LeafColumn,
        cm: metadata.ColumnMetaData,
        col_data: *ColumnData,
        base_row: usize,
    ) Error!void {
        const start_off_i64: i64 = if (cm.dictionary_page_offset) |doff|
            if (doff > 0 and doff < cm.data_page_offset) doff else cm.data_page_offset
        else
            cm.data_page_offset;

        const start_off = std.math.cast(usize, start_off_i64) orelse return error.CorruptPage;
        const comp_total = std.math.cast(usize, cm.total_compressed_size) orelse return error.CorruptPage;
        const chunk_end = std.math.add(usize, start_off, comp_total) catch return error.CorruptPage;
        if (chunk_end > self.data.len) return error.CorruptPage;

        const target_values = std.math.cast(usize, cm.num_values) orelse return error.CorruptPage;
        var values_read: usize = 0;
        var pos: usize = start_off;

        var dict: ?Dictionary = null;
        defer if (dict) |*d| d.deinit(self.allocator);

        while (values_read < target_values and pos < chunk_end) {
            const parsed = try metadata.parsePageHeader(self.data[pos..chunk_end]);
            pos += parsed.consumed;
            const ph = parsed.header;

            const comp_sz = std.math.cast(usize, ph.compressed_page_size) orelse return error.CorruptPage;
            const uncomp_sz = std.math.cast(usize, ph.uncompressed_page_size) orelse return error.CorruptPage;
            if (comp_sz > chunk_end - pos) return error.CorruptPage;
            if (uncomp_sz > self.max_page_size) return error.PageTooLarge;
            const raw_page = self.data[pos .. pos + comp_sz];
            pos += comp_sz;

            switch (ph.page_type) {
                .dictionary_page => {
                    const dh = ph.dictionary_page_header orelse return error.CorruptPage;
                    const count = std.math.cast(usize, dh.num_values) orelse return error.CorruptPage;
                    const payload = try decompressPage(self.allocator, cm.codec, raw_page, uncomp_sz, self.max_page_size);
                    defer if (payload.owned) self.allocator.free(payload.bytes);

                    if (dict) |*old| old.deinit(self.allocator);
                    dict = try decodeDictionary(self.allocator, aa, leaf, payload.bytes, count);
                },
                .data_page => {
                    const dh = ph.data_page_header orelse return error.CorruptPage;
                    const page_vals = std.math.cast(usize, dh.num_values) orelse return error.CorruptPage;
                    if (page_vals > target_values - values_read) return error.CorruptPage;

                    const payload = try decompressPage(self.allocator, cm.codec, raw_page, uncomp_sz, self.max_page_size);
                    defer if (payload.owned) self.allocator.free(payload.bytes);

                    var ppos: usize = 0;
                    // Repetition levels (v1: 4-byte LE byte length + RLE/bit-packed stream).
                    if (leaf.max_rep_level > 0) {
                        if (payload.bytes.len - ppos < 4) return error.CorruptPage;
                        const rep_byte_len: usize = std.mem.readInt(u32, payload.bytes[ppos..][0..4], .little);
                        ppos += 4;
                        if (rep_byte_len > payload.bytes.len - ppos) return error.CorruptPage;
                        const rep_u32 = try self.allocator.alloc(u32, page_vals);
                        defer self.allocator.free(rep_u32);
                        const bw = encoding.bitWidthForMax(leaf.max_rep_level);
                        _ = try encoding.decodeRleBitPacked(payload.bytes[ppos .. ppos + rep_byte_len], bw, rep_u32);
                        ppos += rep_byte_len;
                        const rep_dst = col_data.rep_levels.?[base_row + values_read .. base_row + values_read + page_vals];
                        for (rep_u32, rep_dst) |rl, *out_rl| out_rl.* = @intCast(rl);
                    }
                    // Definition levels (v1: 4-byte LE byte length followed by RLE/bit-packed stream).
                    var non_null_count: usize = page_vals;
                    if (leaf.max_def_level > 0) {
                        if (payload.bytes.len - ppos < 4) return error.CorruptPage;
                        const def_byte_len: usize = std.mem.readInt(u32, payload.bytes[ppos..][0..4], .little);
                        ppos += 4;
                        if (def_byte_len > payload.bytes.len - ppos) return error.CorruptPage;
                        const def_levels = try self.allocator.alloc(u32, page_vals);
                        defer self.allocator.free(def_levels);
                        const bw = encoding.bitWidthForMax(leaf.max_def_level);
                        _ = try encoding.decodeRleBitPacked(payload.bytes[ppos .. ppos + def_byte_len], bw, def_levels);
                        ppos += def_byte_len;

                        const val_slice = col_data.validity.?[base_row + values_read .. base_row + values_read + page_vals];
                        const def_dst = col_data.def_levels.?[base_row + values_read .. base_row + values_read + page_vals];
                        non_null_count = 0;
                        for (def_levels, val_slice, def_dst) |dl, *is_valid, *out_dl| {
                            out_dl.* = @intCast(dl);
                            const ok = (dl == leaf.max_def_level);
                            is_valid.* = ok;
                            if (ok) non_null_count += 1;
                        }
                    }

                    try decodePageValues(
                        self.allocator,
                        aa,
                        leaf,
                        dh.encoding,
                        payload.bytes[ppos..],
                        if (dict) |*d| d else null,
                        col_data,
                        base_row + values_read,
                        page_vals,
                        non_null_count,
                    );
                    values_read += page_vals;
                },
                .data_page_v2 => {
                    const dh = ph.data_page_header_v2 orelse return error.CorruptPage;
                    const page_vals = std.math.cast(usize, dh.num_values) orelse return error.CorruptPage;
                    if (page_vals > target_values - values_read) return error.CorruptPage;

                    const rep_len = std.math.cast(usize, dh.repetition_levels_byte_length) orelse return error.CorruptPage;
                    const def_len = std.math.cast(usize, dh.definition_levels_byte_length) orelse return error.CorruptPage;
                    const levels_total = std.math.add(usize, rep_len, def_len) catch return error.CorruptPage;
                    if (levels_total > raw_page.len) return error.CorruptPage;

                    if (leaf.max_rep_level > 0) {
                        const rep_bytes = raw_page[0..rep_len];
                        const rep_u32 = try self.allocator.alloc(u32, page_vals);
                        defer self.allocator.free(rep_u32);
                        const bw = encoding.bitWidthForMax(leaf.max_rep_level);
                        _ = try encoding.decodeRleBitPacked(rep_bytes, bw, rep_u32);
                        const rep_dst = col_data.rep_levels.?[base_row + values_read .. base_row + values_read + page_vals];
                        for (rep_u32, rep_dst) |rl, *out_rl| out_rl.* = @intCast(rl);
                    }

                    var non_null_count: usize = page_vals;
                    if (leaf.max_def_level > 0) {
                        const def_bytes = raw_page[rep_len .. rep_len + def_len];
                        const def_levels = try self.allocator.alloc(u32, page_vals);
                        defer self.allocator.free(def_levels);
                        const bw = encoding.bitWidthForMax(leaf.max_def_level);
                        _ = try encoding.decodeRleBitPacked(def_bytes, bw, def_levels);

                        const val_slice = col_data.validity.?[base_row + values_read .. base_row + values_read + page_vals];
                        const def_dst = col_data.def_levels.?[base_row + values_read .. base_row + values_read + page_vals];
                        non_null_count = 0;
                        for (def_levels, val_slice, def_dst) |dl, *is_valid, *out_dl| {
                            out_dl.* = @intCast(dl);
                            const ok = (dl == leaf.max_def_level);
                            is_valid.* = ok;
                            if (ok) non_null_count += 1;
                        }
                    }

                    const val_comp = raw_page[levels_total..];
                    const val_uncomp_sz = if (uncomp_sz >= levels_total) uncomp_sz - levels_total else return error.CorruptPage;
                    const codec: metadata.CompressionCodec = if (dh.is_compressed) cm.codec else .uncompressed;
                    const payload = try decompressPage(self.allocator, codec, val_comp, val_uncomp_sz, self.max_page_size);
                    defer if (payload.owned) self.allocator.free(payload.bytes);

                    try decodePageValues(
                        self.allocator,
                        aa,
                        leaf,
                        dh.encoding,
                        payload.bytes,
                        if (dict) |*d| d else null,
                        col_data,
                        base_row + values_read,
                        page_vals,
                        non_null_count,
                    );
                    values_read += page_vals;
                },
                else => {
                    // Index pages or unknown pages are skipped.
                },
            }
        }
    }
};

const PagePayload = struct {
    bytes: []const u8,
    owned: bool,
};

fn decompressPage(
    allocator: Allocator,
    codec: metadata.CompressionCodec,
    raw: []const u8,
    expected_uncompressed: usize,
    max_page_size: usize,
) Error!PagePayload {
    const limit = @min(max_page_size, @max(expected_uncompressed, 1) + 64);
    return switch (codec) {
        .uncompressed => .{ .bytes = raw, .owned = false },
        .snappy => .{ .bytes = try snappy.decompressSlice(allocator, raw, limit), .owned = true },
        .gzip => .{ .bytes = try gzip.decompressSlice(allocator, raw, limit), .owned = true },
        .zstd => .{ .bytes = try zstd.decompressSlice(allocator, raw, limit), .owned = true },
        .lz4_raw => .{ .bytes = try lz4.decompressBlock(allocator, raw, expected_uncompressed, max_page_size), .owned = true },
        else => error.UnsupportedCodec,
    };
}

fn initColumnData(aa: Allocator, pt: metadata.PhysicalType, n: usize, max_def_level: u16, max_rep_level: u16) Error!ColumnData {
    const nullable = max_def_level > 0;
    const validity: ?[]bool = if (nullable) blk: {
        const v = try aa.alloc(bool, n);
        @memset(v, true);
        break :blk v;
    } else null;
    const def_levels: ?[]u16 = if (max_def_level > 0) blk: {
        const d = try aa.alloc(u16, n);
        @memset(d, max_def_level);
        break :blk d;
    } else null;
    const rep_levels: ?[]u16 = if (max_rep_level > 0) blk: {
        const r = try aa.alloc(u16, n);
        @memset(r, 0);
        break :blk r;
    } else null;

    const values: ColumnData.Values = switch (pt) {
        .boolean => blk: {
            const s = try aa.alloc(bool, n);
            @memset(s, false);
            break :blk .{ .boolean = s };
        },
        .int32 => blk: {
            const s = try aa.alloc(i32, n);
            @memset(s, 0);
            break :blk .{ .int32 = s };
        },
        .int64 => blk: {
            const s = try aa.alloc(i64, n);
            @memset(s, 0);
            break :blk .{ .int64 = s };
        },
        .int96 => blk: {
            const s = try aa.alloc([12]u8, n);
            @memset(s, @splat(0));
            break :blk .{ .int96 = s };
        },
        .float => blk: {
            const s = try aa.alloc(f32, n);
            @memset(s, 0);
            break :blk .{ .float = s };
        },
        .double => blk: {
            const s = try aa.alloc(f64, n);
            @memset(s, 0);
            break :blk .{ .double = s };
        },
        .byte_array => blk: {
            const s = try aa.alloc([]const u8, n);
            @memset(s, "");
            break :blk .{ .byte_array = s };
        },
        .fixed_len_byte_array => blk: {
            const s = try aa.alloc([]const u8, n);
            @memset(s, "");
            break :blk .{ .fixed_len_byte_array = s };
        },
        else => return error.CorruptFooter,
    };

    return .{
        .arena = undefined,
        .values = values,
        .validity = validity,
        .def_levels = def_levels,
        .rep_levels = rep_levels,
        .max_def_level = max_def_level,
        .max_rep_level = max_rep_level,
    };
}

const Dictionary = union(enum) {
    int32: []i32,
    int64: []i64,
    int96: [][12]u8,
    float: []f32,
    double: []f64,
    byte_array: [][]const u8,
    fixed_len_byte_array: [][]const u8,

    fn deinit(self: *Dictionary, allocator: Allocator) void {
        switch (self.*) {
            inline else => |s| allocator.free(s),
        }
    }
};

fn decodeDictionary(
    scratch: Allocator,
    aa: Allocator,
    leaf: metadata.LeafColumn,
    bytes: []const u8,
    count: usize,
) Error!Dictionary {
    return switch (leaf.physical_type) {
        .int32 => blk: {
            if (bytes.len < count * 4) return error.CorruptPage;
            const out = try scratch.alloc(i32, count);
            for (0..count) |i| out[i] = std.mem.readInt(i32, bytes[i * 4 ..][0..4], .little);
            break :blk .{ .int32 = out };
        },
        .int64 => blk: {
            if (bytes.len < count * 8) return error.CorruptPage;
            const out = try scratch.alloc(i64, count);
            for (0..count) |i| out[i] = std.mem.readInt(i64, bytes[i * 8 ..][0..8], .little);
            break :blk .{ .int64 = out };
        },
        .int96 => blk: {
            if (bytes.len < count * 12) return error.CorruptPage;
            const out = try scratch.alloc([12]u8, count);
            for (0..count) |i| out[i] = bytes[i * 12 ..][0..12].*;
            break :blk .{ .int96 = out };
        },
        .float => blk: {
            if (bytes.len < count * 4) return error.CorruptPage;
            const out = try scratch.alloc(f32, count);
            for (0..count) |i| out[i] = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
            break :blk .{ .float = out };
        },
        .double => blk: {
            if (bytes.len < count * 8) return error.CorruptPage;
            const out = try scratch.alloc(f64, count);
            for (0..count) |i| out[i] = @bitCast(std.mem.readInt(u64, bytes[i * 8 ..][0..8], .little));
            break :blk .{ .double = out };
        },
        .byte_array => blk: {
            const out = try scratch.alloc([]const u8, count);
            errdefer scratch.free(out);
            var pos: usize = 0;
            for (0..count) |i| {
                if (bytes.len - pos < 4) return error.CorruptPage;
                const n: usize = std.mem.readInt(u32, bytes[pos..][0..4], .little);
                pos += 4;
                if (n > bytes.len - pos) return error.CorruptPage;
                out[i] = try aa.dupe(u8, bytes[pos .. pos + n]);
                pos += n;
            }
            break :blk .{ .byte_array = out };
        },
        .fixed_len_byte_array => blk: {
            const flen: usize = std.math.cast(usize, leaf.type_length orelse return error.CorruptFooter) orelse return error.CorruptFooter;
            const needed = std.math.mul(usize, count, flen) catch return error.CorruptPage;
            if (bytes.len < needed) return error.CorruptPage;
            const out = try scratch.alloc([]const u8, count);
            errdefer scratch.free(out);
            for (0..count) |i| {
                out[i] = try aa.dupe(u8, bytes[i * flen .. (i + 1) * flen]);
            }
            break :blk .{ .fixed_len_byte_array = out };
        },
        else => error.UnsupportedEncoding,
    };
}

fn decodePageValues(
    scratch: Allocator,
    aa: Allocator,
    leaf: metadata.LeafColumn,
    enc: metadata.Encoding,
    bytes: []const u8,
    dict: ?*const Dictionary,
    col_data: *ColumnData,
    row_start: usize,
    page_vals: usize,
    non_null_count: usize,
) Error!void {
    if (non_null_count == 0) return;

    const validity_slice: ?[]const bool = if (col_data.validity) |v|
        v[row_start .. row_start + page_vals]
    else
        null;

    switch (enc) {
        .rle_dictionary, .plain_dictionary => {
            const d = dict orelse return error.MissingDictionary;
            if (bytes.len == 0) return error.CorruptPage;
            const bw_raw = bytes[0];
            if (bw_raw > 32) return error.InvalidBitWidth;
            const indices = try scratch.alloc(u32, non_null_count);
            defer scratch.free(indices);
            _ = try encoding.decodeRleBitPacked(bytes[1..], @intCast(bw_raw), indices);

            switch (col_data.values) {
                .int32 => |dst| {
                    const table = d.int32;
                    try scatterDict(i32, dst[row_start .. row_start + page_vals], validity_slice, indices, table);
                },
                .int64 => |dst| {
                    const table = d.int64;
                    try scatterDict(i64, dst[row_start .. row_start + page_vals], validity_slice, indices, table);
                },
                .int96 => |dst| {
                    const table = d.int96;
                    try scatterDict([12]u8, dst[row_start .. row_start + page_vals], validity_slice, indices, table);
                },
                .float => |dst| {
                    const table = d.float;
                    try scatterDict(f32, dst[row_start .. row_start + page_vals], validity_slice, indices, table);
                },
                .double => |dst| {
                    const table = d.double;
                    try scatterDict(f64, dst[row_start .. row_start + page_vals], validity_slice, indices, table);
                },
                .byte_array => |dst| {
                    const table = d.byte_array;
                    try scatterDict([]const u8, dst[row_start .. row_start + page_vals], validity_slice, indices, table);
                },
                .fixed_len_byte_array => |dst| {
                    const table = d.fixed_len_byte_array;
                    try scatterDict([]const u8, dst[row_start .. row_start + page_vals], validity_slice, indices, table);
                },
                else => return error.UnsupportedEncoding,
            }
        },
        .plain => try decodePlainInto(aa, leaf, bytes, col_data, row_start, page_vals, non_null_count, validity_slice),
        .rle => {
            // RLE boolean encoding (v1/v2).
            if (leaf.physical_type != .boolean) return error.UnsupportedEncoding;
            // In v1, RLE boolean values are prefixed with a 4-byte LE byte length.
            // In v2, the length is the remaining payload length; handle both cleanly.
            const rle_bytes = blk: {
                if (bytes.len >= 4) {
                    const len4 = std.mem.readInt(u32, bytes[0..4], .little);
                    if (4 + @as(usize, len4) == bytes.len) {
                        break :blk bytes[4..];
                    }
                }
                break :blk bytes;
            };
            const raw = try scratch.alloc(u32, non_null_count);
            defer scratch.free(raw);
            _ = try encoding.decodeRleBitPacked(rle_bytes, 1, raw);
            const dst = col_data.values.boolean[row_start .. row_start + page_vals];
            var vi: usize = 0;
            for (0..page_vals) |i| {
                if (validity_slice) |vs| if (!vs[i]) continue;
                dst[i] = raw[vi] != 0;
                vi += 1;
            }
        },
        .delta_binary_packed => {
            const tmp = try scratch.alloc(i64, non_null_count);
            defer scratch.free(tmp);
            _ = try encoding.decodeDeltaBinaryPacked(scratch, bytes, tmp);
            switch (col_data.values) {
                .int32 => |all| {
                    const dst = all[row_start .. row_start + page_vals];
                    var vi: usize = 0;
                    for (0..page_vals) |i| {
                        if (validity_slice) |vs| if (!vs[i]) continue;
                        dst[i] = @truncate(tmp[vi]);
                        vi += 1;
                    }
                },
                .int64 => |all| {
                    const dst = all[row_start .. row_start + page_vals];
                    var vi: usize = 0;
                    for (0..page_vals) |i| {
                        if (validity_slice) |vs| if (!vs[i]) continue;
                        dst[i] = tmp[vi];
                        vi += 1;
                    }
                },
                else => return error.UnsupportedEncoding,
            }
        },
        .delta_length_byte_array => {
            if (leaf.physical_type != .byte_array) return error.UnsupportedEncoding;
            const lengths = try scratch.alloc(i64, non_null_count);
            defer scratch.free(lengths);
            const consumed = try encoding.decodeDeltaBinaryPacked(scratch, bytes, lengths);
            var pos = consumed;
            const dst = col_data.values.byte_array[row_start .. row_start + page_vals];
            var vi: usize = 0;
            for (0..page_vals) |i| {
                if (validity_slice) |vs| if (!vs[i]) continue;
                const n = std.math.cast(usize, lengths[vi]) orelse return error.CorruptPage;
                if (n > bytes.len - pos) return error.CorruptPage;
                dst[i] = try aa.dupe(u8, bytes[pos .. pos + n]);
                pos += n;
                vi += 1;
            }
        },
        .delta_byte_array => {
            if (leaf.physical_type != .byte_array and leaf.physical_type != .fixed_len_byte_array) {
                return error.UnsupportedEncoding;
            }
            const prefix_lens = try scratch.alloc(i64, non_null_count);
            defer scratch.free(prefix_lens);
            const c1 = try encoding.decodeDeltaBinaryPacked(scratch, bytes, prefix_lens);
            const suffix_lens = try scratch.alloc(i64, non_null_count);
            defer scratch.free(suffix_lens);
            const c2 = try encoding.decodeDeltaBinaryPacked(scratch, bytes[c1..], suffix_lens);
            var pos = c1 + c2;

            const dst = switch (col_data.values) {
                .byte_array => |s| s[row_start .. row_start + page_vals],
                .fixed_len_byte_array => |s| s[row_start .. row_start + page_vals],
                else => unreachable,
            };
            var prev: []const u8 = "";
            var vi: usize = 0;
            for (0..page_vals) |i| {
                if (validity_slice) |vs| if (!vs[i]) continue;
                const plen = std.math.cast(usize, prefix_lens[vi]) orelse return error.CorruptPage;
                const slen = std.math.cast(usize, suffix_lens[vi]) orelse return error.CorruptPage;
                if (plen > prev.len or slen > bytes.len - pos) return error.CorruptPage;
                const buf = try aa.alloc(u8, plen + slen);
                @memcpy(buf[0..plen], prev[0..plen]);
                @memcpy(buf[plen..], bytes[pos .. pos + slen]);
                pos += slen;
                dst[i] = buf;
                prev = buf;
                vi += 1;
            }
        },
        .byte_stream_split => {
            switch (col_data.values) {
                .float => |all| {
                    const tmp = try scratch.alloc(f32, non_null_count);
                    defer scratch.free(tmp);
                    try encoding.decodeByteStreamSplit(f32, bytes, tmp);
                    scatterSlice(f32, all[row_start .. row_start + page_vals], validity_slice, tmp);
                },
                .double => |all| {
                    const tmp = try scratch.alloc(f64, non_null_count);
                    defer scratch.free(tmp);
                    try encoding.decodeByteStreamSplit(f64, bytes, tmp);
                    scatterSlice(f64, all[row_start .. row_start + page_vals], validity_slice, tmp);
                },
                .int32 => |all| {
                    const tmp = try scratch.alloc(i32, non_null_count);
                    defer scratch.free(tmp);
                    try encoding.decodeByteStreamSplit(i32, bytes, tmp);
                    scatterSlice(i32, all[row_start .. row_start + page_vals], validity_slice, tmp);
                },
                .int64 => |all| {
                    const tmp = try scratch.alloc(i64, non_null_count);
                    defer scratch.free(tmp);
                    try encoding.decodeByteStreamSplit(i64, bytes, tmp);
                    scatterSlice(i64, all[row_start .. row_start + page_vals], validity_slice, tmp);
                },
                else => return error.UnsupportedEncoding,
            }
        },
        else => return error.UnsupportedEncoding,
    }
}

fn scatterDict(
    comptime T: type,
    dst: []T,
    validity: ?[]const bool,
    indices: []const u32,
    table: []const T,
) Error!void {
    var vi: usize = 0;
    for (0..dst.len) |i| {
        if (validity) |vs| if (!vs[i]) continue;
        const idx = indices[vi];
        if (idx >= table.len) return error.InvalidDictionaryIndex;
        dst[i] = table[idx];
        vi += 1;
    }
}

fn scatterSlice(comptime T: type, dst: []T, validity: ?[]const bool, src: []const T) void {
    var vi: usize = 0;
    for (0..dst.len) |i| {
        if (validity) |vs| if (!vs[i]) continue;
        dst[i] = src[vi];
        vi += 1;
    }
}

fn decodePlainInto(
    aa: Allocator,
    leaf: metadata.LeafColumn,
    bytes: []const u8,
    col_data: *ColumnData,
    row_start: usize,
    page_vals: usize,
    non_null_count: usize,
    validity: ?[]const bool,
) Error!void {
    switch (col_data.values) {
        .boolean => |all| {
            const needed_bytes = (non_null_count + 7) / 8;
            if (bytes.len < needed_bytes) return error.CorruptPage;
            const dst = all[row_start .. row_start + page_vals];
            var vi: usize = 0;
            for (0..page_vals) |i| {
                if (validity) |vs| if (!vs[i]) continue;
                dst[i] = ((bytes[vi >> 3] >> @intCast(vi & 7)) & 1) != 0;
                vi += 1;
            }
        },
        .int32 => |all| {
            if (bytes.len < non_null_count * 4) return error.CorruptPage;
            const dst = all[row_start .. row_start + page_vals];
            var vi: usize = 0;
            for (0..page_vals) |i| {
                if (validity) |vs| if (!vs[i]) continue;
                dst[i] = std.mem.readInt(i32, bytes[vi * 4 ..][0..4], .little);
                vi += 1;
            }
        },
        .int64 => |all| {
            if (bytes.len < non_null_count * 8) return error.CorruptPage;
            const dst = all[row_start .. row_start + page_vals];
            var vi: usize = 0;
            for (0..page_vals) |i| {
                if (validity) |vs| if (!vs[i]) continue;
                dst[i] = std.mem.readInt(i64, bytes[vi * 8 ..][0..8], .little);
                vi += 1;
            }
        },
        .int96 => |all| {
            if (bytes.len < non_null_count * 12) return error.CorruptPage;
            const dst = all[row_start .. row_start + page_vals];
            var vi: usize = 0;
            for (0..page_vals) |i| {
                if (validity) |vs| if (!vs[i]) continue;
                dst[i] = bytes[vi * 12 ..][0..12].*;
                vi += 1;
            }
        },
        .float => |all| {
            if (bytes.len < non_null_count * 4) return error.CorruptPage;
            const dst = all[row_start .. row_start + page_vals];
            var vi: usize = 0;
            for (0..page_vals) |i| {
                if (validity) |vs| if (!vs[i]) continue;
                dst[i] = @bitCast(std.mem.readInt(u32, bytes[vi * 4 ..][0..4], .little));
                vi += 1;
            }
        },
        .double => |all| {
            if (bytes.len < non_null_count * 8) return error.CorruptPage;
            const dst = all[row_start .. row_start + page_vals];
            var vi: usize = 0;
            for (0..page_vals) |i| {
                if (validity) |vs| if (!vs[i]) continue;
                dst[i] = @bitCast(std.mem.readInt(u64, bytes[vi * 8 ..][0..8], .little));
                vi += 1;
            }
        },
        .byte_array => |all| {
            const dst = all[row_start .. row_start + page_vals];
            var pos: usize = 0;
            for (0..page_vals) |i| {
                if (validity) |vs| if (!vs[i]) continue;
                if (bytes.len - pos < 4) return error.CorruptPage;
                const n: usize = std.mem.readInt(u32, bytes[pos..][0..4], .little);
                pos += 4;
                if (n > bytes.len - pos) return error.CorruptPage;
                dst[i] = try aa.dupe(u8, bytes[pos .. pos + n]);
                pos += n;
            }
        },
        .fixed_len_byte_array => |all| {
            const flen: usize = std.math.cast(usize, leaf.type_length orelse return error.CorruptFooter) orelse return error.CorruptFooter;
            const needed = std.math.mul(usize, non_null_count, flen) catch return error.CorruptPage;
            if (bytes.len < needed) return error.CorruptPage;
            const dst = all[row_start .. row_start + page_vals];
            var vi: usize = 0;
            for (0..page_vals) |i| {
                if (validity) |vs| if (!vs[i]) continue;
                dst[i] = try aa.dupe(u8, bytes[vi * flen .. (vi + 1) * flen]);
                vi += 1;
            }
        },
    }
}

test "parquet rejects invalid magic and truncated buffers" {
    const alloc = std.testing.allocator;
    try std.testing.expectError(error.NotParquet, ParquetFile.openSlice(alloc, ""));
    try std.testing.expectError(error.NotParquet, ParquetFile.openSlice(alloc, "PAR1____NOPE"));
    try std.testing.expectError(error.CorruptFooter, ParquetFile.openSlice(alloc, "PAR1\xff\x00\x00\x00PAR1"));
}

test "parquet writeTable round-trip across UNCOMPRESSED, SNAPPY, GZIP, and LZ4_RAW" {
    const alloc = std.testing.allocator;
    const codecs = [_]metadata.CompressionCodec{ .uncompressed, .snappy, .gzip, .lz4_raw };
    const ids = [_]i32{ 10, -20, 30, 40 };
    const bigs = [_]i64{ 1000000000000, 0, -99, 7 };
    const big_val = [_]bool{ true, false, true, true };
    const scores = [_]f32{ 1.5, -2.25, 0.0, 42.5 };
    const energies = [_]f64{ -12.5, 0.0, 4.125, 9.0 };
    const flags = [_]bool{ true, false, true, false };
    const smiles = [_][]const u8{ "CCO", "", "c1ccccc1", "O" };
    const smi_val = [_]bool{ true, false, true, true };
    const tags = [_][]const u8{ "1CRN", "1UBQ", "4HHB", "2F4J" };

    const cols = [_]writer.ColumnSpec{
        .{ .name = "id", .values = .{ .int32 = &ids } },
        .{ .name = "big", .values = .{ .int64 = &bigs }, .validity = &big_val },
        .{ .name = "score", .values = .{ .float = &scores } },
        .{ .name = "energy", .values = .{ .double = &energies } },
        .{ .name = "active", .values = .{ .boolean = &flags } },
        .{ .name = "smiles", .values = .{ .string = &smiles }, .validity = &smi_val },
        .{ .name = "tag4", .values = .{ .fixed_binary = .{ .fixed_len = 4, .items = &tags } } },
    };

    for (codecs) |codec| {
        var aw: std.Io.Writer.Allocating = .init(alloc);
        defer aw.deinit();
        try writeTable(alloc, &aw.writer, &cols, .{
            .codec = codec,
            .key_value_metadata = &.{.{ .key = "source", .value = "zbiokit" }},
        });

        var pf = try ParquetFile.openSlice(alloc, aw.written());
        defer pf.deinit();
        try std.testing.expectEqual(@as(usize, 4), pf.numRows());

        var cid = try pf.readColumnByName("id");
        defer cid.deinit();
        try std.testing.expectEqualSlices(i32, &ids, cid.values.int32);

        var cbig = try pf.readColumnByName("big");
        defer cbig.deinit();
        try std.testing.expect(!cbig.isNull(0));
        try std.testing.expectEqual(@as(i64, 1000000000000), cbig.values.int64[0]);
        try std.testing.expect(cbig.isNull(1));
        try std.testing.expectEqual(@as(i64, -99), cbig.values.int64[2]);

        var cact = try pf.readColumnByName("active");
        defer cact.deinit();
        try std.testing.expectEqualSlices(bool, &flags, cact.values.boolean);

        var csmi = try pf.readColumnByName("smiles");
        defer csmi.deinit();
        try std.testing.expectEqualStrings("CCO", csmi.values.byte_array[0]);
        try std.testing.expect(csmi.isNull(1));
        try std.testing.expectEqualStrings("c1ccccc1", csmi.values.byte_array[2]);

        var ctag = try pf.readColumnByName("tag4");
        defer ctag.deinit();
        try std.testing.expectEqualStrings("4HHB", ctag.values.fixed_len_byte_array[2]);
    }
}
