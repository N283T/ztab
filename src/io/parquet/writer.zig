//! Pure-Zig, zero-dependency Apache Parquet writer (DataPage v1).
//!
//! Writes standard Parquet files readable by PyArrow, DuckDB, Polars, Spark, and
//! `io/parquet.zig`. Supports:
//! - Physical types: `BOOLEAN`, `INT32`, `INT64`, `FLOAT`, `DOUBLE`, `BYTE_ARRAY`
//!   (with optional `UTF8` string logical annotation), and `FIXED_LEN_BYTE_ARRAY`
//! - Required and nullable flat columns (RLE definition levels)
//! - Compression codecs: `UNCOMPRESSED`, `SNAPPY`, `GZIP`, `LZ4_RAW`
//! - Key-value file metadata
//!
//! WASM-safe, zero external dependencies.

const std = @import("std");
const Allocator = std.mem.Allocator;

const metadata = @import("metadata.zig");
const snappy = @import("../snappy.zig");
const gzip = @import("../gzip.zig");
const lz4 = @import("../lz4.zig");

pub const Error = error{
    RowCountMismatch,
    UnsupportedCodec,
    EmptyFixedBinary,
    FixedLengthMismatch,
    CompressFailed,
} || Allocator.Error || std.Io.Writer.Error;

pub const ColumnValues = union(enum) {
    boolean: []const bool,
    int32: []const i32,
    int64: []const i64,
    float: []const f32,
    double: []const f64,
    /// UTF-8 string column (annotated with `ConvertedType.utf8`).
    string: []const []const u8,
    /// Raw `BYTE_ARRAY` binary column.
    binary: []const []const u8,
    /// Fixed-length binary column; all non-null entries must share `fixed_len`.
    fixed_binary: struct {
        fixed_len: u32,
        items: []const []const u8,
    },

    pub fn len(self: ColumnValues) usize {
        return switch (self) {
            .fixed_binary => |fb| fb.items.len,
            inline else => |s| s.len,
        };
    }

    pub fn physicalType(self: ColumnValues) metadata.PhysicalType {
        return switch (self) {
            .boolean => .boolean,
            .int32 => .int32,
            .int64 => .int64,
            .float => .float,
            .double => .double,
            .string, .binary => .byte_array,
            .fixed_binary => .fixed_len_byte_array,
        };
    }
};

pub const ColumnSpec = struct {
    name: []const u8,
    values: ColumnValues,
    /// Optional validity mask (`true` = non-null, `false` = null). When non-null,
    /// column is written as `OPTIONAL` with `max_def_level = 1`.
    validity: ?[]const bool = null,
};

pub const WriteOptions = struct {
    codec: metadata.CompressionCodec = .snappy,
    created_by: []const u8 = "zbiokit-commons",
    key_value_metadata: []const metadata.KeyValue = &.{},
};

// ============================================================================
// Thrift Compact Protocol Encoder (minimal subset for Parquet headers/footer)
// ============================================================================

const ThriftWriter = struct {
    allocator: Allocator,
    buf: std.ArrayList(u8) = .empty,

    fn deinit(self: *ThriftWriter) void {
        self.buf.deinit(self.allocator);
    }

    fn writeByte(self: *ThriftWriter, b: u8) Allocator.Error!void {
        try self.buf.append(self.allocator, b);
    }

    fn writeVarint(self: *ThriftWriter, v_in: u64) Allocator.Error!void {
        var v = v_in;
        while (v >= 0x80) {
            try self.writeByte(@intCast((v & 0x7f) | 0x80));
            v >>= 7;
        }
        try self.writeByte(@intCast(v));
    }

    fn writeZigZagI16(self: *ThriftWriter, v: i16) Allocator.Error!void {
        const u: u16 = @bitCast((v << 1) ^ (v >> 15));
        try self.writeVarint(u);
    }

    fn writeZigZagI32(self: *ThriftWriter, v: i32) Allocator.Error!void {
        const u: u32 = @bitCast((v << 1) ^ (v >> 31));
        try self.writeVarint(u);
    }

    fn writeZigZagI64(self: *ThriftWriter, v: i64) Allocator.Error!void {
        const u: u64 = @bitCast((v << 1) ^ (v >> 63));
        try self.writeVarint(u);
    }

    fn writeFieldHeader(self: *ThriftWriter, last_id: *i16, field_id: i16, wire_type: u4) Allocator.Error!void {
        const diff = field_id - last_id.*;
        if (diff > 0 and diff <= 15) {
            const delta: u8 = @intCast(diff);
            try self.writeByte((delta << 4) | wire_type);
        } else {
            try self.writeByte(wire_type);
            try self.writeZigZagI16(field_id);
        }
        last_id.* = field_id;
    }

    fn writeFieldI32(self: *ThriftWriter, last_id: *i16, field_id: i16, v: i32) Allocator.Error!void {
        try self.writeFieldHeader(last_id, field_id, 5);
        try self.writeZigZagI32(v);
    }

    fn writeFieldI64(self: *ThriftWriter, last_id: *i16, field_id: i16, v: i64) Allocator.Error!void {
        try self.writeFieldHeader(last_id, field_id, 6);
        try self.writeZigZagI64(v);
    }

    fn writeFieldBinary(self: *ThriftWriter, last_id: *i16, field_id: i16, bytes: []const u8) Allocator.Error!void {
        try self.writeFieldHeader(last_id, field_id, 8);
        try self.writeVarint(bytes.len);
        try self.buf.appendSlice(self.allocator, bytes);
    }

    fn writeListHeader(self: *ThriftWriter, elem_type: u4, size: usize) Allocator.Error!void {
        if (size < 15) {
            try self.writeByte((@as(u8, @intCast(size)) << 4) | @as(u8, elem_type));
        } else {
            try self.writeByte(0xf0 | @as(u8, elem_type));
            try self.writeVarint(size);
        }
    }

    fn writeStop(self: *ThriftWriter) Allocator.Error!void {
        try self.writeByte(0);
    }
};

// ============================================================================
// Parquet Table Writer
// ============================================================================

/// Write columns as a single-row-group Apache Parquet file into `w`.
pub fn writeTable(
    allocator: Allocator,
    w: *std.Io.Writer,
    columns: []const ColumnSpec,
    opts: WriteOptions,
) Error!void {
    const num_rows: usize = if (columns.len > 0) columns[0].values.len() else 0;
    for (columns) |col| {
        if (col.values.len() != num_rows) return error.RowCountMismatch;
        if (col.validity) |v| {
            if (v.len != num_rows) return error.RowCountMismatch;
        }
    }

    try w.writeAll("PAR1");
    var file_offset: usize = 4;

    const ChunkInfo = struct {
        data_page_offset: i64,
        total_uncompressed_size: i64,
        total_compressed_size: i64,
    };
    const chunks = try allocator.alloc(ChunkInfo, columns.len);
    defer allocator.free(chunks);

    var total_rg_uncomp: i64 = 0;

    for (columns, 0..) |col, ci| {
        // 1. Build uncompressed DataPage v1 body: [optional def-levels] + [PLAIN values].
        var page_body: std.ArrayList(u8) = .empty;
        defer page_body.deinit(allocator);

        if (col.validity) |val_mask| {
            try encodeRleDefLevelsV1(allocator, &page_body, val_mask);
        }
        try encodePlainValues(allocator, &page_body, col.values, col.validity);

        const uncomp_len = page_body.items.len;

        // 2. Compress page body with requested codec.
        var comp_owned: ?[]u8 = null;
        defer if (comp_owned) |b| allocator.free(b);
        const comp_bytes: []const u8 = switch (opts.codec) {
            .uncompressed => page_body.items,
            .snappy => blk: {
                comp_owned = try snappy.compressSlice(allocator, page_body.items);
                break :blk comp_owned.?;
            },
            .gzip => blk: {
                comp_owned = gzip.compressSlice(allocator, page_body.items, .default) catch return error.CompressFailed;
                break :blk comp_owned.?;
            },
            .lz4_raw => blk: {
                comp_owned = try lz4.compressBlock(allocator, page_body.items);
                break :blk comp_owned.?;
            },
            else => return error.UnsupportedCodec,
        };

        // 3. Serialize Thrift PageHeader (DATA_PAGE = 0).
        var ph: ThriftWriter = .{ .allocator = allocator };
        defer ph.deinit();
        var lid: i16 = 0;
        try ph.writeFieldI32(&lid, 1, @backingInt(metadata.PageType.data_page));
        try ph.writeFieldI32(&lid, 2, @intCast(uncomp_len));
        try ph.writeFieldI32(&lid, 3, @intCast(comp_bytes.len));
        // Field 5: DataPageHeader struct
        try ph.writeFieldHeader(&lid, 5, 12);
        var dlid: i16 = 0;
        try ph.writeFieldI32(&dlid, 1, @intCast(num_rows));
        try ph.writeFieldI32(&dlid, 2, @backingInt(metadata.Encoding.plain));
        try ph.writeFieldI32(&dlid, 3, @backingInt(metadata.Encoding.rle));
        try ph.writeFieldI32(&dlid, 4, @backingInt(metadata.Encoding.rle));
        try ph.writeStop();
        try ph.writeStop();

        const data_page_offset: i64 = @intCast(file_offset);
        try w.writeAll(ph.buf.items);
        try w.writeAll(comp_bytes);
        const page_total_comp = ph.buf.items.len + comp_bytes.len;
        const page_total_uncomp = ph.buf.items.len + uncomp_len;
        file_offset += page_total_comp;

        chunks[ci] = .{
            .data_page_offset = data_page_offset,
            .total_uncompressed_size = @intCast(page_total_uncomp),
            .total_compressed_size = @intCast(page_total_comp),
        };
        total_rg_uncomp += @intCast(page_total_uncomp);
    }

    // 4. Serialize FileMetaData footer.
    var fm: ThriftWriter = .{ .allocator = allocator };
    defer fm.deinit();
    var flid: i16 = 0;

    // 1: version = 1
    try fm.writeFieldI32(&flid, 1, 1);

    // 2: schema (root + N leaf columns)
    try fm.writeFieldHeader(&flid, 2, 9);
    try fm.writeListHeader(12, 1 + columns.len);
    // Root SchemaElement
    {
        var slid: i16 = 0;
        try fm.writeFieldBinary(&slid, 4, "schema");
        try fm.writeFieldI32(&slid, 5, @intCast(columns.len));
        try fm.writeStop();
    }
    for (columns) |col| {
        var slid: i16 = 0;
        try fm.writeFieldI32(&slid, 1, @backingInt(col.values.physicalType()));
        if (col.values == .fixed_binary) {
            try fm.writeFieldI32(&slid, 2, @intCast(col.values.fixed_binary.fixed_len));
        }
        const rep: metadata.FieldRepetitionType = if (col.validity != null) .optional else .required;
        try fm.writeFieldI32(&slid, 3, @backingInt(rep));
        try fm.writeFieldBinary(&slid, 4, col.name);
        if (col.values == .string) {
            try fm.writeFieldI32(&slid, 6, @backingInt(metadata.ConvertedType.utf8));
        }
        try fm.writeStop();
    }

    // 3: num_rows
    try fm.writeFieldI64(&flid, 3, @intCast(num_rows));

    // 4: row_groups (1 RowGroup)
    try fm.writeFieldHeader(&flid, 4, 9);
    try fm.writeListHeader(12, 1);
    {
        var rglid: i16 = 0;
        // 1: columns list
        try fm.writeFieldHeader(&rglid, 1, 9);
        try fm.writeListHeader(12, columns.len);
        for (columns, chunks) |col, ch| {
            var cclid: i16 = 0;
            // 2: file_offset
            try fm.writeFieldI64(&cclid, 2, ch.data_page_offset);
            // 3: meta_data (ColumnMetaData struct)
            try fm.writeFieldHeader(&cclid, 3, 12);
            var cmlid: i16 = 0;
            try fm.writeFieldI32(&cmlid, 1, @backingInt(col.values.physicalType()));
            // 2: encodings [PLAIN, RLE]
            try fm.writeFieldHeader(&cmlid, 2, 9);
            try fm.writeListHeader(5, 2);
            try fm.writeZigZagI32(@backingInt(metadata.Encoding.plain));
            try fm.writeZigZagI32(@backingInt(metadata.Encoding.rle));
            // 3: path_in_schema [col.name]
            try fm.writeFieldHeader(&cmlid, 3, 9);
            try fm.writeListHeader(8, 1);
            try fm.writeVarint(col.name.len);
            try fm.buf.appendSlice(allocator, col.name);
            // 4: codec
            try fm.writeFieldI32(&cmlid, 4, @backingInt(opts.codec));
            // 5: num_values
            try fm.writeFieldI64(&cmlid, 5, @intCast(num_rows));
            // 6: total_uncompressed_size
            try fm.writeFieldI64(&cmlid, 6, ch.total_uncompressed_size);
            // 7: total_compressed_size
            try fm.writeFieldI64(&cmlid, 7, ch.total_compressed_size);
            // 9: data_page_offset
            try fm.writeFieldI64(&cmlid, 9, ch.data_page_offset);
            try fm.writeStop();
            try fm.writeStop();
        }
        // 2: total_byte_size
        try fm.writeFieldI64(&rglid, 2, total_rg_uncomp);
        // 3: num_rows
        try fm.writeFieldI64(&rglid, 3, @intCast(num_rows));
        try fm.writeStop();
    }

    // 5: key_value_metadata
    if (opts.key_value_metadata.len > 0) {
        try fm.writeFieldHeader(&flid, 5, 9);
        try fm.writeListHeader(12, opts.key_value_metadata.len);
        for (opts.key_value_metadata) |kv| {
            var kvlid: i16 = 0;
            try fm.writeFieldBinary(&kvlid, 1, kv.key);
            if (kv.value) |val| try fm.writeFieldBinary(&kvlid, 2, val);
            try fm.writeStop();
        }
    }

    // 6: created_by
    if (opts.created_by.len > 0) {
        try fm.writeFieldBinary(&flid, 6, opts.created_by);
    }
    try fm.writeStop();

    try w.writeAll(fm.buf.items);
    const flen: u32 = @intCast(fm.buf.items.len);
    try w.writeAll(&std.mem.toBytes(std.mem.nativeToLittle(u32, flen)));
    try w.writeAll("PAR1");
}

/// Encode 1-bit definition levels (`0` = null, `1` = valid) in DataPage v1 format:
/// `[4-byte LE byte_len][RLE runs]`.
fn encodeRleDefLevelsV1(allocator: Allocator, out: *std.ArrayList(u8), mask: []const bool) Allocator.Error!void {
    var rle: std.ArrayList(u8) = .empty;
    defer rle.deinit(allocator);

    var i: usize = 0;
    while (i < mask.len) {
        const v = mask[i];
        var run: usize = 1;
        while (i + run < mask.len and mask[i + run] == v) : (run += 1) {}
        // RLE header = (run << 1) | 0
        var hdr: u64 = @as(u64, run) << 1;
        while (hdr >= 0x80) {
            try rle.append(allocator, @intCast((hdr & 0x7f) | 0x80));
            hdr >>= 7;
        }
        try rle.append(allocator, @intCast(hdr));
        try rle.append(allocator, if (v) 1 else 0);
        i += run;
    }

    try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, @intCast(rle.items.len))));
    try out.appendSlice(allocator, rle.items);
}

fn encodePlainValues(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    values: ColumnValues,
    validity: ?[]const bool,
) Error!void {
    switch (values) {
        .boolean => |slice| {
            var cur_byte: u8 = 0;
            var bit_idx: u3 = 0;
            var any_bit = false;
            for (slice, 0..) |v, i| {
                if (validity) |m| if (!m[i]) continue;
                if (v) cur_byte |= (@as(u8, 1) << bit_idx);
                any_bit = true;
                if (bit_idx == 7) {
                    try out.append(allocator, cur_byte);
                    cur_byte = 0;
                    bit_idx = 0;
                    any_bit = false;
                } else {
                    bit_idx += 1;
                }
            }
            if (any_bit) try out.append(allocator, cur_byte);
        },
        .int32 => |slice| {
            for (slice, 0..) |v, i| {
                if (validity) |m| if (!m[i]) continue;
                try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(i32, v)));
            }
        },
        .int64 => |slice| {
            for (slice, 0..) |v, i| {
                if (validity) |m| if (!m[i]) continue;
                try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(i64, v)));
            }
        },
        .float => |slice| {
            for (slice, 0..) |v, i| {
                if (validity) |m| if (!m[i]) continue;
                try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, @bitCast(v))));
            }
        },
        .double => |slice| {
            for (slice, 0..) |v, i| {
                if (validity) |m| if (!m[i]) continue;
                try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u64, @bitCast(v))));
            }
        },
        .string, .binary => |slice| {
            for (slice, 0..) |s, i| {
                if (validity) |m| if (!m[i]) continue;
                try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, @intCast(s.len))));
                try out.appendSlice(allocator, s);
            }
        },
        .fixed_binary => |fb| {
            if (fb.fixed_len == 0) return error.EmptyFixedBinary;
            for (fb.items, 0..) |s, i| {
                if (validity) |m| if (!m[i]) continue;
                if (s.len != fb.fixed_len) return error.FixedLengthMismatch;
                try out.appendSlice(allocator, s);
            }
        },
    }
}
