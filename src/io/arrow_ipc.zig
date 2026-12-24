//! Pure-Zig, zero-dependency Apache Arrow IPC / Feather v2 file reader.
//!
//! Reads standard `.arrow` / `.feather` files written by PyArrow, Polars, DuckDB,
//! and HuggingFace Datasets without external Flatbuffers or Arrow C++ dependencies:
//! - File format (`ARROW1` magic + Flatbuffers `Footer` + `Schema` + `RecordBatch` blocks)
//! - Compression: `UNCOMPRESSED`, `LZ4_FRAME` (via `io/lz4.zig`), `ZSTD` (via `io/zstd.zig`)
//! - Types: `Bool`, `Int8/16/32/64`, `UInt8/16/32/64`, `Float32`, `Float64`,
//!   `Utf8`, `LargeUtf8`, `Binary`, `LargeBinary`, `FixedSizeBinary`
//! - Column projection (decode only the columns you request) + nullable validity masks
//!
//! Slice API (`openSlice`) is WASM-safe.

const std = @import("std");
const Allocator = std.mem.Allocator;

const lz4 = @import("lz4.zig");
const zstd = @import("zstd.zig");

pub const Error = error{
    NotArrowIpc,
    CorruptFlatbuffer,
    CorruptRecordBatch,
    UnsupportedType,
    UnsupportedCompression,
    UnsupportedBigEndian,
    InvalidColumnIndex,
    InvalidBatchIndex,
    BufferTooLarge,
    OpenFailed,
    ReadFailed,
    FileTooLarge,
} || Allocator.Error || lz4.Error || zstd.Error;

pub const default_max_buffer_size: usize = 256 * 1024 * 1024;

pub const DataType = union(enum) {
    boolean,
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint16,
    uint32,
    uint64,
    float32,
    float64,
    utf8,
    large_utf8,
    binary,
    large_binary,
    fixed_size_binary: u32,

    pub fn bufferCount(self: DataType) usize {
        return switch (self) {
            .utf8, .large_utf8, .binary, .large_binary => 3,
            else => 2,
        };
    }
};

pub const Field = struct {
    name: []const u8,
    nullable: bool,
    data_type: DataType,
};

pub const ColumnData = struct {
    arena: std.heap.ArenaAllocator,
    values: Values,
    /// Present when any row is null or the field has a validity bitmap.
    /// `validity[i] == true` means row `i` is non-null.
    validity: ?[]bool = null,

    pub const Values = union(enum) {
        boolean: []bool,
        int8: []i8,
        int16: []i16,
        int32: []i32,
        int64: []i64,
        uint8: []u8,
        uint16: []u16,
        uint32: []u32,
        uint64: []u64,
        float32: []f32,
        float64: []f64,
        utf8: [][]const u8,
        binary: [][]const u8,
        fixed_size_binary: [][]const u8,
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
};

const Block = struct {
    offset: usize,
    meta_length: usize,
    body_length: usize,
};

const CompressionCodec = enum(i8) {
    none = -1,
    lz4_frame = 0,
    zstd = 1,
    _,
};

const BufferDesc = struct {
    offset: usize,
    length: usize,
};

const BatchMeta = struct {
    num_rows: usize,
    codec: CompressionCodec,
    buffers: []BufferDesc,
    body: []const u8,
};

// ============================================================================
// Minimal bounds-checked Flatbuffers reader
// ============================================================================

const FbBuf = struct {
    data: []const u8,

    fn readU8(self: FbBuf, off: usize) Error!u8 {
        if (off >= self.data.len) return error.CorruptFlatbuffer;
        return self.data[off];
    }

    fn readI8(self: FbBuf, off: usize) Error!i8 {
        return @bitCast(try self.readU8(off));
    }

    fn readU16(self: FbBuf, off: usize) Error!u16 {
        if (off > self.data.len or self.data.len - off < 2) return error.CorruptFlatbuffer;
        return std.mem.readInt(u16, self.data[off..][0..2], .little);
    }

    fn readI16(self: FbBuf, off: usize) Error!i16 {
        return @bitCast(try self.readU16(off));
    }

    fn readU32(self: FbBuf, off: usize) Error!u32 {
        if (off > self.data.len or self.data.len - off < 4) return error.CorruptFlatbuffer;
        return std.mem.readInt(u32, self.data[off..][0..4], .little);
    }

    fn readI32(self: FbBuf, off: usize) Error!i32 {
        return @bitCast(try self.readU32(off));
    }

    fn readI64(self: FbBuf, off: usize) Error!i64 {
        if (off > self.data.len or self.data.len - off < 8) return error.CorruptFlatbuffer;
        return std.mem.readInt(i64, self.data[off..][0..8], .little);
    }

    fn rootTable(self: FbBuf) Error!FbTable {
        const root_off: usize = try self.readU32(0);
        return self.tableAt(root_off);
    }

    fn tableAt(self: FbBuf, pos: usize) Error!FbTable {
        const soff = try self.readI32(pos);
        const vtable_i = @as(i64, @intCast(pos)) - @as(i64, soff);
        if (vtable_i < 0) return error.CorruptFlatbuffer;
        const vtable: usize = @intCast(vtable_i);
        const vlen: usize = try self.readU16(vtable);
        if (vlen < 4 or vtable + vlen > self.data.len) return error.CorruptFlatbuffer;
        return .{ .buf = self, .pos = pos, .vtable = vtable, .vlen = vlen };
    }

    fn readString(self: FbBuf, str_pos: usize) Error![]const u8 {
        const len: usize = try self.readU32(str_pos);
        const start = str_pos + 4;
        if (start > self.data.len or len > self.data.len - start) return error.CorruptFlatbuffer;
        return self.data[start .. start + len];
    }
};

const FbVector = struct {
    len: usize,
    data_pos: usize,
};

const FbTable = struct {
    buf: FbBuf,
    pos: usize,
    vtable: usize,
    vlen: usize,

    fn fieldOffset(self: FbTable, slot: usize) Error!?usize {
        const voff = 4 + slot * 2;
        if (voff + 2 > self.vlen) return null;
        const rel: usize = try self.buf.readU16(self.vtable + voff);
        if (rel == 0) return null;
        const abs = self.pos + rel;
        if (abs >= self.buf.data.len) return error.CorruptFlatbuffer;
        return abs;
    }

    fn fieldU8(self: FbTable, slot: usize, default: u8) Error!u8 {
        const off = (try self.fieldOffset(slot)) orelse return default;
        return self.buf.readU8(off);
    }

    fn fieldI8(self: FbTable, slot: usize, default: i8) Error!i8 {
        const off = (try self.fieldOffset(slot)) orelse return default;
        return self.buf.readI8(off);
    }

    fn fieldI16(self: FbTable, slot: usize, default: i16) Error!i16 {
        const off = (try self.fieldOffset(slot)) orelse return default;
        return self.buf.readI16(off);
    }

    fn fieldI32(self: FbTable, slot: usize, default: i32) Error!i32 {
        const off = (try self.fieldOffset(slot)) orelse return default;
        return self.buf.readI32(off);
    }

    fn fieldI64(self: FbTable, slot: usize, default: i64) Error!i64 {
        const off = (try self.fieldOffset(slot)) orelse return default;
        return self.buf.readI64(off);
    }

    fn fieldBool(self: FbTable, slot: usize, default: bool) Error!bool {
        const off = (try self.fieldOffset(slot)) orelse return default;
        return (try self.buf.readU8(off)) != 0;
    }

    fn fieldTable(self: FbTable, slot: usize) Error!?FbTable {
        const off = (try self.fieldOffset(slot)) orelse return null;
        const rel: usize = try self.buf.readU32(off);
        return try self.buf.tableAt(off + rel);
    }

    fn fieldString(self: FbTable, slot: usize) Error!?[]const u8 {
        const off = (try self.fieldOffset(slot)) orelse return null;
        const rel: usize = try self.buf.readU32(off);
        return try self.buf.readString(off + rel);
    }

    /// Returns `{ len, data_pos }` for a Flatbuffers vector field.
    fn fieldVector(self: FbTable, slot: usize) Error!?FbVector {
        const off = (try self.fieldOffset(slot)) orelse return null;
        const rel: usize = try self.buf.readU32(off);
        const vec_pos = off + rel;
        const len: usize = try self.buf.readU32(vec_pos);
        return .{ .len = len, .data_pos = vec_pos + 4 };
    }
};

// ============================================================================
// Arrow IPC File Handle
// ============================================================================

pub const ArrowFile = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    data: []const u8,
    owned_data: ?[]u8 = null,
    fields: []Field,
    batches: []BatchMeta,
    total_rows: usize,
    max_buffer_size: usize = default_max_buffer_size,

    /// Open an Arrow IPC / Feather v2 buffer in memory. WASM-safe.
    pub fn openSlice(allocator: Allocator, data: []const u8) Error!ArrowFile {
        if (data.len < 18) return error.NotArrowIpc;
        if (!std.mem.eql(u8, data[0..6], "ARROW1")) return error.NotArrowIpc;
        if (!std.mem.eql(u8, data[data.len - 6 ..], "ARROW1")) return error.NotArrowIpc;

        const footer_len_i32 = std.mem.readInt(i32, data[data.len - 10 ..][0..4], .little);
        if (footer_len_i32 <= 0) return error.CorruptFlatbuffer;
        const footer_len: usize = @intCast(footer_len_i32);
        if (footer_len > data.len - 18) return error.CorruptFlatbuffer;

        const footer_bytes = data[data.len - 10 - footer_len .. data.len - 10];
        const fb: FbBuf = .{ .data = footer_bytes };
        const footer = try fb.rootTable();

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        // Parse Schema (Footer field 1).
        const schema_tbl = (try footer.fieldTable(1)) orelse return error.CorruptFlatbuffer;
        const endianness = try schema_tbl.fieldI16(0, 0);
        if (endianness != 0) return error.UnsupportedBigEndian;

        const fields_vec = (try schema_tbl.fieldVector(1)) orelse return error.CorruptFlatbuffer;
        const fields = try aa.alloc(Field, fields_vec.len);
        for (0..fields_vec.len) |i| {
            const elem_off = fields_vec.data_pos + i * 4;
            const rel: usize = try fb.readU32(elem_off);
            const ft = try fb.tableAt(elem_off + rel);
            fields[i] = try parseField(ft);
        }

        // Parse RecordBatch blocks (Footer field 3).
        const rb_vec = (try footer.fieldVector(3)) orelse FbVector{ .len = 0, .data_pos = 0 };
        const blocks = try aa.alloc(Block, rb_vec.len);
        for (0..rb_vec.len) |i| {
            const bo = rb_vec.data_pos + i * 24;
            const off_i = try fb.readI64(bo);
            const mlen_i = try fb.readI32(bo + 8);
            const blen_i = try fb.readI64(bo + 16);
            if (off_i < 0 or mlen_i <= 0 or blen_i < 0) return error.CorruptRecordBatch;
            blocks[i] = .{
                .offset = @intCast(off_i),
                .meta_length = @intCast(mlen_i),
                .body_length = @intCast(blen_i),
            };
        }

        const batches = try aa.alloc(BatchMeta, blocks.len);
        var total_rows: usize = 0;
        for (blocks, 0..) |blk, bi| {
            const meta = try parseBatchBlock(aa, data, blk);
            batches[bi] = meta;
            total_rows = std.math.add(usize, total_rows, meta.num_rows) catch return error.CorruptRecordBatch;
        }

        return .{
            .allocator = allocator,
            .arena = arena,
            .data = data,
            .owned_data = null,
            .fields = fields,
            .batches = batches,
            .total_rows = total_rows,
        };
    }

    /// Read an Arrow IPC / Feather v2 file from disk into memory and open it.
    pub fn openFile(allocator: Allocator, io: std.Io, path: []const u8, max_file_size: usize) Error!ArrowFile {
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

        var af = try openSlice(allocator, owned);
        af.owned_data = owned;
        return af;
    }

    pub fn deinit(self: *ArrowFile) void {
        self.arena.deinit();
        if (self.owned_data) |buf| self.allocator.free(buf);
        self.* = undefined;
    }

    pub fn numRows(self: *const ArrowFile) usize {
        return self.total_rows;
    }

    pub fn numBatches(self: *const ArrowFile) usize {
        return self.batches.len;
    }

    pub fn numColumns(self: *const ArrowFile) usize {
        return self.fields.len;
    }

    pub fn schema(self: *const ArrowFile) []const Field {
        return self.fields;
    }

    pub fn findColumn(self: *const ArrowFile, name: []const u8) ?usize {
        for (self.fields, 0..) |f, i| {
            if (std.mem.eql(u8, f.name, name)) return i;
        }
        return null;
    }

    /// Read a single column concatenated across all record batches (column projection).
    pub fn readColumn(self: *const ArrowFile, col_idx: usize) Error!ColumnData {
        if (col_idx >= self.fields.len) return error.InvalidColumnIndex;
        const field = self.fields[col_idx];

        // Compute buffer offset for this column (sum of preceding columns' buffer counts).
        var buf_start_idx: usize = 0;
        for (self.fields[0..col_idx]) |f| buf_start_idx += f.data_type.bufferCount();
        const need_bufs = field.data_type.bufferCount();

        var out_arena = std.heap.ArenaAllocator.init(self.allocator);
        errdefer out_arena.deinit();
        const aa = out_arena.allocator();

        var col_data = try initColumnData(aa, field.data_type, self.total_rows, field.nullable);
        var row_off: usize = 0;

        for (self.batches) |bm| {
            if (buf_start_idx + need_bufs > bm.buffers.len) return error.CorruptRecordBatch;
            const n = bm.num_rows;

            // Buffer 0: validity bitmap (if non-empty).
            const val_raw = try sliceAndDecompress(self.allocator, bm, bm.buffers[buf_start_idx], self.max_buffer_size);
            defer if (val_raw.owned) self.allocator.free(val_raw.bytes);

            if (col_data.validity) |v_all| {
                const v_dst = v_all[row_off .. row_off + n];
                if (val_raw.bytes.len == 0) {
                    @memset(v_dst, true);
                } else {
                    if (val_raw.bytes.len < (n + 7) / 8) return error.CorruptRecordBatch;
                    for (0..n) |i| {
                        v_dst[i] = ((val_raw.bytes[i >> 3] >> @intCast(i & 7)) & 1) != 0;
                    }
                }
            }

            if (need_bufs == 2) {
                const data_raw = try sliceAndDecompress(self.allocator, bm, bm.buffers[buf_start_idx + 1], self.max_buffer_size);
                defer if (data_raw.owned) self.allocator.free(data_raw.bytes);
                try decodeFixedColumn(aa, field.data_type, data_raw.bytes, &col_data, row_off, n);
            } else {
                const offs_raw = try sliceAndDecompress(self.allocator, bm, bm.buffers[buf_start_idx + 1], self.max_buffer_size);
                defer if (offs_raw.owned) self.allocator.free(offs_raw.bytes);
                const bytes_raw = try sliceAndDecompress(self.allocator, bm, bm.buffers[buf_start_idx + 2], self.max_buffer_size);
                defer if (bytes_raw.owned) self.allocator.free(bytes_raw.bytes);
                try decodeVarBinaryColumn(aa, field.data_type, offs_raw.bytes, bytes_raw.bytes, &col_data, row_off, n);
            }

            row_off += n;
        }

        col_data.arena = out_arena;
        return col_data;
    }

    pub fn readColumnByName(self: *const ArrowFile, name: []const u8) Error!ColumnData {
        const idx = self.findColumn(name) orelse return error.InvalidColumnIndex;
        return self.readColumn(idx);
    }
};

fn parseField(ft: FbTable) Error!Field {
    const name = (try ft.fieldString(0)) orelse "";
    const nullable = try ft.fieldBool(1, true);
    const type_tag = try ft.fieldU8(2, 0);
    const type_tbl = try ft.fieldTable(3);

    const dt: DataType = switch (type_tag) {
        2 => blk: { // Int
            const t = type_tbl orelse return error.CorruptFlatbuffer;
            const bw = try t.fieldI32(0, 0);
            const signed = try t.fieldBool(1, false);
            break :blk switch (bw) {
                8 => if (signed) .int8 else .uint8,
                16 => if (signed) .int16 else .uint16,
                32 => if (signed) .int32 else .uint32,
                64 => if (signed) .int64 else .uint64,
                else => return error.UnsupportedType,
            };
        },
        3 => blk: { // FloatingPoint
            const t = type_tbl orelse return error.CorruptFlatbuffer;
            const prec = try t.fieldI16(0, 0);
            break :blk switch (prec) {
                1 => .float32,
                2 => .float64,
                else => return error.UnsupportedType,
            };
        },
        4 => .binary,
        5 => .utf8,
        6 => .boolean,
        15 => blk: { // FixedSizeBinary
            const t = type_tbl orelse return error.CorruptFlatbuffer;
            const bw = try t.fieldI32(0, 0);
            if (bw <= 0) return error.CorruptFlatbuffer;
            break :blk .{ .fixed_size_binary = @intCast(bw) };
        },
        19 => .large_binary,
        20 => .large_utf8,
        else => return error.UnsupportedType,
    };

    return .{ .name = name, .nullable = nullable, .data_type = dt };
}

fn parseBatchBlock(aa: Allocator, data: []const u8, blk: Block) Error!BatchMeta {
    const total_end = std.math.add(usize, blk.offset, std.math.add(usize, blk.meta_length, blk.body_length) catch return error.CorruptRecordBatch) catch return error.CorruptRecordBatch;
    if (total_end > data.len) return error.CorruptRecordBatch;

    const meta_slice = data[blk.offset .. blk.offset + blk.meta_length];
    const body = data[blk.offset + blk.meta_length .. total_end];

    if (meta_slice.len < 8) return error.CorruptRecordBatch;
    var fb_off: usize = 0;
    const first_u32 = std.mem.readInt(u32, meta_slice[0..4], .little);
    var msg_len: usize = undefined;
    if (first_u32 == 0xffff_ffff) {
        const l = std.mem.readInt(i32, meta_slice[4..8], .little);
        if (l <= 0) return error.CorruptRecordBatch;
        msg_len = @intCast(l);
        fb_off = 8;
    } else {
        msg_len = first_u32;
        fb_off = 4;
    }
    if (fb_off + msg_len > meta_slice.len) return error.CorruptRecordBatch;

    const fb: FbBuf = .{ .data = meta_slice[fb_off .. fb_off + msg_len] };
    const msg = try fb.rootTable();
    const header_type = try msg.fieldU8(1, 0);
    if (header_type != 3) return error.CorruptRecordBatch; // 3 = RecordBatch

    const rb = (try msg.fieldTable(2)) orelse return error.CorruptRecordBatch;
    const num_rows_i = try rb.fieldI64(0, 0);
    if (num_rows_i < 0) return error.CorruptRecordBatch;

    const bufs_vec = (try rb.fieldVector(2)) orelse FbVector{ .len = 0, .data_pos = 0 };
    const buffers = try aa.alloc(BufferDesc, bufs_vec.len);
    for (0..bufs_vec.len) |i| {
        const bo = bufs_vec.data_pos + i * 16;
        const off_i = try fb.readI64(bo);
        const len_i = try fb.readI64(bo + 8);
        if (off_i < 0 or len_i < 0) return error.CorruptRecordBatch;
        buffers[i] = .{ .offset = @intCast(off_i), .length = @intCast(len_i) };
    }

    var codec: CompressionCodec = .none;
    if (try rb.fieldTable(3)) |comp_tbl| {
        const c_raw = try comp_tbl.fieldI8(0, 0);
        const method = try comp_tbl.fieldI8(1, 0);
        if (method != 0) return error.UnsupportedCompression;
        codec = @fromBackingInt(@intCast(c_raw));
    }

    return .{
        .num_rows = @intCast(num_rows_i),
        .codec = codec,
        .buffers = buffers,
        .body = body,
    };
}

const BufSlice = struct {
    bytes: []const u8,
    owned: bool,
};

fn sliceAndDecompress(
    allocator: Allocator,
    bm: BatchMeta,
    desc: BufferDesc,
    max_buffer_size: usize,
) Error!BufSlice {
    if (desc.length == 0) return .{ .bytes = &.{}, .owned = false };
    const end = std.math.add(usize, desc.offset, desc.length) catch return error.CorruptRecordBatch;
    if (end > bm.body.len) return error.CorruptRecordBatch;
    const raw = bm.body[desc.offset..end];

    if (bm.codec == .none) {
        return .{ .bytes = raw, .owned = false };
    }

    // Arrow BodyCompressionMethod.BUFFER prepends an i64 LE uncompressed_length.
    // -1 means this individual buffer was left uncompressed.
    if (raw.len < 8) return error.CorruptRecordBatch;
    const uncomp_i64 = std.mem.readInt(i64, raw[0..8], .little);
    const payload = raw[8..];
    if (uncomp_i64 == -1) {
        return .{ .bytes = payload, .owned = false };
    }
    if (uncomp_i64 < 0) return error.CorruptRecordBatch;
    const uncomp_len = std.math.cast(usize, uncomp_i64) orelse return error.BufferTooLarge;
    if (uncomp_len > max_buffer_size) return error.BufferTooLarge;

    return switch (bm.codec) {
        .lz4_frame => .{ .bytes = try lz4.decompressFrame(allocator, payload, max_buffer_size), .owned = true },
        .zstd => .{ .bytes = try zstd.decompressSlice(allocator, payload, max_buffer_size), .owned = true },
        else => error.UnsupportedCompression,
    };
}

fn initColumnData(aa: Allocator, dt: DataType, n: usize, nullable: bool) Error!ColumnData {
    const validity: ?[]bool = if (nullable) blk: {
        const v = try aa.alloc(bool, n);
        @memset(v, true);
        break :blk v;
    } else null;

    const values: ColumnData.Values = switch (dt) {
        .boolean => .{ .boolean = try aa.alloc(bool, n) },
        .int8 => .{ .int8 = try aa.alloc(i8, n) },
        .int16 => .{ .int16 = try aa.alloc(i16, n) },
        .int32 => .{ .int32 = try aa.alloc(i32, n) },
        .int64 => .{ .int64 = try aa.alloc(i64, n) },
        .uint8 => .{ .uint8 = try aa.alloc(u8, n) },
        .uint16 => .{ .uint16 = try aa.alloc(u16, n) },
        .uint32 => .{ .uint32 = try aa.alloc(u32, n) },
        .uint64 => .{ .uint64 = try aa.alloc(u64, n) },
        .float32 => .{ .float32 = try aa.alloc(f32, n) },
        .float64 => .{ .float64 = try aa.alloc(f64, n) },
        .utf8, .large_utf8 => .{ .utf8 = try aa.alloc([]const u8, n) },
        .binary, .large_binary => .{ .binary = try aa.alloc([]const u8, n) },
        .fixed_size_binary => .{ .fixed_size_binary = try aa.alloc([]const u8, n) },
    };
    return .{ .arena = undefined, .values = values, .validity = validity };
}

fn decodeFixedColumn(
    aa: Allocator,
    dt: DataType,
    raw: []const u8,
    col_data: *ColumnData,
    row_off: usize,
    n: usize,
) Error!void {
    switch (dt) {
        .boolean => {
            if (raw.len < (n + 7) / 8) return error.CorruptRecordBatch;
            const dst = col_data.values.boolean[row_off .. row_off + n];
            for (0..n) |i| dst[i] = ((raw[i >> 3] >> @intCast(i & 7)) & 1) != 0;
        },
        .int8 => {
            if (raw.len < n) return error.CorruptRecordBatch;
            const dst = col_data.values.int8[row_off .. row_off + n];
            for (0..n) |i| dst[i] = @bitCast(raw[i]);
        },
        .uint8 => {
            if (raw.len < n) return error.CorruptRecordBatch;
            @memcpy(col_data.values.uint8[row_off .. row_off + n], raw[0..n]);
        },
        .int16 => {
            if (raw.len < n * 2) return error.CorruptRecordBatch;
            const dst = col_data.values.int16[row_off .. row_off + n];
            for (0..n) |i| dst[i] = std.mem.readInt(i16, raw[i * 2 ..][0..2], .little);
        },
        .uint16 => {
            if (raw.len < n * 2) return error.CorruptRecordBatch;
            const dst = col_data.values.uint16[row_off .. row_off + n];
            for (0..n) |i| dst[i] = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
        },
        .int32 => {
            if (raw.len < n * 4) return error.CorruptRecordBatch;
            const dst = col_data.values.int32[row_off .. row_off + n];
            for (0..n) |i| dst[i] = std.mem.readInt(i32, raw[i * 4 ..][0..4], .little);
        },
        .uint32 => {
            if (raw.len < n * 4) return error.CorruptRecordBatch;
            const dst = col_data.values.uint32[row_off .. row_off + n];
            for (0..n) |i| dst[i] = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
        },
        .int64 => {
            if (raw.len < n * 8) return error.CorruptRecordBatch;
            const dst = col_data.values.int64[row_off .. row_off + n];
            for (0..n) |i| dst[i] = std.mem.readInt(i64, raw[i * 8 ..][0..8], .little);
        },
        .uint64 => {
            if (raw.len < n * 8) return error.CorruptRecordBatch;
            const dst = col_data.values.uint64[row_off .. row_off + n];
            for (0..n) |i| dst[i] = std.mem.readInt(u64, raw[i * 8 ..][0..8], .little);
        },
        .float32 => {
            if (raw.len < n * 4) return error.CorruptRecordBatch;
            const dst = col_data.values.float32[row_off .. row_off + n];
            for (0..n) |i| dst[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        },
        .float64 => {
            if (raw.len < n * 8) return error.CorruptRecordBatch;
            const dst = col_data.values.float64[row_off .. row_off + n];
            for (0..n) |i| dst[i] = @bitCast(std.mem.readInt(u64, raw[i * 8 ..][0..8], .little));
        },
        .fixed_size_binary => |bw| {
            const stride: usize = bw;
            if (raw.len < n * stride) return error.CorruptRecordBatch;
            const dst = col_data.values.fixed_size_binary[row_off .. row_off + n];
            for (0..n) |i| {
                dst[i] = try aa.dupe(u8, raw[i * stride .. (i + 1) * stride]);
            }
        },
        else => unreachable,
    }
}

fn decodeVarBinaryColumn(
    aa: Allocator,
    dt: DataType,
    offs_raw: []const u8,
    bytes_raw: []const u8,
    col_data: *ColumnData,
    row_off: usize,
    n: usize,
) Error!void {
    const dst = switch (col_data.values) {
        .utf8 => |s| s[row_off .. row_off + n],
        .binary => |s| s[row_off .. row_off + n],
        else => unreachable,
    };
    const is_large = (dt == .large_utf8 or dt == .large_binary);
    if (is_large) {
        if (offs_raw.len < (n + 1) * 8) return error.CorruptRecordBatch;
        for (0..n) |i| {
            const s_i = std.mem.readInt(i64, offs_raw[i * 8 ..][0..8], .little);
            const e_i = std.mem.readInt(i64, offs_raw[(i + 1) * 8 ..][0..8], .little);
            if (s_i < 0 or e_i < s_i) return error.CorruptRecordBatch;
            const s: usize = @intCast(s_i);
            const e: usize = @intCast(e_i);
            if (e > bytes_raw.len) return error.CorruptRecordBatch;
            dst[i] = try aa.dupe(u8, bytes_raw[s..e]);
        }
    } else {
        if (offs_raw.len < (n + 1) * 4) return error.CorruptRecordBatch;
        for (0..n) |i| {
            const s_i = std.mem.readInt(i32, offs_raw[i * 4 ..][0..4], .little);
            const e_i = std.mem.readInt(i32, offs_raw[(i + 1) * 4 ..][0..4], .little);
            if (s_i < 0 or e_i < s_i) return error.CorruptRecordBatch;
            const s: usize = @intCast(s_i);
            const e: usize = @intCast(e_i);
            if (e > bytes_raw.len) return error.CorruptRecordBatch;
            dst[i] = try aa.dupe(u8, bytes_raw[s..e]);
        }
    }
}

test "arrow_ipc rejects invalid magic" {
    const alloc = std.testing.allocator;
    try std.testing.expectError(error.NotArrowIpc, ArrowFile.openSlice(alloc, ""));
    try std.testing.expectError(error.NotArrowIpc, ArrowFile.openSlice(alloc, "NOT_ARROW1_AT_ALL_1234"));
}
