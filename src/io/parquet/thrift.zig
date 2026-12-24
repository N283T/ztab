//! Minimal Thrift Compact Protocol decoder for Apache Parquet metadata and page headers.
//!
//! Implements the subset of Apache Thrift Compact Protocol required to read
//! Parquet `FileMetaData`, `SchemaElement`, `RowGroup`, `ColumnChunk`, and
//! `PageHeader` structures without external dependencies. WASM-safe.

const std = @import("std");

pub const Error = error{
    UnexpectedEof,
    InvalidVarint,
    InvalidType,
    NestingTooDeep,
    NegativeLength,
};

pub const max_nesting_depth: usize = 32;

/// Compact Protocol wire type IDs (4-bit).
pub const WireType = enum(u4) {
    stop = 0,
    bool_true = 1,
    bool_false = 2,
    byte = 3,
    i16 = 4,
    i32 = 5,
    i64 = 6,
    double = 7,
    binary = 8,
    list = 9,
    set = 10,
    map = 11,
    @"struct" = 12,
    _,

    pub fn fromU4(v: u4) Error!WireType {
        return switch (v) {
            0...12 => @fromBackingInt(@intCast(v)),
            else => error.InvalidType,
        };
    }
};

pub const FieldHeader = struct {
    field_id: i16,
    wire_type: WireType,
};

pub const ListHeader = struct {
    elem_type: WireType,
    size: usize,
};

pub const MapHeader = struct {
    key_type: WireType,
    val_type: WireType,
    size: usize,
};

pub const Reader = struct {
    data: []const u8,
    pos: usize = 0,

    pub fn init(data: []const u8) Reader {
        return .{ .data = data, .pos = 0 };
    }

    pub fn remaining(self: *const Reader) usize {
        return self.data.len - self.pos;
    }

    pub fn readByte(self: *Reader) Error!u8 {
        if (self.pos >= self.data.len) return error.UnexpectedEof;
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    pub fn readBytes(self: *Reader, n: usize) Error![]const u8 {
        if (n > self.data.len - self.pos) return error.UnexpectedEof;
        const s = self.data[self.pos .. self.pos + n];
        self.pos += n;
        return s;
    }

    pub fn readVarint(self: *Reader) Error!u64 {
        var result: u64 = 0;
        var shift: u6 = 0;
        var count: usize = 0;
        while (count < 10) : (count += 1) {
            const b = try self.readByte();
            if (count == 9 and b > 1) return error.InvalidVarint;
            result |= @as(u64, b & 0x7f) << shift;
            if ((b & 0x80) == 0) return result;
            shift += 7;
        }
        return error.InvalidVarint;
    }

    pub fn readZigZagI16(self: *Reader) Error!i16 {
        const u = try self.readVarint();
        const s: i64 = @bitCast((u >> 1) ^ -%(u & 1));
        return std.math.cast(i16, s) orelse return error.InvalidVarint;
    }

    pub fn readZigZagI32(self: *Reader) Error!i32 {
        const u = try self.readVarint();
        const s: i64 = @bitCast((u >> 1) ^ -%(u & 1));
        return std.math.cast(i32, s) orelse return error.InvalidVarint;
    }

    pub fn readZigZagI64(self: *Reader) Error!i64 {
        const u = try self.readVarint();
        return @bitCast((u >> 1) ^ -%(u & 1));
    }

    pub fn readDouble(self: *Reader) Error!f64 {
        const bytes = try self.readBytes(8);
        return @bitCast(std.mem.readInt(u64, bytes[0..8], .little));
    }

    pub fn readBinary(self: *Reader) Error![]const u8 {
        const len_u = try self.readVarint();
        const len = std.math.cast(usize, len_u) orelse return error.UnexpectedEof;
        return self.readBytes(len);
    }

    /// Reads the next field header in a struct, updating `last_field_id`.
    /// Returns `null` on a STOP byte (`0x00`).
    pub fn readFieldHeader(self: *Reader, last_field_id: *i16) Error!?FieldHeader {
        const b = try self.readByte();
        if (b == 0) return null;

        const wire_type = try WireType.fromU4(@truncate(b & 0x0f));
        const delta: u4 = @truncate(b >> 4);
        const field_id: i16 = if (delta == 0)
            try self.readZigZagI16()
        else
            last_field_id.* +% @as(i16, delta);
        last_field_id.* = field_id;
        return .{ .field_id = field_id, .wire_type = wire_type };
    }

    pub fn readListHeader(self: *Reader) Error!ListHeader {
        const b = try self.readByte();
        const size_nibble: u4 = @truncate(b >> 4);
        const elem_type = try WireType.fromU4(@truncate(b & 0x0f));
        const size: usize = if (size_nibble == 0x0f) blk: {
            const v = try self.readVarint();
            break :blk std.math.cast(usize, v) orelse return error.UnexpectedEof;
        } else size_nibble;
        if (size > self.data.len - self.pos) return error.UnexpectedEof;
        return .{ .elem_type = elem_type, .size = size };
    }

    pub fn readMapHeader(self: *Reader) Error!MapHeader {
        const size_u = try self.readVarint();
        if (size_u == 0) {
            return .{ .key_type = .stop, .val_type = .stop, .size = 0 };
        }
        const size = std.math.cast(usize, size_u) orelse return error.UnexpectedEof;
        const kv = try self.readByte();
        if (size > self.data.len - self.pos) return error.UnexpectedEof;
        const key_type = try WireType.fromU4(@truncate(kv >> 4));
        const val_type = try WireType.fromU4(@truncate(kv & 0x0f));
        return .{ .key_type = key_type, .val_type = val_type, .size = size };
    }

    /// Skip a field value (inside a struct, bool fields carry zero payload bytes).
    pub fn skipFieldValue(self: *Reader, wire_type: WireType) Error!void {
        return self.skipValueDepth(wire_type, 0, true);
    }

    fn skipValueDepth(self: *Reader, wire_type: WireType, depth: usize, in_struct: bool) Error!void {
        if (depth >= max_nesting_depth) return error.NestingTooDeep;
        switch (wire_type) {
            .stop => {},
            .bool_true, .bool_false => {
                if (!in_struct) _ = try self.readByte();
            },
            .byte => _ = try self.readByte(),
            .i16, .i32, .i64 => _ = try self.readVarint(),
            .double => _ = try self.readBytes(8),
            .binary => _ = try self.readBinary(),
            .list, .set => {
                const lh = try self.readListHeader();
                for (0..lh.size) |_| {
                    try self.skipValueDepth(lh.elem_type, depth + 1, false);
                }
            },
            .map => {
                const mh = try self.readMapHeader();
                for (0..mh.size) |_| {
                    try self.skipValueDepth(mh.key_type, depth + 1, false);
                    try self.skipValueDepth(mh.val_type, depth + 1, false);
                }
            },
            .@"struct" => {
                var last_id: i16 = 0;
                while (try self.readFieldHeader(&last_id)) |fh| {
                    try self.skipValueDepth(fh.wire_type, depth + 1, true);
                }
            },
            else => return error.InvalidType,
        }
    }
};

test "thrift compact zigzag, field delta, and skip" {
    // Struct with:
    // field 1: i32 = -1 (zigzag 1) -> header (1<<4)|5 = 0x15, val 0x01
    // field 2: binary "hi" -> header (1<<4)|8 = 0x18, len 2, 'h', 'i'
    // field 3: bool true -> header (1<<4)|1 = 0x11
    // field 5: nested struct { field 1: i64 = 42 (zigzag 84=0x54) } -> (2<<4)|12 = 0x2c, 0x16, 0x54, 0x00
    // STOP -> 0x00
    const buf = [_]u8{
        0x15, 0x01,
        0x18, 0x02,
        'h',  'i',
        0x11, 0x2c,
        0x16, 0x54,
        0x00, 0x00,
    };
    var r = Reader.init(&buf);
    var last_id: i16 = 0;

    const f1 = (try r.readFieldHeader(&last_id)).?;
    try std.testing.expectEqual(@as(i16, 1), f1.field_id);
    try std.testing.expectEqual(@as(i32, -1), try r.readZigZagI32());

    const f2 = (try r.readFieldHeader(&last_id)).?;
    try std.testing.expectEqual(@as(i16, 2), f2.field_id);
    try std.testing.expectEqualStrings("hi", try r.readBinary());

    const f3 = (try r.readFieldHeader(&last_id)).?;
    try std.testing.expectEqual(@as(i16, 3), f3.field_id);
    try std.testing.expectEqual(WireType.bool_true, f3.wire_type);

    const f5 = (try r.readFieldHeader(&last_id)).?;
    try std.testing.expectEqual(@as(i16, 5), f5.field_id);
    try r.skipFieldValue(f5.wire_type);

    try std.testing.expectEqual(@as(?FieldHeader, null), try r.readFieldHeader(&last_id));
    try std.testing.expectEqual(@as(usize, 0), r.remaining());
}
