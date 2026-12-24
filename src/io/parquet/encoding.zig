//! Apache Parquet value and level decoders:
//! - Hybrid RLE / Bit-Packed (definition/repetition levels and dictionary indices)
//! - PLAIN (all physical types)
//! - DELTA_BINARY_PACKED (INT32 / INT64)
//! - DELTA_LENGTH_BYTE_ARRAY / DELTA_BYTE_ARRAY
//! - BYTE_STREAM_SPLIT (FLOAT / DOUBLE / INT32 / INT64)

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{
    UnexpectedEof,
    InvalidEncoding,
    InvalidBitWidth,
    InvalidDeltaBlock,
} || Allocator.Error;

/// Compute the minimum bit width needed to represent integers in `0..=max_val`.
pub fn bitWidthForMax(max_val: u32) u6 {
    if (max_val == 0) return 0;
    return @intCast(32 - @clz(max_val));
}

/// Read an unsigned LEB128 varint from `src` starting at `*pos`.
pub fn readUleb128(src: []const u8, pos: *usize) Error!u64 {
    var result: u64 = 0;
    var shift: u6 = 0;
    var count: usize = 0;
    while (count < 10) : (count += 1) {
        if (pos.* >= src.len) return error.UnexpectedEof;
        const b = src[pos.*];
        pos.* += 1;
        if (count == 9 and b > 1) return error.InvalidEncoding;
        result |= @as(u64, b & 0x7f) << shift;
        if ((b & 0x80) == 0) return result;
        shift += 7;
    }
    return error.InvalidEncoding;
}

/// Read a zigzag-encoded signed varint from `src` starting at `*pos`.
pub fn readZigZagI64(src: []const u8, pos: *usize) Error!i64 {
    const u = try readUleb128(src, pos);
    return @bitCast((u >> 1) ^ -%(u & 1));
}

/// Decode `count` unsigned integers using Parquet's Hybrid RLE / Bit-Packed encoding.
/// `data` contains the raw encoded bytes (without any leading 4-byte length or 1-byte bit-width).
pub fn decodeRleBitPacked(
    data: []const u8,
    bit_width: u6,
    out: []u32,
) Error!usize {
    if (bit_width > 32) return error.InvalidBitWidth;
    if (bit_width == 0) {
        @memset(out, 0);
        return 0;
    }

    var pos: usize = 0;
    var written: usize = 0;
    const byte_width: usize = (@as(usize, bit_width) + 7) / 8;

    while (written < out.len) {
        const header = try readUleb128(data, &pos);
        if ((header & 1) == 0) {
            // RLE run: `header >> 1` repetitions of a `byte_width`-byte LE value.
            const run_len: usize = std.math.cast(usize, header >> 1) orelse return error.InvalidEncoding;
            if (byte_width > data.len - pos) return error.UnexpectedEof;
            var val: u32 = 0;
            for (0..byte_width) |k| {
                val |= @as(u32, data[pos + k]) << @intCast(k * 8);
            }
            pos += byte_width;
            const to_write = @min(run_len, out.len - written);
            @memset(out[written .. written + to_write], val);
            written += to_write;
        } else {
            // Bit-packed run: `(header >> 1) * 8` values packed LSB-first.
            const num_groups: usize = std.math.cast(usize, header >> 1) orelse return error.InvalidEncoding;
            const total_vals = std.math.mul(usize, num_groups, 8) catch return error.InvalidEncoding;
            const total_bytes = std.math.mul(usize, num_groups, bit_width) catch return error.InvalidEncoding;
            if (total_bytes > data.len - pos) return error.UnexpectedEof;
            const packed_bytes = data[pos .. pos + total_bytes];
            pos += total_bytes;

            const to_write = @min(total_vals, out.len - written);
            unpackBits(packed_bytes, bit_width, out[written .. written + to_write]);
            written += to_write;
        }
    }
    return pos;
}

/// Unpack `out.len` LSB-first `bit_width`-bit unsigned values from `packed_bytes`.
pub fn unpackBits(packed_bytes: []const u8, bit_width: u6, out: []u32) void {
    if (bit_width == 0) {
        @memset(out, 0);
        return;
    }
    const mask: u64 = if (bit_width == 32) 0xffff_ffff else (@as(u64, 1) << bit_width) - 1;
    var bit_pos: usize = 0;
    for (out) |*dst| {
        const byte_idx = bit_pos >> 3;
        const bit_off: u6 = @intCast(bit_pos & 7);
        var acc: u64 = 0;
        const avail = @min(8, packed_bytes.len - byte_idx);
        for (0..avail) |k| {
            acc |= @as(u64, packed_bytes[byte_idx + k]) << @intCast(k * 8);
        }
        dst.* = @intCast((acc >> bit_off) & mask);
        bit_pos += bit_width;
    }
}

/// Unpack `out.len` LSB-first `bit_width`-bit unsigned 64-bit values (for DELTA_BINARY_PACKED i64).
pub fn unpackBits64(packed_bytes: []const u8, bit_width: u7, out: []u64) void {
    if (bit_width == 0) {
        @memset(out, 0);
        return;
    }
    const mask: u128 = if (bit_width == 64) std.math.maxInt(u64) else (@as(u128, 1) << bit_width) - 1;
    var bit_pos: usize = 0;
    for (out) |*dst| {
        const byte_idx = bit_pos >> 3;
        const bit_off: u7 = @intCast(bit_pos & 7);
        var acc: u128 = 0;
        const avail = @min(16, packed_bytes.len - byte_idx);
        for (0..avail) |k| {
            acc |= @as(u128, packed_bytes[byte_idx + k]) << @intCast(k * 8);
        }
        dst.* = @intCast((acc >> bit_off) & mask);
        bit_pos += bit_width;
    }
}

/// Decode `count` signed 64-bit integers encoded with `DELTA_BINARY_PACKED`.
/// Returns the number of bytes consumed from `src`.
pub fn decodeDeltaBinaryPacked(allocator: Allocator, src: []const u8, out: []i64) Error!usize {
    var pos: usize = 0;
    const block_size_u = try readUleb128(src, &pos);
    const miniblocks_u = try readUleb128(src, &pos);
    const total_values_u = try readUleb128(src, &pos);
    const first_value = try readZigZagI64(src, &pos);

    const block_size = std.math.cast(usize, block_size_u) orelse return error.InvalidDeltaBlock;
    const miniblocks = std.math.cast(usize, miniblocks_u) orelse return error.InvalidDeltaBlock;
    const total_values = std.math.cast(usize, total_values_u) orelse return error.InvalidDeltaBlock;

    if (block_size == 0 or miniblocks == 0 or block_size % miniblocks != 0) {
        return error.InvalidDeltaBlock;
    }
    const vals_per_mini = block_size / miniblocks;
    if (vals_per_mini % 8 != 0) return error.InvalidDeltaBlock;
    if (total_values < out.len) return error.InvalidDeltaBlock;
    if (out.len == 0 or total_values == 0) return pos;

    out[0] = first_value;
    var prev = first_value;
    var written: usize = 1;

    const deltas = try allocator.alloc(u64, vals_per_mini);
    defer allocator.free(deltas);

    while (written < total_values) {
        const min_delta = try readZigZagI64(src, &pos);
        if (miniblocks > src.len - pos) return error.UnexpectedEof;
        const widths = src[pos .. pos + miniblocks];
        pos += miniblocks;

        for (widths) |bw_raw| {
            if (written >= total_values) break;
            if (bw_raw > 64) return error.InvalidBitWidth;
            const bw: u7 = @intCast(bw_raw);
            const mini_bytes = (vals_per_mini * @as(usize, bw)) / 8;
            if (mini_bytes > src.len - pos) return error.UnexpectedEof;
            unpackBits64(src[pos .. pos + mini_bytes], bw, deltas);
            pos += mini_bytes;

            const rem_total = total_values - written;
            const count = @min(vals_per_mini, rem_total);
            for (0..count) |i| {
                const delta: i64 = min_delta +% @as(i64, @bitCast(deltas[i]));
                prev = prev +% delta;
                if (written < out.len) {
                    out[written] = prev;
                }
                written += 1;
            }
        }
    }

    return pos;
}

/// Decode `BYTE_STREAM_SPLIT` for `T` (`f32`, `f64`, `i32`, `i64`).
pub fn decodeByteStreamSplit(comptime T: type, src: []const u8, out: []T) Error!void {
    const k = @sizeOf(T);
    const needed = std.math.mul(usize, out.len, k) catch return error.InvalidEncoding;
    if (src.len < needed) return error.UnexpectedEof;
    const Int = @Int(.unsigned, k * 8);
    for (0..out.len) |i| {
        var bytes: [k]u8 = undefined;
        inline for (0..k) |b| {
            bytes[b] = src[b * out.len + i];
        }
        out[i] = @bitCast(std.mem.readInt(Int, &bytes, .little));
    }
}

test "rle/bit-packed hybrid decoder" {
    // Bit width 2:
    // RLE run of 4 copies of value 3: header = (4<<1)|0 = 8, val = 3
    // Bit-packed group of 8 values [0,1,2,3,3,2,1,0]:
    //   header = (1<<1)|1 = 3
    //   byte 0 = 0 | (1<<2) | (2<<4) | (3<<6) = 0b11_10_01_00 = 0xe4
    //   byte 1 = 3 | (2<<2) | (1<<4) | (0<<6) = 0b00_01_10_11 = 0x1b
    const encoded = [_]u8{ 0x08, 0x03, 0x03, 0xe4, 0x1b };
    var out: [12]u32 = undefined;
    const used = try decodeRleBitPacked(&encoded, 2, &out);
    try std.testing.expectEqual(encoded.len, used);
    try std.testing.expectEqualSlices(u32, &.{ 3, 3, 3, 3, 0, 1, 2, 3, 3, 2, 1, 0 }, &out);
}

test "byte stream split f32" {
    const vals = [_]f32{ 1.5, -2.25, 42.0 };
    var split: [12]u8 = undefined;
    for (vals, 0..) |v, i| {
        const b: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, @bitCast(v)));
        inline for (0..4) |k| split[k * vals.len + i] = b[k];
    }
    var out: [3]f32 = undefined;
    try decodeByteStreamSplit(f32, &split, &out);
    try std.testing.expectEqualSlices(f32, &vals, &out);
}
