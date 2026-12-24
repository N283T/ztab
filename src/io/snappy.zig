//! Pure-Zig Snappy raw block compressor and decompressor.
//!
//! Implements the Google Snappy block format (used by Apache Parquet, LevelDB,
//! RocksDB, and Avro). Zero external dependencies, WASM-safe, and enforces an
//! explicit `max_size` bound before allocating output memory.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{
    InvalidSnappy,
    OutputTooLarge,
    TruncatedInput,
} || Allocator.Error;

/// Default maximum decompressed block size (256 MiB).
pub const default_max_size: usize = 256 * 1024 * 1024;

/// Peek the uncompressed length prefix of a raw Snappy block without decompressing.
pub fn uncompressedLength(src: []const u8) Error!struct { len: usize, header_bytes: usize } {
    var result: u64 = 0;
    var shift: u6 = 0;
    var i: usize = 0;
    while (i < src.len and i < 5) : (i += 1) {
        const b = src[i];
        // The 5th byte in a 32-bit Snappy varint can only carry 4 payload bits.
        if (i == 4 and b > 0x0f) return error.InvalidSnappy;
        result |= @as(u64, b & 0x7f) << shift;
        if ((b & 0x80) == 0) {
            return .{ .len = @intCast(result), .header_bytes = i + 1 };
        }
        shift += 7;
    }
    return error.InvalidSnappy;
}

/// Decompress a raw Snappy block into a newly allocated buffer, enforcing `max_size`
/// prior to allocation. WASM-safe.
pub fn decompressSlice(allocator: Allocator, src: []const u8, max_size: usize) Error![]u8 {
    const hdr = try uncompressedLength(src);
    if (hdr.len > max_size) return error.OutputTooLarge;

    const out = try allocator.alloc(u8, hdr.len);
    errdefer allocator.free(out);

    const written = try decompressInto(out, src);
    if (written != hdr.len) return error.InvalidSnappy;
    return out;
}

/// Decompress a raw Snappy block into caller-supplied `dst` (which must be at least
/// `uncompressedLength(src).len` bytes). Returns the number of bytes written.
pub fn decompressInto(dst: []u8, src: []const u8) Error!usize {
    const hdr = try uncompressedLength(src);
    if (hdr.len > dst.len) return error.OutputTooLarge;

    var si: usize = hdr.header_bytes;
    var di: usize = 0;

    while (si < src.len) {
        const tag = src[si];
        si += 1;
        const elem_type = tag & 0x03;

        if (elem_type == 0) {
            // Literal run.
            const code: usize = tag >> 2;
            var lit_len: usize = undefined;
            if (code < 60) {
                lit_len = code + 1;
            } else {
                const extra_bytes = code - 59; // 1..4
                if (extra_bytes > src.len - si) return error.TruncatedInput;
                var v: u32 = 0;
                for (0..extra_bytes) |k| {
                    v |= @as(u32, src[si + k]) << @intCast(k * 8);
                }
                si += extra_bytes;
                lit_len = @as(usize, v) + 1;
            }
            if (lit_len > src.len - si) return error.TruncatedInput;
            if (lit_len > hdr.len - di) return error.InvalidSnappy;
            @memcpy(dst[di .. di + lit_len], src[si .. si + lit_len]);
            si += lit_len;
            di += lit_len;
        } else {
            // Back-reference copy.
            var copy_len: usize = undefined;
            var offset: usize = undefined;
            switch (elem_type) {
                1 => {
                    // 1-byte offset: len = ((tag >> 2) & 7) + 4, offset = ((tag & 0xe0) << 3) | next
                    if (si >= src.len) return error.TruncatedInput;
                    copy_len = @as(usize, (tag >> 2) & 0x07) + 4;
                    offset = (@as(usize, tag & 0xe0) << 3) | src[si];
                    si += 1;
                },
                2 => {
                    // 2-byte little-endian offset: len = (tag >> 2) + 1
                    if (src.len - si < 2) return error.TruncatedInput;
                    copy_len = @as(usize, tag >> 2) + 1;
                    offset = std.mem.readInt(u16, src[si..][0..2], .little);
                    si += 2;
                },
                3 => {
                    // 4-byte little-endian offset: len = (tag >> 2) + 1
                    if (src.len - si < 4) return error.TruncatedInput;
                    copy_len = @as(usize, tag >> 2) + 1;
                    offset = std.mem.readInt(u32, src[si..][0..4], .little);
                    si += 4;
                },
                else => unreachable,
            }

            if (offset == 0 or offset > di) return error.InvalidSnappy;
            if (copy_len > hdr.len - di) return error.InvalidSnappy;

            if (offset >= copy_len) {
                @memcpy(dst[di .. di + copy_len], dst[di - offset .. di - offset + copy_len]);
                di += copy_len;
            } else {
                // Overlapping copy (RLE pattern).
                for (0..copy_len) |_| {
                    dst[di] = dst[di - offset];
                    di += 1;
                }
            }
        }
    }

    if (di != hdr.len) return error.InvalidSnappy;
    return di;
}

/// Compress `src` into a raw Snappy block using a compact 4-byte hash table.
/// WASM-safe.
pub fn compressSlice(allocator: Allocator, src: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    // Reserve conservative upper bound for header + literals.
    try out.ensureTotalCapacity(allocator, 10 + src.len + src.len / 6);

    // Emit varint uncompressed length.
    var rem: usize = src.len;
    while (rem >= 0x80) {
        try out.append(allocator, @intCast((rem & 0x7f) | 0x80));
        rem >>= 7;
    }
    try out.append(allocator, @intCast(rem));

    if (src.len == 0) return out.toOwnedSlice(allocator);

    const table_bits = 12;
    const table_size = 1 << table_bits;
    var table: [table_size]u32 = @splat(0);

    var next_emit: usize = 0;
    var ip: usize = 0;
    const ip_limit = if (src.len >= 15) src.len - 15 else 0;

    while (ip < ip_limit) {
        const cur = std.mem.readInt(u32, src[ip..][0..4], .little);
        const h = hash4(cur, table_bits);
        const candidate: usize = table[h];
        table[h] = @intCast(ip);

        if (ip > candidate and ip - candidate <= 65535 and
            std.mem.readInt(u32, src[candidate..][0..4], .little) == cur)
        {
            if (ip > next_emit) {
                try emitLiteral(allocator, &out, src[next_emit..ip]);
            }
            // Extend match as far as possible.
            var match_len: usize = 4;
            while (ip + match_len < src.len and src[candidate + match_len] == src[ip + match_len]) {
                match_len += 1;
            }
            const offset = ip - candidate;
            try emitCopy(allocator, &out, offset, match_len);
            ip += match_len;
            next_emit = ip;
        } else {
            ip += 1;
        }
    }

    if (next_emit < src.len) {
        try emitLiteral(allocator, &out, src[next_emit..]);
    }

    return out.toOwnedSlice(allocator);
}

inline fn hash4(v: u32, comptime bits: u5) usize {
    return @intCast((v *% 0x1e35a7bd) >> @intCast(32 - @as(u6, bits)));
}

fn emitLiteral(allocator: Allocator, out: *std.ArrayList(u8), lit: []const u8) Allocator.Error!void {
    const n = lit.len - 1;
    if (n < 60) {
        try out.append(allocator, @intCast(n << 2));
    } else if (n < (1 << 8)) {
        try out.append(allocator, 60 << 2);
        try out.append(allocator, @intCast(n));
    } else if (n < (1 << 16)) {
        try out.append(allocator, 61 << 2);
        try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u16, @intCast(n))));
    } else if (n < (1 << 24)) {
        try out.append(allocator, 62 << 2);
        try out.append(allocator, @intCast(n & 0xff));
        try out.append(allocator, @intCast((n >> 8) & 0xff));
        try out.append(allocator, @intCast((n >> 16) & 0xff));
    } else {
        try out.append(allocator, 63 << 2);
        try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, @intCast(n))));
    }
    try out.appendSlice(allocator, lit);
}

fn emitCopy(allocator: Allocator, out: *std.ArrayList(u8), offset: usize, len_in: usize) Allocator.Error!void {
    var len = len_in;
    while (len > 0) {
        const chunk: usize = @min(len, 64);
        if (chunk <= 11 and chunk >= 4 and offset < 2048) {
            const tag: u8 = 1 | @as(u8, @intCast((chunk - 4) << 2)) | @as(u8, @intCast((offset >> 8) << 5));
            try out.append(allocator, tag);
            try out.append(allocator, @intCast(offset & 0xff));
        } else {
            const tag: u8 = 2 | @as(u8, @intCast((chunk - 1) << 2));
            try out.append(allocator, tag);
            try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u16, @intCast(offset))));
        }
        len -= chunk;
    }
}

test "snappy round-trip empty, literals, RLE, and structured text" {
    const alloc = std.testing.allocator;
    const cases = [_][]const u8{
        "",
        "a",
        "hello snappy world!",
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "ABCDABCDABCDABCDABCDABCDABCDABCDABCDABCDABCDABCDABCDABCDABCDABCD",
        "ATOM      1  N   MET A   1      27.340  24.430   2.614  1.00  9.67           N  \n",
    };

    for (cases) |plain| {
        const comp = try compressSlice(alloc, plain);
        defer alloc.free(comp);
        const decomp = try decompressSlice(alloc, comp, default_max_size);
        defer alloc.free(decomp);
        try std.testing.expectEqualStrings(plain, decomp);
    }

    var repeated: [81 * 20]u8 = undefined;
    const atom_line = "ATOM      1  N   MET A   1      27.340  24.430   2.614  1.00  9.67           N  \n";
    for (0..20) |i| @memcpy(repeated[i * atom_line.len ..][0..atom_line.len], atom_line);
    const comp_rep = try compressSlice(alloc, &repeated);
    defer alloc.free(comp_rep);
    try std.testing.expect(comp_rep.len < repeated.len / 4);
    const decomp_rep = try decompressSlice(alloc, comp_rep, default_max_size);
    defer alloc.free(decomp_rep);
    try std.testing.expectEqualStrings(&repeated, decomp_rep);
}

test "snappy enforces max_size and rejects corrupt blocks" {
    const alloc = std.testing.allocator;
    const plain: [1024]u8 = @splat('Z');
    const comp = try compressSlice(alloc, &plain);
    defer alloc.free(comp);

    try std.testing.expectError(error.OutputTooLarge, decompressSlice(alloc, comp, 512));
    try std.testing.expectError(error.InvalidSnappy, decompressSlice(alloc, &.{}, 1024));
    // Zero-offset copy is invalid.
    try std.testing.expectError(error.InvalidSnappy, decompressSlice(alloc, &.{ 0x05, 0x00, 'A', 0x01, 0x00 }, 1024));
    // Truncated literal.
    try std.testing.expectError(error.TruncatedInput, decompressSlice(alloc, &.{ 0x05, 0x10, 'A' }, 1024));
}
