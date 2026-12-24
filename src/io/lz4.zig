//! Pure-Zig LZ4 raw block and LZ4 Frame format compressor / decompressor.
//!
//! Supports:
//! - Raw LZ4 block (`decompressBlock`, `compressBlock`) — used by Parquet `LZ4_RAW`
//!   and custom block stores.
//! - Standard LZ4 Frame format (`magic = 0x184D2204`, `decompressFrame`, `compressFrame`)
//!   with xxHash32 header/content checksum verification — used by `.lz4` files and
//!   Apache Arrow IPC `LZ4_FRAME` buffer compression.
//!
//! Zero external dependencies, WASM-safe, pre-allocation `max_size` enforcement.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{
    InvalidLz4,
    OutputTooLarge,
    TruncatedInput,
    UnsupportedFrameFeature,
    ChecksumMismatch,
} || Allocator.Error;

pub const frame_magic: u32 = 0x184D2204;
pub const frame_magic_bytes = [4]u8{ 0x04, 0x22, 0x4D, 0x18 };
pub const default_max_size: usize = 256 * 1024 * 1024;

pub fn isFrameMagic(data: []const u8) bool {
    return data.len >= 4 and std.mem.eql(u8, data[0..4], &frame_magic_bytes);
}

pub fn hasExtension(path: []const u8) bool {
    return path.len >= 4 and std.ascii.endsWithIgnoreCase(path, ".lz4");
}

// ============================================================================
// Raw LZ4 Block Format
// ============================================================================

/// Decompress a raw LZ4 block into caller-supplied `dst` (exact or upper-bound size).
/// Returns the number of bytes written.
pub fn decompressBlockInto(dst: []u8, src: []const u8) Error!usize {
    var si: usize = 0;
    var di: usize = 0;

    while (si < src.len) {
        const token = src[si];
        si += 1;

        // Literal length.
        var lit_len: usize = token >> 4;
        if (lit_len == 15) {
            while (true) {
                if (si >= src.len) return error.TruncatedInput;
                const b = src[si];
                si += 1;
                lit_len = std.math.add(usize, lit_len, b) catch return error.InvalidLz4;
                if (b != 255) break;
            }
        }
        if (lit_len > src.len - si) return error.TruncatedInput;
        if (lit_len > dst.len - di) return error.OutputTooLarge;
        @memcpy(dst[di .. di + lit_len], src[si .. si + lit_len]);
        si += lit_len;
        di += lit_len;

        // Last sequence ends after literals (no match offset follows).
        if (si >= src.len) break;

        if (src.len - si < 2) return error.TruncatedInput;
        const offset: usize = std.mem.readInt(u16, src[si..][0..2], .little);
        si += 2;
        if (offset == 0 or offset > di) return error.InvalidLz4;

        var match_len: usize = (token & 0x0f) + 4;
        if ((token & 0x0f) == 15) {
            while (true) {
                if (si >= src.len) return error.TruncatedInput;
                const b = src[si];
                si += 1;
                match_len = std.math.add(usize, match_len, b) catch return error.InvalidLz4;
                if (b != 255) break;
            }
        }
        if (match_len > dst.len - di) return error.OutputTooLarge;

        if (offset >= match_len) {
            @memcpy(dst[di .. di + match_len], dst[di - offset .. di - offset + match_len]);
            di += match_len;
        } else {
            for (0..match_len) |_| {
                dst[di] = dst[di - offset];
                di += 1;
            }
        }
    }

    return di;
}

/// Decompress a raw LZ4 block with known uncompressed size (e.g., Parquet `LZ4_RAW`).
pub fn decompressBlock(allocator: Allocator, src: []const u8, uncompressed_size: usize, max_size: usize) Error![]u8 {
    if (uncompressed_size > max_size) return error.OutputTooLarge;
    const out = try allocator.alloc(u8, uncompressed_size);
    errdefer allocator.free(out);
    const written = try decompressBlockInto(out, src);
    if (written != uncompressed_size) return error.InvalidLz4;
    return out;
}

/// Compress `src` into a raw LZ4 block using a compact 4-byte hash table.
pub fn compressBlock(allocator: Allocator, src: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    if (src.len == 0) return out.toOwnedSlice(allocator);

    try out.ensureTotalCapacity(allocator, src.len + src.len / 255 + 16);

    const table_bits = 12;
    const table_size = 1 << table_bits;
    var table: [table_size]u32 = @splat(0);

    var anchor: usize = 0;
    var ip: usize = 0;
    // LZ4 spec requires the last 5 bytes to be literals, and matches must not start in the last 12 bytes.
    const mflimit = if (src.len >= 12) src.len - 12 else 0;
    const match_limit = if (src.len >= 5) src.len - 5 else 0;

    while (ip < mflimit) {
        const cur = std.mem.readInt(u32, src[ip..][0..4], .little);
        const h: usize = @intCast((cur *% 2654435761) >> (32 - table_bits));
        const candidate: usize = table[h];
        table[h] = @intCast(ip);

        if (ip > candidate and ip - candidate <= 65535 and
            std.mem.readInt(u32, src[candidate..][0..4], .little) == cur)
        {
            const lit_len = ip - anchor;
            var match_len: usize = 4;
            while (ip + match_len < match_limit and src[candidate + match_len] == src[ip + match_len]) {
                match_len += 1;
            }
            const ml_code = match_len - 4;
            const tok_lit: u8 = @intCast(@min(lit_len, @as(usize, 15)));
            const tok_mat: u8 = @intCast(@min(ml_code, @as(usize, 15)));
            try out.append(allocator, (tok_lit << 4) | tok_mat);

            if (lit_len >= 15) try appendVarLen(allocator, &out, lit_len - 15);
            try out.appendSlice(allocator, src[anchor..ip]);

            const offset: u16 = @intCast(ip - candidate);
            try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u16, offset)));
            if (ml_code >= 15) try appendVarLen(allocator, &out, ml_code - 15);

            ip += match_len;
            anchor = ip;
        } else {
            ip += 1;
        }
    }

    // Final literals sequence.
    const rem_lit = src.len - anchor;
    const tok_lit: u8 = @intCast(@min(rem_lit, @as(usize, 15)));
    try out.append(allocator, tok_lit << 4);
    if (rem_lit >= 15) try appendVarLen(allocator, &out, rem_lit - 15);
    try out.appendSlice(allocator, src[anchor..]);

    return out.toOwnedSlice(allocator);
}

fn appendVarLen(allocator: Allocator, out: *std.ArrayList(u8), len_in: usize) Allocator.Error!void {
    var rem = len_in;
    while (rem >= 255) {
        try out.append(allocator, 255);
        rem -= 255;
    }
    try out.append(allocator, @intCast(rem));
}

// ============================================================================
// LZ4 Frame Format (0x184D2204, with xxHash32 verification)
// ============================================================================

/// Decompress an LZ4 Frame (`.lz4`, Arrow IPC `LZ4_FRAME`) enforcing `max_size`.
/// Supports independent blocks, content size, block checksums, and content checksums.
pub fn decompressFrame(allocator: Allocator, src: []const u8, max_size: usize) Error![]u8 {
    if (src.len < 7 or !isFrameMagic(src)) return error.InvalidLz4;
    var pos: usize = 4;

    const flg = src[pos];
    const bd = src[pos + 1];
    pos += 2;

    const version = (flg >> 6) & 0x03;
    if (version != 1) return error.InvalidLz4;
    const b_indep = ((flg >> 5) & 1) != 0;
    const b_checksum = ((flg >> 4) & 1) != 0;
    const c_size = ((flg >> 3) & 1) != 0;
    const c_checksum = ((flg >> 2) & 1) != 0;
    const dict_id = (flg & 1) != 0;

    if (dict_id) return error.UnsupportedFrameFeature;

    const max_block_id = (bd >> 4) & 0x07;
    const max_block_size: usize = switch (max_block_id) {
        4 => 64 * 1024,
        5 => 256 * 1024,
        6 => 1024 * 1024,
        7 => 4 * 1024 * 1024,
        else => return error.InvalidLz4,
    };

    var content_size: ?usize = null;
    if (c_size) {
        if (src.len - pos < 8) return error.TruncatedInput;
        const cs_u64 = std.mem.readInt(u64, src[pos..][0..8], .little);
        if (cs_u64 > max_size) return error.OutputTooLarge;
        content_size = @intCast(cs_u64);
        pos += 8;
    }

    if (pos >= src.len) return error.TruncatedInput;
    const hc = src[pos];
    const computed_hc: u8 = @truncate(std.hash.XxHash32.hash(0, src[4..pos]) >> 8);
    if (hc != computed_hc) return error.ChecksumMismatch;
    pos += 1;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    if (content_size) |cs| try out.ensureTotalCapacity(allocator, cs);

    const block_buf = try allocator.alloc(u8, max_block_size);
    defer allocator.free(block_buf);

    while (true) {
        if (src.len - pos < 4) return error.TruncatedInput;
        const block_hdr = std.mem.readInt(u32, src[pos..][0..4], .little);
        pos += 4;
        if (block_hdr == 0) break; // EndMark

        const is_uncompressed = (block_hdr & 0x8000_0000) != 0;
        const block_size: usize = block_hdr & 0x7fff_ffff;
        if (block_size > src.len - pos) return error.TruncatedInput;
        const block_bytes = src[pos .. pos + block_size];
        pos += block_size;

        if (b_checksum) {
            if (src.len - pos < 4) return error.TruncatedInput;
            const expected_bc = std.mem.readInt(u32, src[pos..][0..4], .little);
            pos += 4;
            if (std.hash.XxHash32.hash(0, block_bytes) != expected_bc) return error.ChecksumMismatch;
        }

        if (is_uncompressed) {
            if (block_bytes.len > max_size - out.items.len) return error.OutputTooLarge;
            try out.appendSlice(allocator, block_bytes);
        } else {
            if (!b_indep) {
                // Dependent blocks may back-reference up to 64 KiB of previous output.
                const prev_len = @min(out.items.len, @as(usize, 64 * 1024));
                const cap_needed = prev_len + max_block_size;
                const dep_buf = try allocator.alloc(u8, cap_needed);
                defer allocator.free(dep_buf);
                @memcpy(dep_buf[0..prev_len], out.items[out.items.len - prev_len ..]);
                const written = try decompressBlockWithPrefix(dep_buf, prev_len, block_bytes);
                if (written > max_size - out.items.len) return error.OutputTooLarge;
                try out.appendSlice(allocator, dep_buf[prev_len .. prev_len + written]);
            } else {
                const written = try decompressBlockInto(block_buf, block_bytes);
                if (written > max_size - out.items.len) return error.OutputTooLarge;
                try out.appendSlice(allocator, block_buf[0..written]);
            }
        }
    }

    if (c_checksum) {
        if (src.len - pos < 4) return error.TruncatedInput;
        const expected_cc = std.mem.readInt(u32, src[pos..][0..4], .little);
        if (std.hash.XxHash32.hash(0, out.items) != expected_cc) return error.ChecksumMismatch;
    }

    if (content_size) |cs| {
        if (out.items.len != cs) return error.InvalidLz4;
    }

    return out.toOwnedSlice(allocator);
}

fn decompressBlockWithPrefix(dst: []u8, prefix_len: usize, src: []const u8) Error!usize {
    var si: usize = 0;
    var di: usize = prefix_len;

    while (si < src.len) {
        const token = src[si];
        si += 1;

        var lit_len: usize = token >> 4;
        if (lit_len == 15) {
            while (true) {
                if (si >= src.len) return error.TruncatedInput;
                const b = src[si];
                si += 1;
                lit_len = std.math.add(usize, lit_len, b) catch return error.InvalidLz4;
                if (b != 255) break;
            }
        }
        if (lit_len > src.len - si) return error.TruncatedInput;
        if (lit_len > dst.len - di) return error.OutputTooLarge;
        @memcpy(dst[di .. di + lit_len], src[si .. si + lit_len]);
        si += lit_len;
        di += lit_len;

        if (si >= src.len) break;
        if (src.len - si < 2) return error.TruncatedInput;
        const offset: usize = std.mem.readInt(u16, src[si..][0..2], .little);
        si += 2;
        if (offset == 0 or offset > di) return error.InvalidLz4;

        var match_len: usize = (token & 0x0f) + 4;
        if ((token & 0x0f) == 15) {
            while (true) {
                if (si >= src.len) return error.TruncatedInput;
                const b = src[si];
                si += 1;
                match_len = std.math.add(usize, match_len, b) catch return error.InvalidLz4;
                if (b != 255) break;
            }
        }
        if (match_len > dst.len - di) return error.OutputTooLarge;
        if (offset >= match_len) {
            @memcpy(dst[di .. di + match_len], dst[di - offset .. di - offset + match_len]);
            di += match_len;
        } else {
            for (0..match_len) |_| {
                dst[di] = dst[di - offset];
                di += 1;
            }
        }
    }
    return di - prefix_len;
}

/// Compress `src` into a standard LZ4 Frame with independent 64 KiB blocks,
/// content size header, and xxHash32 content checksum.
pub fn compressFrame(allocator: Allocator, src: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, &frame_magic_bytes);
    // FLG: version=01, B.Indep=1, B.Checksum=0, C.Size=1, C.Checksum=1 -> 0b01_1_0_1_1_0_0 = 0x6C
    // BD:  Block MaxSize=4 (64 KiB) -> 0x40
    var hdr_desc: [10]u8 = undefined;
    hdr_desc[0] = 0x6C;
    hdr_desc[1] = 0x40;
    std.mem.writeInt(u64, hdr_desc[2..10], @intCast(src.len), .little);
    try out.appendSlice(allocator, &hdr_desc);
    const hc: u8 = @truncate(std.hash.XxHash32.hash(0, &hdr_desc) >> 8);
    try out.append(allocator, hc);

    const max_blk: usize = 64 * 1024;
    var off: usize = 0;
    while (off < src.len) {
        const n = @min(max_blk, src.len - off);
        const chunk = src[off .. off + n];
        const comp = try compressBlock(allocator, chunk);
        defer allocator.free(comp);

        if (comp.len < chunk.len) {
            try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, @intCast(comp.len))));
            try out.appendSlice(allocator, comp);
        } else {
            const raw_hdr: u32 = @as(u32, @intCast(chunk.len)) | 0x8000_0000;
            try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, raw_hdr)));
            try out.appendSlice(allocator, chunk);
        }
        off += n;
    }

    // EndMark (4 zero bytes) + xxHash32 content checksum.
    try out.appendSlice(allocator, &.{ 0, 0, 0, 0 });
    const cc = std.hash.XxHash32.hash(0, src);
    try out.appendSlice(allocator, &std.mem.toBytes(std.mem.nativeToLittle(u32, cc)));
    return out.toOwnedSlice(allocator);
}

test "lz4 raw block and frame round-trip + corruption checks" {
    const alloc = std.testing.allocator;
    var big: [1024]u8 = undefined;
    const pat = "HETATM 1234  O   HOH A 501      12.345  67.890  -1.234  1.00 20.00\n";
    var p: usize = 0;
    while (p < big.len) {
        const n = @min(pat.len, big.len - p);
        @memcpy(big[p .. p + n], pat[0..n]);
        p += n;
    }

    const cases = [_][]const u8{ "", "x", "short text", &big };
    for (cases) |plain| {
        const blk = try compressBlock(alloc, plain);
        defer alloc.free(blk);
        const dec_blk = try decompressBlock(alloc, blk, plain.len, default_max_size);
        defer alloc.free(dec_blk);
        try std.testing.expectEqualStrings(plain, dec_blk);

        const frm = try compressFrame(alloc, plain);
        defer alloc.free(frm);
        try std.testing.expect(isFrameMagic(frm));
        const dec_frm = try decompressFrame(alloc, frm, default_max_size);
        defer alloc.free(dec_frm);
        try std.testing.expectEqualStrings(plain, dec_frm);
    }

    // Check max_size bound and checksum mismatch.
    const frm = try compressFrame(alloc, &big);
    defer alloc.free(frm);
    try std.testing.expectError(error.OutputTooLarge, decompressFrame(alloc, frm, 512));
    frm[frm.len - 1] ^= 0xff;
    try std.testing.expectError(error.ChecksumMismatch, decompressFrame(alloc, frm, default_max_size));
}
