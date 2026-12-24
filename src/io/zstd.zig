//! Native Zstandard decompression using Zig 0.17 `std.compress.zstd`.
//!
//! Provenance:
//! - Base: zsasa/src/zstd.zig @ 5802283
//! - Additions: WASM-safe `decompressSlice` / `decompressReader`, `isMagic`, explicit `io: std.Io`.

const std = @import("std");

pub const Error = error{
    OpenFailed,
    ReadFailed,
    FileTooLarge,
    OutOfMemory,
};

const chunk_size = 64 * 1024;
pub const default_max_size: usize = 4 * 1024 * 1024 * 1024;
pub const magic = [4]u8{ 0x28, 0xb5, 0x2f, 0xfd };

pub inline fn isMagic(data: []const u8) bool {
    return data.len >= 4 and std.mem.eql(u8, data[0..4], &magic);
}

pub fn hasExtension(path: []const u8) bool {
    return std.ascii.endsWithIgnoreCase(path, ".zst");
}

pub fn decompressSlice(
    allocator: std.mem.Allocator,
    compressed: []const u8,
    max_size: usize,
) Error![]u8 {
    var reader: std.Io.Reader = .fixed(compressed);
    return decompressReader(allocator, &reader, max_size);
}

pub fn decompressReader(
    allocator: std.mem.Allocator,
    input: *std.Io.Reader,
    max_size: usize,
) Error![]u8 {
    const window_len = std.compress.zstd.default_window_len;
    const zstd_buf = try allocator.alloc(u8, window_len + std.compress.zstd.block_size_max);
    defer allocator.free(zstd_buf);

    var decompress: std.compress.zstd.Decompress = .init(input, zstd_buf, .{
        .window_len = window_len,
    });
    const reader: *std.Io.Reader = &decompress.reader;

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(allocator);

    while (true) {
        if (buf.items.len == max_size) {
            var extra: [1]u8 = undefined;
            const n = reader.readSliceShort(&extra) catch return error.ReadFailed;
            if (n == 0) break;
            return error.FileTooLarge;
        }

        const room = max_size - buf.items.len;
        const want = @min(chunk_size, room);
        try buf.ensureUnusedCapacity(allocator, want);
        const dest = buf.unusedCapacitySlice()[0..want];
        const n = reader.readSliceShort(dest) catch return error.ReadFailed;
        if (n == 0) break;
        buf.items.len += n;
    }

    return buf.toOwnedSlice(allocator);
}

pub fn readFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    max_size: usize,
) Error![]u8 {
    const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return error.OpenFailed;
    defer file.close(io);

    var file_buf: [chunk_size]u8 = undefined;
    var file_reader = file.reader(io, &file_buf);
    return decompressReader(allocator, &file_reader.interface, max_size);
}

test "zstd decompressSlice and limit" {
    const zst_data = [_]u8{
        0x28, 0xb5, 0x2f, 0xfd, 0x24, 0x0c, 0x61, 0x00, 0x00, 0x48, 0x65, 0x6c,
        0x6c, 0x6f, 0x20, 0x77, 0x6f, 0x72, 0x6c, 0x64, 0x0a, 0x8c, 0xa0, 0x38,
        0x9a,
    };
    try std.testing.expect(isMagic(&zst_data));
    const out = try decompressSlice(std.testing.allocator, &zst_data, 12);
    defer std.testing.allocator.free(out);
    try std.testing.expectEqualStrings("Hello world\n", out);
    try std.testing.expectError(error.FileTooLarge, decompressSlice(std.testing.allocator, &zst_data, 5));
}
