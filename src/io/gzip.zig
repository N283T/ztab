//! Native gzip decompression & compression using Zig 0.17 `std.compress.flate`.
//!
//! Provenance:
//! - Base: `zsasa/src/gzip.zig @ 5802283` (multi-member / BGZF support, per-member
//!   CRC32 & ISIZE verification, pre-allocation `max_size` cap, trailing-data rejection).
//! - Simplified for Zig 0.17.1: `PaddedInput` workaround removed (fixed upstream in
//!   ziglang/zig commit `12815e2223`; verified by byte-by-byte dynamic Huffman truncation
//!   tests below).
//! - Additions merged from `zdssp/src/gzip.zig @ c732b92` (`isMagic`),
//!   `zbcif/src/compression.zig @ 9ce0379` (`compressSlice`),
//!   `zhyd/src/gzip.zig @ 8d5b537` (`GzipWriter`), and
//!   `zmine/src/compression.zig @ d325bc1` (streaming `GzipReader`, upgraded with CRC32/ISIZE check).

const std = @import("std");
const flate = std.compress.flate;

pub const Error = error{
    OpenFailed,
    ReadFailed,
    ChecksumMismatch,
    SizeMismatch,
    TrailingData,
    FileTooLarge,
    OutOfMemory,
};

const chunk_size = 64 * 1024;

/// Default maximum decompressed size: 4 GiB.
pub const default_max_size: usize = 4 * 1024 * 1024 * 1024;

pub const magic = [2]u8{ 0x1f, 0x8b };

/// Returns true if `data` starts with the 2-byte gzip magic header.
pub inline fn isMagic(data: []const u8) bool {
    return data.len >= 2 and data[0] == magic[0] and data[1] == magic[1];
}

/// Returns true if `path` ends with `.gz` (case-insensitive).
pub fn hasExtension(path: []const u8) bool {
    return std.ascii.endsWithIgnoreCase(path, ".gz");
}

/// Decompress one or more concatenated gzip members (including BGZF) from an
/// in-memory byte slice, verifying CRC32 and ISIZE for every member and
/// rejecting trailing non-gzip bytes. WASM-safe.
pub fn decompressSlice(
    allocator: std.mem.Allocator,
    compressed: []const u8,
    max_size: usize,
) Error![]u8 {
    var reader: std.Io.Reader = .fixed(compressed);
    return decompressReader(allocator, &reader, max_size);
}

/// Decompress one or more concatenated gzip members (including BGZF) from a
/// `*std.Io.Reader`, verifying CRC32 and ISIZE per member and enforcing
/// `max_size` before each chunk allocation. WASM-safe.
pub fn decompressReader(
    allocator: std.mem.Allocator,
    input: *std.Io.Reader,
    max_size: usize,
) Error![]u8 {
    var window_buf: [flate.max_window_len]u8 = undefined;
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(allocator);

    while (true) {
        try readMember(allocator, input, &window_buf, &buf, max_size);
        if (!try hasNextMember(input)) break;
    }

    return buf.toOwnedSlice(allocator);
}

/// Read and decompress a gzip file from disk with explicit `io: std.Io`.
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

/// Compress `input` into a single gzip member in memory. WASM-safe.
pub fn compressSlice(
    allocator: std.mem.Allocator,
    input: []const u8,
    level: flate.Compress.Options,
) ![]u8 {
    var output: std.Io.Writer.Allocating = .init(allocator);
    errdefer output.deinit();
    // Zig 0.17 flate.Compress.init asserts output.buffer.len > 8.
    try output.ensureUnusedCapacity(chunk_size);
    var window: [flate.max_window_len]u8 = undefined;
    var compressor = try flate.Compress.init(&output.writer, &window, .gzip, level);
    try compressor.writer.writeAll(input);
    try compressor.finish();
    return output.toOwnedSlice();
}

/// Streaming single-member gzip reader with CRC32 and ISIZE verification.
///
/// Initialize in-place (`var gz: GzipReader = undefined; gz.init(&input);`)
/// because the internal `flate.Decompress` borrows `&self.window`.
pub const GzipReader = struct {
    window: [flate.max_window_len]u8,
    decompressor: flate.Decompress,
    input: *std.Io.Reader,
    crc: std.hash.Crc32,
    bytes_read: u32,
    interface: std.Io.Reader,

    pub fn init(self: *GzipReader, input: *std.Io.Reader, buffer: []u8) void {
        self.input = input;
        self.decompressor = .init(input, .gzip, &self.window);
        self.crc = std.hash.Crc32.init();
        self.bytes_read = 0;
        self.interface = .{
            .vtable = &.{ .stream = streamImpl },
            .buffer = buffer,
            .seek = 0,
            .end = 0,
        };
    }

    pub fn reader(self: *GzipReader) *std.Io.Reader {
        return &self.interface;
    }

    pub fn failure(self: *const GzipReader) ?flate.Decompress.Error {
        return self.decompressor.err;
    }

    fn streamImpl(r: *std.Io.Reader, w: *std.Io.Writer, limit: std.Io.Limit) std.Io.Reader.StreamError!usize {
        const self: *GzipReader = @alignCast(@fieldParentPtr("interface", r));
        const dest = limit.slice(try w.writableSliceGreedy(1));
        if (dest.len == 0) return 0;
        const n = self.decompressor.reader.readSliceShort(dest) catch return error.ReadFailed;
        if (n == 0) return error.EndOfStream;
        self.crc.update(dest[0..n]);
        self.bytes_read +%= @truncate(n);
        w.advance(n);
        return n;
    }

    /// Drain any unread payload, verify CRC32 and ISIZE, and ensure no trailing bytes remain.
    pub fn finish(self: *GzipReader) Error!void {
        _ = self.reader().discardRemaining() catch return error.ReadFailed;
        const meta = self.decompressor.container_metadata.gzip;
        if (self.crc.final() != meta.crc) return error.ChecksumMismatch;
        if (self.bytes_read != meta.count) return error.SizeMismatch;
        _ = self.input.takeByte() catch |err| switch (err) {
            error.EndOfStream => return,
            error.ReadFailed => return error.ReadFailed,
        };
        return error.TrailingData;
    }
};

/// Buffered gzip file writer (writes a single gzip member on `close()`).
pub const GzipWriter = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    level: flate.Compress.Options,
    buffer: std.Io.Writer.Allocating,
    closed: bool = false,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, path: []const u8, level: flate.Compress.Options) GzipWriter {
        return .{
            .allocator = allocator,
            .io = io,
            .path = path,
            .level = level,
            .buffer = .init(allocator),
        };
    }

    pub fn writer(self: *GzipWriter) *std.Io.Writer {
        return &self.buffer.writer;
    }

    pub fn close(self: *GzipWriter) !void {
        if (self.closed) return;
        self.closed = true;

        const data = try self.buffer.toOwnedSlice();
        defer self.allocator.free(data);

        var file = try std.Io.Dir.cwd().createFile(self.io, self.path, .{});
        defer file.close(self.io);

        var file_buf: [4096]u8 = undefined;
        var file_writer = file.writer(self.io, &file_buf);
        const flate_buf = try self.allocator.alloc(u8, flate.max_window_len);
        defer self.allocator.free(flate_buf);

        var compressor = try flate.Compress.init(
            &file_writer.interface,
            flate_buf,
            .gzip,
            self.level,
        );
        try compressor.writer.writeAll(data);
        try compressor.finish();
        try file_writer.interface.flush();
    }

    pub fn deinit(self: *GzipWriter) void {
        if (!self.closed) self.buffer.deinit();
        self.* = undefined;
    }
};

fn hasNextMember(input: *std.Io.Reader) Error!bool {
    const peeked = input.peek(magic.len) catch |err| switch (err) {
        error.EndOfStream => {
            return if (input.bufferedLen() == 0) false else error.TrailingData;
        },
        error.ReadFailed => return error.ReadFailed,
    };
    if (std.mem.eql(u8, peeked[0..magic.len], &magic)) return true;
    return error.TrailingData;
}

fn readMember(
    allocator: std.mem.Allocator,
    input: *std.Io.Reader,
    window_buf: []u8,
    buf: *std.ArrayListUnmanaged(u8),
    max_size: usize,
) Error!void {
    var decompress: flate.Decompress = .init(input, .gzip, window_buf);
    var crc = std.hash.Crc32.init();
    const member_start = buf.items.len;

    while (true) {
        if (buf.items.len == max_size) {
            var extra: [1]u8 = undefined;
            const n = decompress.reader.readSliceShort(&extra) catch return error.ReadFailed;
            if (n == 0) break;
            return error.FileTooLarge;
        }

        const room = max_size - buf.items.len;
        const want = @min(chunk_size, room);
        try buf.ensureUnusedCapacity(allocator, want);
        const dest = buf.unusedCapacitySlice()[0..want];
        const n = decompress.reader.readSliceShort(dest) catch return error.ReadFailed;
        if (n == 0) break;
        crc.update(dest[0..n]);
        buf.items.len += n;
    }

    // Zig 0.17.1 std.compress.flate parses the gzip trailer into
    // container_metadata.gzip.{crc,count} without verifying them.
    const meta = decompress.container_metadata.gzip;
    if (crc.final() != meta.crc) return error.ChecksumMismatch;
    const truncated_size: u32 = @truncate(buf.items.len - member_start);
    if (truncated_size != meta.count) return error.SizeMismatch;
}

// ============================================================================
// Tests (ported from zsasa/src/gzip.zig + streaming GzipReader & GzipWriter)
// ============================================================================

const test_hello_member = [_]u8{
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
    0x01, 0x0c, 0x00, 0xf3, 0xff, 0x48, 0x65, 0x6c, 0x6c, 0x6f,
    0x20, 0x77, 0x6f, 0x72, 0x6c, 0x64, 0x0a, 0xd5, 0xe0, 0x39,
    0xb7, 0x0c, 0x00, 0x00, 0x00,
};

const test_second_member = [_]u8{
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
    0x2b, 0x4e, 0x4d, 0xce, 0xcf, 0x4b, 0x51, 0xc8, 0x4d, 0xcd,
    0x4d, 0x4a, 0x2d, 0xe2, 0x02, 0x00, 0x36, 0x18, 0x4b, 0x0e,
    0x0e, 0x00, 0x00, 0x00,
};

const test_empty_member = [_]u8{
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

const test_bgzf_block_1 = [_]u8{
    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff,
    0x06, 0x00, 0x42, 0x43, 0x02, 0x00, 0x2f, 0x00, 0x73, 0x0c,
    0xf1, 0xf7, 0x55, 0x00, 0x03, 0x43, 0x05, 0x05, 0x3f, 0x20,
    0xe5, 0xeb, 0x1a, 0xa2, 0xe0, 0x08, 0xe2, 0x72, 0x01, 0x00,
    0x90, 0xc3, 0xbc, 0x77, 0x1b, 0x00, 0x00, 0x00,
};

const test_bgzf_block_2 = [_]u8{
    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff,
    0x06, 0x00, 0x42, 0x43, 0x02, 0x00, 0x31, 0x00, 0x73, 0x0c,
    0xf1, 0xf7, 0x55, 0x00, 0x03, 0x23, 0x05, 0x05, 0x67, 0x47,
    0x05, 0x05, 0x5f, 0xd7, 0x10, 0x05, 0x20, 0xa5, 0x60, 0xc8,
    0x05, 0x00, 0x94, 0xeb, 0xb9, 0x40, 0x1b, 0x00, 0x00, 0x00,
};

const test_bgzf_eof = [_]u8{
    0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff,
    0x06, 0x00, 0x42, 0x43, 0x02, 0x00, 0x1b, 0x00, 0x03, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

const test_dynamic_member = [_]u8{
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
    0x7d, 0x96, 0x4b, 0x72, 0xdb, 0x30, 0x10, 0x44, 0xf7, 0x39,
    0x05, 0x4f, 0x30, 0x85, 0xf9, 0xe0, 0xb7, 0x54, 0x64, 0x95,
    0x9c, 0x2a, 0xdb, 0x4c, 0x95, 0x7d, 0xff, 0xb3, 0x64, 0x66,
    0x20, 0x0a, 0xa4, 0x40, 0x44, 0x1b, 0x9a, 0x92, 0xf9, 0xd8,
    0x98, 0xee, 0x06, 0x79, 0xf9, 0x59, 0x3f, 0x17, 0xff, 0xe0,
    0xb2, 0x7c, 0xe9, 0xe1, 0xf3, 0xf6, 0xb3, 0x5c, 0xda, 0xa9,
    0x7d, 0x28, 0x03, 0x4b, 0xd0, 0xa3, 0x80, 0x70, 0xb0, 0x2f,
    0x20, 0xa1, 0xe8, 0xcf, 0x10, 0xf4, 0xac, 0x42, 0xca, 0x4b,
    0xff, 0xe8, 0xf5, 0xbf, 0x2e, 0x4f, 0x20, 0x2d, 0xcb, 0xf5,
    0x32, 0x02, 0x13, 0x50, 0x4a, 0x7a, 0x8c, 0x20, 0xc8, 0x0e,
    0x2c, 0x42, 0x0f, 0x20, 0x06, 0xe0, 0xb2, 0x03, 0x5e, 0x0f,
    0x40, 0xf6, 0x2f, 0x4e, 0x80, 0xd5, 0x40, 0x7a, 0x4c, 0x5c,
    0xed, 0xdf, 0x20, 0x32, 0xee, 0x14, 0xd2, 0x14, 0xa8, 0xeb,
    0x58, 0x4f, 0x97, 0x5c, 0x4a, 0x72, 0xa0, 0x24, 0x53, 0x28,
    0xaa, 0x98, 0x27, 0xc0, 0xf5, 0x00, 0x8c, 0x7a, 0x87, 0xdf,
    0x23, 0x30, 0x02, 0x22, 0xf9, 0x0c, 0x4b, 0x09, 0xae, 0x30,
    0x49, 0xdd, 0x96, 0xcc, 0x90, 0xf7, 0x33, 0x3c, 0x2a, 0x54,
    0x19, 0xd7, 0xfb, 0x19, 0x90, 0x23, 0x37, 0x60, 0x32, 0xa0,
    0xde, 0x80, 0x37, 0x53, 0x50, 0x07, 0x5c, 0xa7, 0x40, 0xbd,
    0xd5, 0xf7, 0xdb, 0x08, 0x64, 0xa8, 0xe6, 0xae, 0x1d, 0x63,
    0x75, 0x60, 0x0d, 0x4f, 0x60, 0x06, 0xdc, 0x2b, 0xfc, 0x3e,
    0x00, 0xd5, 0xae, 0xeb, 0x6d, 0x04, 0x6a, 0x5c, 0x24, 0x37,
    0x60, 0x11, 0xbb, 0xaf, 0x8e, 0x2d, 0x74, 0x85, 0x88, 0x53,
    0x85, 0xb5, 0xe5, 0xf0, 0xfe, 0xf1, 0xe5, 0x40, 0x7a, 0xba,
    0xcc, 0x1c, 0xdd, 0x9c, 0x9c, 0xdb, 0x0c, 0x29, 0x96, 0x6e,
    0x0a, 0x4d, 0x73, 0x88, 0xa1, 0xe5, 0x70, 0x04, 0x96, 0x68,
    0x4b, 0xae, 0x10, 0x08, 0x1d, 0x58, 0xea, 0x0e, 0x18, 0xa6,
    0xa6, 0x98, 0xf6, 0xeb, 0xa9, 0x42, 0x0c, 0x0d, 0x48, 0x66,
    0x8e, 0xce, 0x90, 0xc2, 0x16, 0xec, 0xa5, 0x40, 0x9e, 0xe6,
    0xd0, 0xb2, 0xb1, 0x9e, 0x00, 0xcd, 0xdd, 0xf8, 0x50, 0x28,
    0x0e, 0x64, 0x0e, 0x1d, 0x48, 0xd3, 0x1c, 0x5a, 0x1d, 0x2c,
    0x87, 0xa3, 0xc2, 0xcc, 0xfa, 0x13, 0x07, 0x40, 0xb1, 0x9a,
    0x91, 0xba, 0x1c, 0x37, 0x53, 0xd4, 0xb1, 0x34, 0x55, 0x28,
    0x2d, 0x87, 0x27, 0x33, 0x2c, 0xfa, 0x37, 0x23, 0x44, 0xbf,
    0x98, 0x41, 0x42, 0xed, 0xb1, 0x09, 0x53, 0x97, 0xd1, 0x9a,
    0xf2, 0x76, 0xaa, 0xd0, 0xaa, 0xc7, 0x04, 0xd1, 0x6b, 0x46,
    0x6a, 0xec, 0xb6, 0x64, 0x52, 0xd9, 0x61, 0x0a, 0xd4, 0xab,
    0xd6, 0x1b, 0x0e, 0x40, 0x8d, 0x4b, 0xb1, 0x25, 0x33, 0xa0,
    0x37, 0x05, 0xa1, 0x74, 0xa0, 0x9e, 0xec, 0x9b, 0x72, 0x9c,
    0xa1, 0xfa, 0xff, 0x75, 0xa3, 0x01, 0x18, 0x9b, 0x32, 0x55,
    0xe8, 0xb3, 0x34, 0x60, 0x48, 0xdb, 0x92, 0x2b, 0xc8, 0x1e,
    0x78, 0xcc, 0x61, 0x69, 0xc1, 0xfe, 0xf3, 0x71, 0x73, 0x20,
    0xf7, 0x19, 0xda, 0x45, 0xea, 0x72, 0x8a, 0x36, 0x43, 0xad,
    0xaf, 0xdd, 0xbb, 0xb9, 0x1c, 0x55, 0xee, 0x14, 0x58, 0x5b,
    0xb0, 0x47, 0x20, 0x59, 0x53, 0xd4, 0xe5, 0x60, 0x0d, 0xd1,
    0xea, 0x49, 0xdd, 0x01, 0xe7, 0xc1, 0xb6, 0x82, 0x5e, 0xcf,
    0x15, 0x3e, 0x5c, 0x16, 0x6a, 0xc0, 0x92, 0x9e, 0xc1, 0x96,
    0xff, 0xb8, 0x6c, 0xbd, 0x5a, 0x4f, 0x80, 0x59, 0x73, 0x97,
    0x1c, 0x98, 0x7d, 0x23, 0xc8, 0xba, 0xc1, 0x4a, 0x07, 0xa6,
    0x3d, 0xf0, 0x60, 0x8a, 0x45, 0xde, 0x82, 0x3d, 0x2a, 0x64,
    0x91, 0xd6, 0x14, 0xeb, 0xb4, 0x96, 0x23, 0xc9, 0x16, 0x6c,
    0x1d, 0x68, 0x8c, 0x53, 0x85, 0xd6, 0x94, 0x3b, 0x9e, 0x28,
    0x2c, 0x96, 0x35, 0xd2, 0xda, 0x7a, 0x53, 0x0a, 0xd4, 0x5a,
    0xbb, 0xc2, 0x79, 0x97, 0xc9, 0x9b, 0x42, 0x03, 0x50, 0x9f,
    0x76, 0x15, 0x1f, 0xdb, 0x17, 0x3a, 0x90, 0xca, 0xce, 0x94,
    0x38, 0x7d, 0xea, 0x91, 0x37, 0xe5, 0x4c, 0x61, 0xb5, 0x67,
    0xaf, 0x2a, 0x0c, 0x0e, 0x0a, 0xfa, 0x38, 0xdd, 0x80, 0x7a,
    0x52, 0x78, 0x0a, 0x4c, 0x2d, 0x87, 0x7f, 0xdf, 0x1b, 0x50,
    0x7a, 0x6c, 0xac, 0xe6, 0x1a, 0xec, 0x60, 0x71, 0xb1, 0x1d,
    0x2b, 0x63, 0x5f, 0xf2, 0x61, 0x86, 0x87, 0x1c, 0xda, 0xd6,
    0x6b, 0x39, 0x1c, 0x81, 0xd9, 0xe6, 0xa4, 0xd5, 0x13, 0xb6,
    0x60, 0x57, 0xc0, 0x9e, 0x43, 0x75, 0x79, 0xbe, 0xe4, 0xd2,
    0x72, 0xf8, 0x0a, 0xd4, 0xe7, 0x50, 0x44, 0x07, 0xb2, 0xe7,
    0x2f, 0x68, 0x63, 0x42, 0x9f, 0x21, 0x4f, 0x37, 0x07, 0x7b,
    0x1e, 0xae, 0xa7, 0x4b, 0x66, 0x03, 0x58, 0x97, 0xb3, 0x6d,
    0xfd, 0x08, 0x5c, 0xe3, 0xc4, 0x94, 0x43, 0x0e, 0xed, 0x56,
    0x96, 0xc3, 0x57, 0x60, 0x84, 0x64, 0x00, 0xd6, 0xbd, 0xb4,
    0x3e, 0x62, 0x23, 0xa9, 0x2f, 0x79, 0x6e, 0x8a, 0xbd, 0xb0,
    0xd8, 0x06, 0x3b, 0x02, 0xa9, 0x14, 0x07, 0x26, 0xdb, 0x58,
    0xbd, 0xcb, 0xcf, 0x1c, 0x6a, 0x04, 0xa6, 0x5d, 0x66, 0x6a,
    0xb1, 0x79, 0x05, 0x8a, 0x6e, 0xfd, 0xd9, 0x67, 0x58, 0xed,
    0x2d, 0x4c, 0x19, 0x81, 0x4b, 0x6f, 0x4a, 0x7a, 0x7d, 0x73,
    0xf8, 0x07, 0xa3, 0x2b, 0xfc, 0x96, 0x20, 0x0a, 0x00, 0x00,
};

test "decompressSlice handles multi-member, empty members, and BGZF" {
    const alloc = std.testing.allocator;
    const cat = test_hello_member ++ test_empty_member ++ test_second_member ++ test_empty_member;
    const out = try decompressSlice(alloc, &cat, default_max_size);
    defer alloc.free(out);
    try std.testing.expectEqualStrings("Hello world\nsecond member\n", out);

    const bgzf = test_bgzf_block_1 ++ test_bgzf_block_2 ++ test_bgzf_eof;
    const out2 = try decompressSlice(alloc, &bgzf, default_max_size);
    defer alloc.free(out2);
    try std.testing.expectEqualStrings("ATOM      1  N   MET A   1\nATOM      2  CA  MET A   1\n", out2);
}

test "decompressSlice verifies CRC32, ISIZE, size cap across members, and trailing bytes" {
    const alloc = std.testing.allocator;
    var bad_crc = test_hello_member;
    bad_crc[bad_crc.len - 8] ^= 0xff;
    try std.testing.expectError(error.ChecksumMismatch, decompressSlice(alloc, &bad_crc, default_max_size));

    var bad_size = test_hello_member;
    bad_size[bad_size.len - 4] ^= 0xff;
    try std.testing.expectError(error.SizeMismatch, decompressSlice(alloc, &bad_size, default_max_size));

    const cat = test_hello_member ++ test_second_member;
    try std.testing.expectError(error.FileTooLarge, decompressSlice(alloc, &cat, 25));
    try std.testing.expectError(error.FileTooLarge, decompressSlice(alloc, &cat, 12));

    const ok = try decompressSlice(alloc, &cat, 26);
    defer alloc.free(ok);
    try std.testing.expectEqualStrings("Hello world\nsecond member\n", ok);

    const trailing = test_hello_member ++ [_]u8{0};
    try std.testing.expectError(error.TrailingData, decompressSlice(alloc, &trailing, default_max_size));
}

test "Zig 0.17.1 handles every truncation of dynamic Huffman member without PaddedInput" {
    const alloc = std.testing.allocator;
    const full = try decompressSlice(alloc, &test_dynamic_member, default_max_size);
    defer alloc.free(full);
    try std.testing.expectEqual(@as(usize, 2592), full.len);

    for (1..test_dynamic_member.len) |len| {
        try std.testing.expectError(error.ReadFailed, decompressSlice(alloc, test_dynamic_member[0..len], default_max_size));
    }
}

test "GzipReader streams bytes and enforces CRC32 and trailing data" {
    var input: std.Io.Reader = .fixed(&test_hello_member);
    var buf: [16]u8 = undefined;
    var gz: GzipReader = undefined;
    gz.init(&input, &buf);

    var out: [12]u8 = undefined;
    try gz.reader().readSliceAll(&out);
    try std.testing.expectEqualStrings("Hello world\n", &out);
    try gz.finish();

    var bad_crc = test_hello_member;
    bad_crc[bad_crc.len - 8] ^= 0xff;
    var bad_in: std.Io.Reader = .fixed(&bad_crc);
    var bad_gz: GzipReader = undefined;
    bad_gz.init(&bad_in, &buf);
    try std.testing.expectError(error.ChecksumMismatch, bad_gz.finish());
}

test "compressSlice and GzipWriter round-trip through readFile" {
    const alloc = std.testing.allocator;
    const payload = "data_1UBQ\n_entry.id 1UBQ\n";

    const gz = try compressSlice(alloc, payload, .default);
    defer alloc.free(gz);
    try std.testing.expect(isMagic(gz));
    const roundtrip = try decompressSlice(alloc, gz, default_max_size);
    defer alloc.free(roundtrip);
    try std.testing.expectEqualStrings(payload, roundtrip);

    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(dir_path);
    const out_path = try std.fmt.allocPrint(alloc, "{s}/out.cif.gz", .{dir_path});
    defer alloc.free(out_path);

    var gw = GzipWriter.init(alloc, std.testing.io, out_path, .default);
    defer gw.deinit();
    try gw.writer().writeAll(payload);
    try gw.close();

    const from_disk = try readFile(alloc, std.testing.io, out_path, default_max_size);
    defer alloc.free(from_disk);
    try std.testing.expectEqualStrings(payload, from_disk);
}
