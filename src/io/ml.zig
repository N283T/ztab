//! Scientific & ML binary I/O: Safetensors, NumPy `.npy`, and ZIP (STORE + DEFLATE, `.npz`).
//!
//! Zero external dependencies, WASM-safe slice APIs.
//!
//! Provenance & references:
//! - `safetensors`: clean zero-copy slice reader & writer inspired by `zfold/src/safetensors.zig`
//! - `npy`: full v1.0/v2.0/v3.0 reader & writer extending `zprop/src/npy.zig`
//! - `zip`: ZIP64 + CRC32 reader extending `zprop/src/zip.zig` with DEFLATE (method 8) decompression and writer

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

// ============================================================================
// HuggingFace Safetensors
// ============================================================================

pub const safetensors = struct {
    pub const Error = error{
        InvalidSafetensors,
        HeaderTooLarge,
        InvalidHeaderJson,
        InvalidOffsets,
        UnsupportedDType,
        TooManyDimensions,
    } || Allocator.Error;

    pub const max_header_size: usize = 100 * 1024 * 1024;
    pub const max_dims: usize = 8;

    pub const DType = enum {
        f64,
        f32,
        f16,
        bf16,
        i64,
        i32,
        i16,
        i8,
        u64,
        u32,
        u16,
        u8,
        bool_,

        pub fn parse(s: []const u8) ?DType {
            if (std.mem.eql(u8, s, "F64")) return .f64;
            if (std.mem.eql(u8, s, "F32")) return .f32;
            if (std.mem.eql(u8, s, "F16")) return .f16;
            if (std.mem.eql(u8, s, "BF16")) return .bf16;
            if (std.mem.eql(u8, s, "I64")) return .i64;
            if (std.mem.eql(u8, s, "I32")) return .i32;
            if (std.mem.eql(u8, s, "I16")) return .i16;
            if (std.mem.eql(u8, s, "I8")) return .i8;
            if (std.mem.eql(u8, s, "U64")) return .u64;
            if (std.mem.eql(u8, s, "U32")) return .u32;
            if (std.mem.eql(u8, s, "U16")) return .u16;
            if (std.mem.eql(u8, s, "U8")) return .u8;
            if (std.mem.eql(u8, s, "BOOL")) return .bool_;
            return null;
        }

        pub fn name(self: DType) []const u8 {
            return switch (self) {
                .f64 => "F64",
                .f32 => "F32",
                .f16 => "F16",
                .bf16 => "BF16",
                .i64 => "I64",
                .i32 => "I32",
                .i16 => "I16",
                .i8 => "I8",
                .u64 => "U64",
                .u32 => "U32",
                .u16 => "U16",
                .u8 => "U8",
                .bool_ => "BOOL",
            };
        }

        pub fn byteSize(self: DType) usize {
            return switch (self) {
                .f64, .i64, .u64 => 8,
                .f32, .i32, .u32 => 4,
                .f16, .bf16, .i16, .u16 => 2,
                .i8, .u8, .bool_ => 1,
            };
        }
    };

    pub const TensorView = struct {
        name: []const u8,
        dtype: DType,
        shape: [max_dims]usize = @splat(0),
        ndim: u8 = 0,
        /// Raw little-endian tensor bytes borrowing directly from the input buffer.
        bytes: []const u8,

        pub fn shapeSlice(self: *const TensorView) []const usize {
            return self.shape[0..self.ndim];
        }

        pub fn numel(self: *const TensorView) usize {
            var n: usize = 1;
            for (self.shape[0..self.ndim]) |d| n *= d;
            return n;
        }
    };

    pub const MetadataEntry = struct {
        key: []const u8,
        value: []const u8,
    };

    pub const File = struct {
        arena: std.heap.ArenaAllocator,
        tensors: []TensorView,
        metadata: []MetadataEntry,

        pub fn deinit(self: *File) void {
            self.arena.deinit();
            self.* = undefined;
        }

        pub fn find(self: *const File, name: []const u8) ?TensorView {
            for (self.tensors) |t| if (std.mem.eql(u8, t.name, name)) return t;
            return null;
        }

        pub fn getMetadata(self: *const File, key: []const u8) ?[]const u8 {
            for (self.metadata) |m| if (std.mem.eql(u8, m.key, key)) return m.value;
            return null;
        }
    };

    /// Open a Safetensors buffer in memory. Returned tensor byte slices borrow from `data`.
    pub fn openSlice(allocator: Allocator, data: []const u8) Error!File {
        if (data.len < 8) return error.InvalidSafetensors;
        const hdr_len_u64 = std.mem.readInt(u64, data[0..8], .little);
        if (hdr_len_u64 > max_header_size) return error.HeaderTooLarge;
        const hdr_len: usize = @intCast(hdr_len_u64);
        if (hdr_len > data.len - 8) return error.InvalidSafetensors;

        const hdr_json = data[8 .. 8 + hdr_len];
        const payload = data[8 + hdr_len ..];

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const parsed = std.json.parseFromSliceLeaky(std.json.Value, aa, hdr_json, .{}) catch {
            return error.InvalidHeaderJson;
        };
        if (parsed != .object) return error.InvalidHeaderJson;

        var tensors: std.ArrayList(TensorView) = .empty;
        var metas: std.ArrayList(MetadataEntry) = .empty;

        var it = parsed.object.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            const val = entry.value_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) {
                if (val == .object) {
                    var mit = val.object.iterator();
                    while (mit.next()) |me| {
                        if (me.value_ptr.* == .string) {
                            try metas.append(aa, .{ .key = me.key_ptr.*, .value = me.value_ptr.string });
                        }
                    }
                }
                continue;
            }
            if (val != .object) return error.InvalidHeaderJson;
            const dtype_v = val.object.get("dtype") orelse return error.InvalidHeaderJson;
            const shape_v = val.object.get("shape") orelse return error.InvalidHeaderJson;
            const off_v = val.object.get("data_offsets") orelse return error.InvalidHeaderJson;

            if (dtype_v != .string or shape_v != .array or off_v != .array or off_v.array.items.len != 2) {
                return error.InvalidHeaderJson;
            }
            const dtype = DType.parse(dtype_v.string) orelse return error.UnsupportedDType;
            if (shape_v.array.items.len > max_dims) return error.TooManyDimensions;

            var shape: [max_dims]usize = @splat(0);
            var numel: usize = 1;
            for (shape_v.array.items, 0..) |dim_v, di| {
                if (dim_v != .integer or dim_v.integer < 0) return error.InvalidHeaderJson;
                const d: usize = std.math.cast(usize, dim_v.integer) orelse return error.InvalidOffsets;
                shape[di] = d;
                numel = std.math.mul(usize, numel, d) catch return error.InvalidOffsets;
            }

            const s_v = off_v.array.items[0];
            const e_v = off_v.array.items[1];
            if (s_v != .integer or e_v != .integer or s_v.integer < 0 or e_v.integer < s_v.integer) {
                return error.InvalidOffsets;
            }
            const start = std.math.cast(usize, s_v.integer) orelse return error.InvalidOffsets;
            const end = std.math.cast(usize, e_v.integer) orelse return error.InvalidOffsets;
            if (end > payload.len) return error.InvalidOffsets;

            const expected_bytes = std.math.mul(usize, numel, dtype.byteSize()) catch return error.InvalidOffsets;
            if (end - start != expected_bytes) return error.InvalidOffsets;

            try tensors.append(aa, .{
                .name = key,
                .dtype = dtype,
                .shape = shape,
                .ndim = @intCast(shape_v.array.items.len),
                .bytes = payload[start..end],
            });
        }

        return .{
            .arena = arena,
            .tensors = tensors.items,
            .metadata = metas.items,
        };
    }

    pub const TensorSpec = struct {
        name: []const u8,
        dtype: DType,
        shape: []const usize,
        bytes: []const u8,
    };

    /// Serialize tensors and optional metadata into Safetensors binary format.
    pub fn write(
        allocator: Allocator,
        w: *std.Io.Writer,
        specs: []const TensorSpec,
        metadata: []const MetadataEntry,
    ) (Allocator.Error || std.Io.Writer.Error)!void {
        var hdr: std.Io.Writer.Allocating = .init(allocator);
        defer hdr.deinit();
        const hw = &hdr.writer;

        try hw.writeByte('{');
        var first = true;
        if (metadata.len > 0) {
            first = false;
            try hw.writeAll("\"__metadata__\":{");
            for (metadata, 0..) |m, i| {
                if (i > 0) try hw.writeByte(',');
                try writeJsonString(hw, m.key);
                try hw.writeByte(':');
                try writeJsonString(hw, m.value);
            }
            try hw.writeByte('}');
        }

        var offset: usize = 0;
        for (specs) |sp| {
            if (!first) try hw.writeByte(',');
            first = false;
            try writeJsonString(hw, sp.name);
            try hw.print(":{{\"dtype\":\"{s}\",\"shape\":[", .{sp.dtype.name()});
            for (sp.shape, 0..) |d, di| {
                if (di > 0) try hw.writeByte(',');
                try hw.print("{d}", .{d});
            }
            const end = offset + sp.bytes.len;
            try hw.print("],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
            offset = end;
        }
        try hw.writeByte('}');

        const hdr_bytes = hdr.written();
        try w.writeAll(&std.mem.toBytes(std.mem.nativeToLittle(u64, @intCast(hdr_bytes.len))));
        try w.writeAll(hdr_bytes);
        for (specs) |sp| {
            try w.writeAll(sp.bytes);
        }
    }

    fn writeJsonString(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
        try w.writeByte('"');
        for (s) |c| {
            switch (c) {
                '"' => try w.writeAll("\\\""),
                '\\' => try w.writeAll("\\\\"),
                '\n' => try w.writeAll("\\n"),
                '\r' => try w.writeAll("\\r"),
                '\t' => try w.writeAll("\\t"),
                else => try w.writeByte(c),
            }
        }
        try w.writeByte('"');
    }
};

// ============================================================================
// NumPy `.npy` (v1.0 / v2.0 / v3.0)
// ============================================================================

pub const npy = struct {
    pub const Error = error{
        NotNpy,
        UnsupportedVersion,
        MalformedHeader,
        TooManyDimensions,
        SizeMismatch,
    };

    pub const max_dims: usize = 8;

    pub const ArrayView = struct {
        /// Raw NumPy dtype descriptor (e.g. `"<f4"`, `"<f8"`, `"<i4"`, `"|u1"`, `"|b1"`).
        descr: []const u8,
        fortran_order: bool,
        shape: [max_dims]usize = @splat(0),
        ndim: u8 = 0,
        /// Raw payload bytes borrowing directly from the input buffer.
        data: []const u8,

        pub fn shapeSlice(self: *const ArrayView) []const usize {
            return self.shape[0..self.ndim];
        }

        pub fn numel(self: *const ArrayView) usize {
            var n: usize = 1;
            for (self.shape[0..self.ndim]) |d| n *= d;
            return n;
        }
    };

    /// Parse a NumPy `.npy` v1.0 / v2.0 / v3.0 buffer (zero-copy).
    pub fn parse(bytes: []const u8) Error!ArrayView {
        if (bytes.len < 10 or !std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) return error.NotNpy;
        const major = bytes[6];
        const minor = bytes[7];
        var hdr_start: usize = undefined;
        var hdr_len: usize = undefined;
        if (major == 1 and minor == 0) {
            hdr_len = std.mem.readInt(u16, bytes[8..10], .little);
            hdr_start = 10;
        } else if ((major == 2 or major == 3) and minor == 0) {
            if (bytes.len < 12) return error.NotNpy;
            hdr_len = std.mem.readInt(u32, bytes[8..12], .little);
            hdr_start = 12;
        } else {
            return error.UnsupportedVersion;
        }
        if (hdr_len > bytes.len - hdr_start) return error.MalformedHeader;
        const hdr = bytes[hdr_start .. hdr_start + hdr_len];
        const data = bytes[hdr_start + hdr_len ..];

        const descr = extractDictString(hdr, "descr") orelse return error.MalformedHeader;
        const fortran = extractDictBool(hdr, "fortran_order") orelse return error.MalformedHeader;
        const shape_res = try extractDictShape(hdr);

        return .{
            .descr = descr,
            .fortran_order = fortran,
            .shape = shape_res.shape,
            .ndim = shape_res.ndim,
            .data = data,
        };
    }

    fn findKeyAfter(hdr: []const u8, key: []const u8) ?usize {
        var i: usize = 0;
        while (i + key.len + 2 < hdr.len) : (i += 1) {
            if ((hdr[i] == '\'' or hdr[i] == '"') and
                std.mem.startsWith(u8, hdr[i + 1 ..], key) and
                hdr[i + 1 + key.len] == hdr[i])
            {
                const colon = std.mem.indexOfScalarPos(u8, hdr, i + 2 + key.len, ':') orelse return null;
                return colon + 1;
            }
        }
        return null;
    }

    fn extractDictString(hdr: []const u8, key: []const u8) ?[]const u8 {
        var pos = findKeyAfter(hdr, key) orelse return null;
        while (pos < hdr.len and (hdr[pos] == ' ' or hdr[pos] == '\t')) pos += 1;
        if (pos >= hdr.len or (hdr[pos] != '\'' and hdr[pos] != '"')) return null;
        const q = hdr[pos];
        pos += 1;
        const end = std.mem.indexOfScalarPos(u8, hdr, pos, q) orelse return null;
        return hdr[pos..end];
    }

    fn extractDictBool(hdr: []const u8, key: []const u8) ?bool {
        var pos = findKeyAfter(hdr, key) orelse return null;
        while (pos < hdr.len and (hdr[pos] == ' ' or hdr[pos] == '\t')) pos += 1;
        if (std.mem.startsWith(u8, hdr[pos..], "True")) return true;
        if (std.mem.startsWith(u8, hdr[pos..], "False")) return false;
        return null;
    }

    fn extractDictShape(hdr: []const u8) Error!struct { shape: [max_dims]usize, ndim: u8 } {
        const pos = findKeyAfter(hdr, "shape") orelse return error.MalformedHeader;
        const lp = std.mem.indexOfScalarPos(u8, hdr, pos, '(') orelse return error.MalformedHeader;
        const rp = std.mem.indexOfScalarPos(u8, hdr, lp + 1, ')') orelse return error.MalformedHeader;
        var shape: [max_dims]usize = @splat(0);
        var ndim: u8 = 0;
        var it = std.mem.splitScalar(u8, hdr[lp + 1 .. rp], ',');
        while (it.next()) |part| {
            const t = std.mem.trim(u8, part, " \t\r\n");
            if (t.len == 0) continue;
            if (ndim >= max_dims) return error.TooManyDimensions;
            shape[ndim] = std.fmt.parseInt(usize, t, 10) catch return error.MalformedHeader;
            ndim += 1;
        }
        return .{ .shape = shape, .ndim = ndim };
    }

    /// Write a NumPy `.npy` v1.0 file with arbitrary dtype descriptor, shape, and raw bytes.
    pub fn writeRaw(
        w: *std.Io.Writer,
        descr: []const u8,
        shape: []const usize,
        raw_bytes: []const u8,
    ) std.Io.Writer.Error!void {
        var hdr_buf: [512]u8 = undefined;
        var fbs = std.Io.Writer.fixed(&hdr_buf);
        try fbs.print("{{'descr': '{s}', 'fortran_order': False, 'shape': (", .{descr});
        for (shape, 0..) |d, i| {
            if (i > 0) try fbs.writeAll(", ");
            try fbs.print("{d}", .{d});
        }
        if (shape.len == 1) try fbs.writeByte(',');
        try fbs.writeAll("), }");

        const dict = fbs.buffered();
        const unpadded = dict.len + 1;
        const pad = (64 - ((10 + unpadded) % 64)) % 64;
        const header_len: u16 = @intCast(unpadded + pad);

        try w.writeAll("\x93NUMPY\x01\x00");
        try w.writeAll(&std.mem.toBytes(std.mem.nativeToLittle(u16, header_len)));
        try w.writeAll(dict);
        if (pad > 0) try w.splatByteAll(' ', pad);
        try w.writeByte('\n');
        try w.writeAll(raw_bytes);
    }

    /// Write a C-contiguous little-endian typed slice (`f32`, `f64`, `i32`, `i64`, `u8`, ...).
    pub fn writeTyped(
        comptime T: type,
        w: *std.Io.Writer,
        shape: []const usize,
        values: []const T,
    ) std.Io.Writer.Error!void {
        const descr = comptime switch (T) {
            f32 => "<f4",
            f64 => "<f8",
            i32 => "<i4",
            i64 => "<i8",
            u8 => "|u1",
            i8 => "|i1",
            u16 => "<u2",
            i16 => "<i2",
            u32 => "<u4",
            u64 => "<u8",
            else => @compileError("unsupported npy element type"),
        };
        if (comptime builtin.cpu.arch.endian() == .little or @sizeOf(T) == 1) {
            try writeRaw(w, descr, shape, std.mem.sliceAsBytes(values));
        } else {
            // Write header then byte-swapped elements.
            try writeRaw(w, descr, shape, &.{});
            const Int = @Int(.unsigned, @bitSizeOf(T));
            for (values) |v| {
                const le = std.mem.nativeToLittle(Int, @bitCast(v));
                try w.writeAll(&std.mem.toBytes(le));
            }
        }
    }
};

// ============================================================================
// ZIP Archive (STORE + DEFLATE, ZIP64, CRC32 verification — works for `.npz` too)
// ============================================================================

pub const zip = struct {
    pub const Error = error{
        NotAZipFile,
        CorruptZip,
        UnsupportedCompression,
        UnsupportedMultiDisk,
        CrcMismatch,
        OutputTooLarge,
        DecompressFailed,
    } || Allocator.Error;

    pub const CompressionMethod = enum(u16) {
        store = 0,
        deflate = 8,
        _,
    };

    pub const Entry = struct {
        name: []const u8,
        method: CompressionMethod,
        crc32: u32,
        compressed_size: u64,
        uncompressed_size: u64,
        /// Raw bytes in the archive (for `store`, this is already the uncompressed payload).
        raw_data: []const u8,

        /// Extract entry contents, transparently inflating DEFLATE entries while
        /// enforcing `max_size` and verifying CRC32. WASM-safe.
        pub fn readAlloc(self: Entry, allocator: Allocator, max_size: usize) Error![]u8 {
            if (self.uncompressed_size > max_size) return error.OutputTooLarge;
            switch (self.method) {
                .store => {
                    if (self.raw_data.len != self.uncompressed_size) return error.CorruptZip;
                    if (std.hash.Crc32.hash(self.raw_data) != self.crc32) return error.CrcMismatch;
                    return allocator.dupe(u8, self.raw_data);
                },
                .deflate => {
                    var reader = std.Io.Reader.fixed(self.raw_data);
                    var window: [std.compress.flate.max_window_len]u8 = undefined;
                    var decomp = std.compress.flate.Decompress.init(&reader, .raw, &window);

                    var out: std.Io.Writer.Allocating = .init(allocator);
                    errdefer out.deinit();
                    var limited = decomp.reader.limited(.limited(max_size + 1), &.{});
                    const n = limited.interface.streamRemaining(&out.writer) catch |err| switch (err) {
                        error.WriteFailed => return error.OutOfMemory,
                        error.ReadFailed => return error.DecompressFailed,
                    };
                    if (n > max_size) return error.OutputTooLarge;
                    if (n != self.uncompressed_size) return error.CorruptZip;
                    const slice = try out.toOwnedSlice();
                    errdefer allocator.free(slice);
                    if (std.hash.Crc32.hash(slice) != self.crc32) return error.CrcMismatch;
                    return slice;
                },
                else => return error.UnsupportedCompression,
            }
        }
    };

    pub const Archive = struct {
        entries: []Entry,

        pub fn deinit(self: *Archive, allocator: Allocator) void {
            allocator.free(self.entries);
            self.* = undefined;
        }

        pub fn find(self: *const Archive, name: []const u8) ?Entry {
            for (self.entries) |e| if (std.mem.eql(u8, e.name, name)) return e;
            return null;
        }
    };

    const eocd_sig: u32 = 0x06054b50;
    const zip64_locator_sig: u32 = 0x07064b50;
    const zip64_eocd_sig: u32 = 0x06064b50;
    const central_sig: u32 = 0x02014b50;
    const local_sig: u32 = 0x04034b50;

    fn read16(b: []const u8, at: usize) Error!u16 {
        if (at > b.len or b.len - at < 2) return error.CorruptZip;
        return std.mem.readInt(u16, b[at..][0..2], .little);
    }

    fn read32(b: []const u8, at: usize) Error!u32 {
        if (at > b.len or b.len - at < 4) return error.CorruptZip;
        return std.mem.readInt(u32, b[at..][0..4], .little);
    }

    fn read64(b: []const u8, at: usize) Error!u64 {
        if (at > b.len or b.len - at < 8) return error.CorruptZip;
        return std.mem.readInt(u64, b[at..][0..8], .little);
    }

    fn sliceAt(b: []const u8, at: u64, len: u64) Error![]const u8 {
        if (at > b.len or len > b.len - at) return error.CorruptZip;
        return b[@intCast(at)..][0..@intCast(len)];
    }

    /// Open a ZIP archive in memory (supports ZIP64, STORE, and DEFLATE entries).
    pub fn open(allocator: Allocator, bytes: []const u8) Error!Archive {
        if (bytes.len < 22) return error.NotAZipFile;
        var eocd: ?usize = null;
        var p: usize = bytes.len - 22;
        const lowest = if (bytes.len > 22 + 65535) bytes.len - 22 - 65535 else 0;
        while (true) {
            if (std.mem.readInt(u32, bytes[p..][0..4], .little) == eocd_sig) {
                eocd = p;
                break;
            }
            if (p == lowest) break;
            p -= 1;
        }
        const e = eocd orelse return error.NotAZipFile;
        if (try read16(bytes, e + 4) != 0 or try read16(bytes, e + 6) != 0) return error.UnsupportedMultiDisk;

        var count: u64 = try read16(bytes, e + 10);
        var cd_size: u64 = try read32(bytes, e + 12);
        var cd_offset: u64 = try read32(bytes, e + 16);
        if (count == 0xffff or cd_size == 0xffffffff or cd_offset == 0xffffffff) {
            if (e < 20 or try read32(bytes, e - 20) != zip64_locator_sig) return error.CorruptZip;
            const z = try read64(bytes, e - 12);
            if (z > bytes.len) return error.CorruptZip;
            const zo: usize = @intCast(z);
            if (try read32(bytes, zo) != zip64_eocd_sig) return error.CorruptZip;
            count = try read64(bytes, zo + 32);
            cd_size = try read64(bytes, zo + 40);
            cd_offset = try read64(bytes, zo + 48);
        }

        const cd = try sliceAt(bytes, cd_offset, cd_size);
        if (count > cd.len / 46) return error.CorruptZip;
        const entries = try allocator.alloc(Entry, @intCast(count));
        errdefer allocator.free(entries);

        var at: usize = 0;
        for (entries) |*entry| {
            if (try read32(cd, at) != central_sig) return error.CorruptZip;
            const flags = try read16(cd, at + 8);
            const method_raw = try read16(cd, at + 10);
            const crc = try read32(cd, at + 16);
            var comp_size: u64 = try read32(cd, at + 20);
            var uncomp_size: u64 = try read32(cd, at + 24);
            const name_len = try read16(cd, at + 28);
            const extra_len = try read16(cd, at + 30);
            const comment_len = try read16(cd, at + 32);
            var local: u64 = try read32(cd, at + 42);
            const name = try sliceAt(cd, at + 46, name_len);
            const extra = try sliceAt(cd, at + 46 + name_len, extra_len);

            var x: usize = 0;
            while (x + 4 <= extra.len) {
                const id = try read16(extra, x);
                const len = try read16(extra, x + 2);
                const body = try sliceAt(extra, x + 4, len);
                if (id == 0x0001) {
                    var q: usize = 0;
                    if (uncomp_size == 0xffffffff) {
                        uncomp_size = try read64(body, q);
                        q += 8;
                    }
                    if (comp_size == 0xffffffff) {
                        comp_size = try read64(body, q);
                        q += 8;
                    }
                    if (local == 0xffffffff) local = try read64(body, q);
                }
                x += 4 + len;
            }
            if (flags & 1 != 0) return error.UnsupportedCompression;
            const method: CompressionMethod = @fromBackingInt(@intCast(method_raw));
            if (method != .store and method != .deflate) return error.UnsupportedCompression;
            if (local > bytes.len) return error.CorruptZip;
            const lo: usize = @intCast(local);
            if (try read32(bytes, lo) != local_sig) return error.CorruptZip;
            const l_name = try read16(bytes, lo + 26);
            const l_extra = try read16(bytes, lo + 28);
            const raw_data = try sliceAt(bytes, @as(u64, lo) + 30 + l_name + l_extra, comp_size);

            entry.* = .{
                .name = name,
                .method = method,
                .crc32 = crc,
                .compressed_size = comp_size,
                .uncompressed_size = uncomp_size,
                .raw_data = raw_data,
            };
            at += 46 + @as(usize, name_len) + extra_len + comment_len;
        }
        return .{ .entries = entries };
    }

    pub const WriteEntry = struct {
        name: []const u8,
        data: []const u8,
        compress: bool = false,
    };

    /// Write a standard ZIP archive containing STORE and/or DEFLATE entries.
    pub fn writeArchive(allocator: Allocator, entries: []const WriteEntry) Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);

        const Meta = struct {
            offset: u32,
            method: u16,
            crc: u32,
            comp_len: u32,
            uncomp_len: u32,
        };
        const metas = try allocator.alloc(Meta, entries.len);
        defer allocator.free(metas);

        for (entries, 0..) |e, i| {
            const crc = std.hash.Crc32.hash(e.data);
            var compressed: ?[]u8 = null;
            defer if (compressed) |c| allocator.free(c);

            var method: u16 = 0;
            var payload: []const u8 = e.data;
            if (e.compress) {
                var aw: std.Io.Writer.Allocating = .init(allocator);
                errdefer aw.deinit();
                try aw.ensureUnusedCapacity(64);
                var hist: [std.compress.flate.max_window_len]u8 = undefined;
                var comp = std.compress.flate.Compress.init(&aw.writer, &hist, .raw, .default) catch return error.DecompressFailed;
                comp.writer.writeAll(e.data) catch return error.OutOfMemory;
                comp.finish() catch return error.OutOfMemory;
                compressed = try aw.toOwnedSlice();
                payload = compressed.?;
                method = 8;
            }

            const off: u32 = @intCast(out.items.len);
            metas[i] = .{
                .offset = off,
                .method = method,
                .crc = crc,
                .comp_len = @intCast(payload.len),
                .uncomp_len = @intCast(e.data.len),
            };

            var h: [30]u8 = @splat(0);
            std.mem.writeInt(u32, h[0..4], local_sig, .little);
            std.mem.writeInt(u16, h[4..6], 20, .little);
            std.mem.writeInt(u16, h[8..10], method, .little);
            std.mem.writeInt(u32, h[14..18], crc, .little);
            std.mem.writeInt(u32, h[18..22], @intCast(payload.len), .little);
            std.mem.writeInt(u32, h[22..26], @intCast(e.data.len), .little);
            std.mem.writeInt(u16, h[26..28], @intCast(e.name.len), .little);
            try out.appendSlice(allocator, &h);
            try out.appendSlice(allocator, e.name);
            try out.appendSlice(allocator, payload);
        }

        const cd_start = out.items.len;
        for (entries, metas) |e, m| {
            var h: [46]u8 = @splat(0);
            std.mem.writeInt(u32, h[0..4], central_sig, .little);
            std.mem.writeInt(u16, h[4..6], 20, .little);
            std.mem.writeInt(u16, h[6..8], 20, .little);
            std.mem.writeInt(u16, h[10..12], m.method, .little);
            std.mem.writeInt(u32, h[16..20], m.crc, .little);
            std.mem.writeInt(u32, h[20..24], m.comp_len, .little);
            std.mem.writeInt(u32, h[24..28], m.uncomp_len, .little);
            std.mem.writeInt(u16, h[28..30], @intCast(e.name.len), .little);
            std.mem.writeInt(u32, h[42..46], m.offset, .little);
            try out.appendSlice(allocator, &h);
            try out.appendSlice(allocator, e.name);
        }

        var t: [22]u8 = @splat(0);
        std.mem.writeInt(u32, t[0..4], eocd_sig, .little);
        std.mem.writeInt(u16, t[8..10], @intCast(entries.len), .little);
        std.mem.writeInt(u16, t[10..12], @intCast(entries.len), .little);
        std.mem.writeInt(u32, t[12..16], @intCast(out.items.len - cd_start), .little);
        std.mem.writeInt(u32, t[16..20], @intCast(cd_start), .little);
        try out.appendSlice(allocator, &t);
        return out.toOwnedSlice(allocator);
    }
};

test "safetensors write and openSlice round-trip" {
    const alloc = std.testing.allocator;
    const weights = [_]f32{ 1.0, -2.5, 3.25, 4.0, 5.5, -6.0 };
    var aw: std.Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();

    try safetensors.write(
        alloc,
        &aw.writer,
        &.{.{
            .name = "layer.weight",
            .dtype = .f32,
            .shape = &.{ 2, 3 },
            .bytes = std.mem.sliceAsBytes(&weights),
        }},
        &.{.{ .key = "format", .value = "pt" }},
    );

    var sf = try safetensors.openSlice(alloc, aw.written());
    defer sf.deinit();
    try std.testing.expectEqualStrings("pt", sf.getMetadata("format").?);
    const t = sf.find("layer.weight").?;
    try std.testing.expectEqual(safetensors.DType.f32, t.dtype);
    try std.testing.expectEqualSlices(usize, &.{ 2, 3 }, t.shapeSlice());
    try std.testing.expectEqual(@as(usize, 6), t.numel());
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&weights), t.bytes);
}

test "npy writeTyped and parse round-trip (1D and 2D)" {
    const alloc = std.testing.allocator;
    const vals = [_]f64{ 1.25, -3.5, 7.0, 0.0 };
    var aw: std.Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();
    try npy.writeTyped(f64, &aw.writer, &.{ 2, 2 }, &vals);

    const view = try npy.parse(aw.written());
    try std.testing.expectEqualStrings("<f8", view.descr);
    try std.testing.expect(!view.fortran_order);
    try std.testing.expectEqualSlices(usize, &.{ 2, 2 }, view.shapeSlice());
    try std.testing.expectEqual(@as(usize, 4 * 8), view.data.len);
}

test "zip STORE and DEFLATE round-trip (including .npz workflow)" {
    const alloc = std.testing.allocator;
    var npy_aw: std.Io.Writer.Allocating = .init(alloc);
    defer npy_aw.deinit();
    const arr = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try npy.writeTyped(f32, &npy_aw.writer, &.{4}, &arr);

    var readme_buf: [15 * 32]u8 = undefined;
    const phrase = "hello deflate! ";
    for (0..32) |i| @memcpy(readme_buf[i * phrase.len ..][0..phrase.len], phrase);

    const archive_bytes = try zip.writeArchive(alloc, &.{
        .{ .name = "arr_0.npy", .data = npy_aw.written(), .compress = false },
        .{ .name = "readme.txt", .data = &readme_buf, .compress = true },
    });
    defer alloc.free(archive_bytes);

    var z = try zip.open(alloc, archive_bytes);
    defer z.deinit(alloc);

    const e0 = z.find("arr_0.npy").?;
    const raw0 = try e0.readAlloc(alloc, 1024 * 1024);
    defer alloc.free(raw0);
    const v0 = try npy.parse(raw0);
    try std.testing.expectEqualSlices(usize, &.{4}, v0.shapeSlice());

    const e1 = z.find("readme.txt").?;
    try std.testing.expectEqual(zip.CompressionMethod.deflate, e1.method);
    const raw1 = try e1.readAlloc(alloc, 1024 * 1024);
    defer alloc.free(raw1);
    try std.testing.expectEqualStrings(&readme_buf, raw1);
}
