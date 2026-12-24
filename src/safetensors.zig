//! Zero-copy mmap safetensors loader (single-file & sharded) with `__metadata__` support.
//!
//! Format specification:
//!   - bytes [0..8]: u64 little-endian header length `N`
//!   - bytes [8..8+N]: UTF-8 JSON mapping tensor names to `{dtype, shape, data_offsets: [start, end]}`
//!     and optional `"__metadata__": { key: value, ... }`
//!   - bytes [8+N..]: raw little-endian tensor data; `data_offsets` are relative to `8 + N`.

const std = @import("std");
const posix = std.posix;
const Allocator = std.mem.Allocator;

pub const DType = enum {
    f32,
    bf16,
    f16,
    i32,
    i64,
    i8,
    u8,
    bool_,

    pub fn parse(s: []const u8) ?DType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "BOOL")) return .bool_;
        return null;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .f32, .i32 => 4,
            .bf16, .f16 => 2,
            .i64 => 8,
            .i8, .u8, .bool_ => 1,
        };
    }
};

pub const TensorInfo = struct {
    dtype: DType,
    ndim: u8,
    shape: [6]usize,
    shard_idx: u16,
    offset: usize, // absolute byte offset within the shard mapping
    len: usize,

    pub fn numel(self: TensorInfo) usize {
        var n: usize = 1;
        for (self.shape[0..self.ndim]) |d| n *= d;
        return n;
    }
};

const MappedShard = struct {
    data: []align(std.heap.page_size_min) const u8,

    fn open(path: []const u8) !MappedShard {
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        if (stat.size < 8) return error.InvalidSafetensors;
        const size: usize = @intCast(stat.size);
        const mapped = try posix.mmap(
            null,
            size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        return .{ .data = mapped };
    }

    fn deinit(self: MappedShard) void {
        posix.munmap(self.data);
    }
};

pub const Store = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    shards: std.ArrayList(MappedShard) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,
    metadata: std.StringHashMapUnmanaged([]const u8) = .empty,

    pub fn open(allocator: Allocator, path: []const u8) !Store {
        var store: Store = .{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
        errdefer store.deinit();

        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();

        if (std.mem.endsWith(u8, path, ".safetensors")) {
            try store.addShard(path);
            return store;
        }

        const single = try std.fs.path.join(allocator, &.{ path, "model.safetensors" });
        defer allocator.free(single);
        if (std.Io.Dir.cwd().access(io, single, .{})) |_| {
            try store.addShard(single);
            return store;
        } else |_| {}

        var dir = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
        defer dir.close(io);
        var shard_names: std.ArrayList([]u8) = .empty;
        defer {
            for (shard_names.items) |s| allocator.free(s);
            shard_names.deinit(allocator);
        }
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".safetensors")) {
                try shard_names.append(allocator, try allocator.dupe(u8, entry.name));
            }
        }
        if (shard_names.items.len == 0) return error.NoSafetensorsFound;
        std.mem.sort([]u8, shard_names.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
        for (shard_names.items) |name| {
            const full = try std.fs.path.join(allocator, &.{ path, name });
            defer allocator.free(full);
            try store.addShard(full);
        }
        return store;
    }

    pub fn deinit(self: *Store) void {
        for (self.shards.items) |s| s.deinit();
        self.shards.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        self.metadata.deinit(self.allocator);
        self.arena.deinit();
        self.* = undefined;
    }

    fn addShard(self: *Store, path: []const u8) !void {
        const shard = try MappedShard.open(path);
        errdefer shard.deinit();

        const header_len: usize = @intCast(std.mem.readInt(u64, shard.data[0..8], .little));
        if (8 + header_len > shard.data.len) return error.InvalidSafetensors;
        const header_bytes = shard.data[8 .. 8 + header_len];
        const data_base = 8 + header_len;

        const shard_idx: u16 = @intCast(self.shards.items.len);
        try self.shards.append(self.allocator, shard);

        const arena_alloc = self.arena.allocator();
        const parsed = try std.json.parseFromSlice(std.json.Value, arena_alloc, header_bytes, .{});
        if (parsed.value != .object) return error.InvalidSafetensors;

        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) {
                if (kv.value_ptr.* == .object) {
                    var mit = kv.value_ptr.object.iterator();
                    while (mit.next()) |mkv| {
                        if (mkv.value_ptr.* == .string) {
                            const mk = try arena_alloc.dupe(u8, mkv.key_ptr.*);
                            const mv = try arena_alloc.dupe(u8, mkv.value_ptr.string);
                            try self.metadata.put(self.allocator, mk, mv);
                        }
                    }
                }
                continue;
            }
            if (kv.value_ptr.* != .object) return error.InvalidSafetensors;
            const obj = kv.value_ptr.object;
            const dtype_val = obj.get("dtype") orelse return error.InvalidSafetensors;
            if (dtype_val != .string) return error.InvalidSafetensors;
            const dtype = DType.parse(dtype_val.string) orelse return error.UnsupportedDType;

            const shape_val = obj.get("shape") orelse return error.InvalidSafetensors;
            if (shape_val != .array) return error.InvalidSafetensors;
            if (shape_val.array.items.len > 6) return error.UnsupportedRank;
            var shape: [6]usize = .{ 1, 1, 1, 1, 1, 1 };
            for (shape_val.array.items, 0..) |dim, i| {
                if (dim != .integer or dim.integer < 0) return error.InvalidSafetensors;
                shape[i] = @intCast(dim.integer);
            }

            const off_val = obj.get("data_offsets") orelse return error.InvalidSafetensors;
            if (off_val != .array or off_val.array.items.len != 2) return error.InvalidSafetensors;
            const start: usize = @intCast(off_val.array.items[0].integer);
            const end: usize = @intCast(off_val.array.items[1].integer);
            if (end < start or data_base + end > shard.data.len) return error.InvalidSafetensors;

            const key_copy = try arena_alloc.dupe(u8, name);
            try self.tensors.put(self.allocator, key_copy, .{
                .dtype = dtype,
                .ndim = @intCast(shape_val.array.items.len),
                .shape = shape,
                .shard_idx = shard_idx,
                .offset = data_base + start,
                .len = end - start,
            });
        }
    }

    pub fn has(self: *const Store, name: []const u8) bool {
        return self.tensors.contains(name);
    }

    pub fn get(self: *const Store, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn getMeta(self: *const Store, key: []const u8) ?[]const u8 {
        return self.metadata.get(key);
    }

    pub fn rawBytes(self: *const Store, info: TensorInfo) []const u8 {
        const shard = self.shards.items[info.shard_idx];
        return shard.data[info.offset .. info.offset + info.len];
    }

    /// Decode any float tensor (F32, BF16, F16) into a caller-provided f32 slice.
    pub fn readF32Into(self: *const Store, name: []const u8, dst: []f32) !TensorInfo {
        const info = self.tensors.get(name) orelse return error.TensorNotFound;
        const n = info.numel();
        if (dst.len != n) return error.ShapeMismatch;
        const raw = self.rawBytes(info);
        switch (info.dtype) {
            .f32 => {
                @memcpy(std.mem.sliceAsBytes(dst), raw);
            },
            .bf16 => {
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    dst[i] = @bitCast(@as(u32, bits) << 16);
                }
            },
            .f16 => {
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    const h: f16 = @bitCast(bits);
                    dst[i] = @floatCast(h);
                }
            },
            else => return error.UnsupportedDType,
        }
        return info;
    }

    /// Decode any float tensor (F32, BF16, F16) into BF16 u16 bits (round-to-nearest-even).
    pub fn readBf16Into(self: *const Store, name: []const u8, dst: []u16) !TensorInfo {
        const info = self.tensors.get(name) orelse return error.TensorNotFound;
        const n = info.numel();
        if (dst.len != n) return error.ShapeMismatch;
        const raw = self.rawBytes(info);
        switch (info.dtype) {
            .bf16 => {
                @memcpy(std.mem.sliceAsBytes(dst), raw);
            },
            .f32 => {
                const src = std.mem.bytesAsSlice(u32, @as([]align(1) const u8, raw));
                for (0..n) |i| {
                    const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                    _ = src;
                    dst[i] = f32BitsToBf16(bits);
                }
            },
            .f16 => {
                for (0..n) |i| {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    const f: f32 = @floatCast(@as(f16, @bitCast(bits)));
                    dst[i] = f32BitsToBf16(@bitCast(f));
                }
            },
            else => return error.UnsupportedDType,
        }
        return info;
    }

    /// Decode any float tensor (F32, BF16, F16) into IEEE-754 F16 u16 bits.
    pub fn readF16Into(self: *const Store, name: []const u8, dst: []u16) !TensorInfo {
        const info = self.tensors.get(name) orelse return error.TensorNotFound;
        const n = info.numel();
        if (dst.len != n) return error.ShapeMismatch;
        const raw = self.rawBytes(info);
        switch (info.dtype) {
            .f16 => {
                @memcpy(std.mem.sliceAsBytes(dst), raw);
            },
            .f32 => {
                for (0..n) |i| {
                    const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                    dst[i] = f32ToF16(@bitCast(bits));
                }
            },
            .bf16 => {
                for (0..n) |i| {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    dst[i] = f32ToF16(bf16ToF32(bits));
                }
            },
            else => return error.UnsupportedDType,
        }
        return info;
    }

    pub fn readF32Alloc(self: *const Store, allocator: Allocator, name: []const u8) !struct { info: TensorInfo, data: []f32 } {
        const info = self.tensors.get(name) orelse return error.TensorNotFound;
        const data = try allocator.alloc(f32, info.numel());
        errdefer allocator.free(data);
        _ = try self.readF32Into(name, data);
        return .{ .info = info, .data = data };
    }
};

pub inline fn f32ToF16(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

pub inline fn f16ToF32(h: u16) f32 {
    const hf: f16 = @bitCast(h);
    return @floatCast(hf);
}

pub inline fn f32BitsToBf16(bits: u32) u16 {
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff + lsb);
    return @truncate(rounded >> 16);
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

test "safetensors bf16 roundtrip" {
    const vals = [_]f32{ 0.0, 1.0, -2.5, 3.1415926, 1234.5 };
    for (vals) |v| {
        const b = f32BitsToBf16(@bitCast(v));
        const r = bf16ToF32(b);
        try std.testing.expect(@abs(r - v) <= @abs(v) * 0.01 + 1e-6);
    }
}
