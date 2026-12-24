//! Apache Parquet Thrift metadata structures (`FileMetaData`, `SchemaElement`,
//! `RowGroup`, `ColumnChunk`, `PageHeader`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const thrift = @import("thrift.zig");

pub const Error = error{
    InvalidMetadata,
    UnsupportedFeature,
} || thrift.Error || Allocator.Error;

pub const PhysicalType = enum(i32) {
    boolean = 0,
    int32 = 1,
    int64 = 2,
    int96 = 3,
    float = 4,
    double = 5,
    byte_array = 6,
    fixed_len_byte_array = 7,
    _,
};

pub const FieldRepetitionType = enum(i32) {
    required = 0,
    optional = 1,
    repeated = 2,
    _,
};

pub const CompressionCodec = enum(i32) {
    uncompressed = 0,
    snappy = 1,
    gzip = 2,
    lzo = 3,
    brotli = 4,
    lz4 = 5,
    zstd = 6,
    lz4_raw = 7,
    _,
};

pub const Encoding = enum(i32) {
    plain = 0,
    plain_dictionary = 2,
    rle = 3,
    bit_packed = 4,
    delta_binary_packed = 5,
    delta_length_byte_array = 6,
    delta_byte_array = 7,
    rle_dictionary = 8,
    byte_stream_split = 9,
    _,
};

pub const PageType = enum(i32) {
    data_page = 0,
    index_page = 1,
    dictionary_page = 2,
    data_page_v2 = 3,
    _,
};

pub const ConvertedType = enum(i32) {
    utf8 = 0,
    map = 1,
    map_key_value = 2,
    list = 3,
    @"enum" = 4,
    decimal = 5,
    date = 6,
    time_millis = 7,
    time_micros = 8,
    timestamp_millis = 9,
    timestamp_micros = 10,
    uint_8 = 11,
    uint_16 = 12,
    uint_32 = 13,
    uint_64 = 14,
    int_8 = 15,
    int_16 = 16,
    int_32 = 17,
    int_64 = 18,
    json = 19,
    bson = 20,
    interval = 21,
    _,
};

pub const SchemaElement = struct {
    physical_type: ?PhysicalType = null,
    type_length: ?i32 = null,
    repetition_type: ?FieldRepetitionType = null,
    name: []const u8 = "",
    num_children: ?i32 = null,
    converted_type: ?ConvertedType = null,
    scale: ?i32 = null,
    precision: ?i32 = null,
    field_id: ?i32 = null,
};

pub const LeafColumn = struct {
    /// Dot-joined path (e.g. `"smiles"` or `"nested.x"`), allocated from arena.
    path: []const u8,
    name: []const u8,
    physical_type: PhysicalType,
    type_length: ?i32,
    converted_type: ?ConvertedType,
    max_def_level: u16,
    max_rep_level: u16,
    is_optional: bool,
};

pub const KeyValue = struct {
    key: []const u8,
    value: ?[]const u8 = null,
};

pub const ColumnMetaData = struct {
    physical_type: PhysicalType = .boolean,
    encodings: []Encoding = &.{},
    path_in_schema: [][]const u8 = &.{},
    codec: CompressionCodec = .uncompressed,
    num_values: i64 = 0,
    total_uncompressed_size: i64 = 0,
    total_compressed_size: i64 = 0,
    data_page_offset: i64 = 0,
    index_page_offset: ?i64 = null,
    dictionary_page_offset: ?i64 = null,
};

pub const ColumnChunk = struct {
    file_path: ?[]const u8 = null,
    file_offset: i64 = 0,
    meta_data: ?ColumnMetaData = null,
};

pub const RowGroup = struct {
    columns: []ColumnChunk = &.{},
    total_byte_size: i64 = 0,
    num_rows: i64 = 0,
};

pub const FileMetaData = struct {
    version: i32 = 0,
    schema: []SchemaElement = &.{},
    num_rows: i64 = 0,
    row_groups: []RowGroup = &.{},
    key_value_metadata: []KeyValue = &.{},
    created_by: ?[]const u8 = null,
    leaf_columns: []LeafColumn = &.{},
};

pub const DataPageHeader = struct {
    num_values: i32 = 0,
    encoding: Encoding = .plain,
    definition_level_encoding: Encoding = .rle,
    repetition_level_encoding: Encoding = .rle,
};

pub const DictionaryPageHeader = struct {
    num_values: i32 = 0,
    encoding: Encoding = .plain,
    is_sorted: bool = false,
};

pub const DataPageHeaderV2 = struct {
    num_values: i32 = 0,
    num_nulls: i32 = 0,
    num_rows: i32 = 0,
    encoding: Encoding = .plain,
    definition_levels_byte_length: i32 = 0,
    repetition_levels_byte_length: i32 = 0,
    is_compressed: bool = true,
};

pub const PageHeader = struct {
    page_type: PageType = .data_page,
    uncompressed_page_size: i32 = 0,
    compressed_page_size: i32 = 0,
    crc: ?i32 = null,
    data_page_header: ?DataPageHeader = null,
    dictionary_page_header: ?DictionaryPageHeader = null,
    data_page_header_v2: ?DataPageHeaderV2 = null,
};

/// Parse `FileMetaData` from Thrift Compact bytes. Allocations use `arena`.
pub fn parseFileMetaData(arena: Allocator, bytes: []const u8) Error!FileMetaData {
    var r = thrift.Reader.init(bytes);
    var meta: FileMetaData = .{};
    var last_id: i16 = 0;

    while (try r.readFieldHeader(&last_id)) |fh| {
        switch (fh.field_id) {
            1 => meta.version = try r.readZigZagI32(),
            2 => {
                const lh = try r.readListHeader();
                const elems = try arena.alloc(SchemaElement, lh.size);
                for (elems) |*e| e.* = try readSchemaElement(&r);
                meta.schema = elems;
            },
            3 => meta.num_rows = try r.readZigZagI64(),
            4 => {
                const lh = try r.readListHeader();
                const rgs = try arena.alloc(RowGroup, lh.size);
                for (rgs) |*rg| rg.* = try readRowGroup(arena, &r);
                meta.row_groups = rgs;
            },
            5 => {
                const lh = try r.readListHeader();
                const kvs = try arena.alloc(KeyValue, lh.size);
                for (kvs) |*kv| kv.* = try readKeyValue(&r);
                meta.key_value_metadata = kvs;
            },
            6 => meta.created_by = try r.readBinary(),
            else => try r.skipFieldValue(fh.wire_type),
        }
    }

    meta.leaf_columns = try buildLeafColumns(arena, meta.schema);
    return meta;
}

fn readSchemaElement(r: *thrift.Reader) Error!SchemaElement {
    var el: SchemaElement = .{};
    var last_id: i16 = 0;
    while (try r.readFieldHeader(&last_id)) |fh| {
        switch (fh.field_id) {
            1 => el.physical_type = @fromBackingInt(@intCast(try r.readZigZagI32())),
            2 => el.type_length = try r.readZigZagI32(),
            3 => el.repetition_type = @fromBackingInt(@intCast(try r.readZigZagI32())),
            4 => el.name = try r.readBinary(),
            5 => el.num_children = try r.readZigZagI32(),
            6 => el.converted_type = @fromBackingInt(@intCast(try r.readZigZagI32())),
            7 => el.scale = try r.readZigZagI32(),
            8 => el.precision = try r.readZigZagI32(),
            9 => el.field_id = try r.readZigZagI32(),
            else => try r.skipFieldValue(fh.wire_type),
        }
    }
    return el;
}

fn readKeyValue(r: *thrift.Reader) Error!KeyValue {
    var kv: KeyValue = .{ .key = "" };
    var last_id: i16 = 0;
    while (try r.readFieldHeader(&last_id)) |fh| {
        switch (fh.field_id) {
            1 => kv.key = try r.readBinary(),
            2 => kv.value = try r.readBinary(),
            else => try r.skipFieldValue(fh.wire_type),
        }
    }
    return kv;
}

fn readRowGroup(arena: Allocator, r: *thrift.Reader) Error!RowGroup {
    var rg: RowGroup = .{};
    var last_id: i16 = 0;
    while (try r.readFieldHeader(&last_id)) |fh| {
        switch (fh.field_id) {
            1 => {
                const lh = try r.readListHeader();
                const cols = try arena.alloc(ColumnChunk, lh.size);
                for (cols) |*c| c.* = try readColumnChunk(arena, r);
                rg.columns = cols;
            },
            2 => rg.total_byte_size = try r.readZigZagI64(),
            3 => rg.num_rows = try r.readZigZagI64(),
            else => try r.skipFieldValue(fh.wire_type),
        }
    }
    return rg;
}

fn readColumnChunk(arena: Allocator, r: *thrift.Reader) Error!ColumnChunk {
    var cc: ColumnChunk = .{};
    var last_id: i16 = 0;
    while (try r.readFieldHeader(&last_id)) |fh| {
        switch (fh.field_id) {
            1 => cc.file_path = try r.readBinary(),
            2 => cc.file_offset = try r.readZigZagI64(),
            3 => cc.meta_data = try readColumnMetaData(arena, r),
            else => try r.skipFieldValue(fh.wire_type),
        }
    }
    return cc;
}

fn readColumnMetaData(arena: Allocator, r: *thrift.Reader) Error!ColumnMetaData {
    var cm: ColumnMetaData = .{};
    var last_id: i16 = 0;
    while (try r.readFieldHeader(&last_id)) |fh| {
        switch (fh.field_id) {
            1 => cm.physical_type = @fromBackingInt(@intCast(try r.readZigZagI32())),
            2 => {
                const lh = try r.readListHeader();
                const encs = try arena.alloc(Encoding, lh.size);
                for (encs) |*e| e.* = @fromBackingInt(@intCast(try r.readZigZagI32()));
                cm.encodings = encs;
            },
            3 => {
                const lh = try r.readListHeader();
                const parts = try arena.alloc([]const u8, lh.size);
                for (parts) |*p| p.* = try r.readBinary();
                cm.path_in_schema = parts;
            },
            4 => cm.codec = @fromBackingInt(@intCast(try r.readZigZagI32())),
            5 => cm.num_values = try r.readZigZagI64(),
            6 => cm.total_uncompressed_size = try r.readZigZagI64(),
            7 => cm.total_compressed_size = try r.readZigZagI64(),
            9 => cm.data_page_offset = try r.readZigZagI64(),
            10 => cm.index_page_offset = try r.readZigZagI64(),
            11 => cm.dictionary_page_offset = try r.readZigZagI64(),
            else => try r.skipFieldValue(fh.wire_type),
        }
    }
    return cm;
}

/// Parse a `PageHeader` at the start of `bytes`, returning the header and how
/// many bytes of `bytes` were consumed by the header.
pub fn parsePageHeader(bytes: []const u8) Error!struct { header: PageHeader, consumed: usize } {
    var r = thrift.Reader.init(bytes);
    var ph: PageHeader = .{};
    var last_id: i16 = 0;
    while (try r.readFieldHeader(&last_id)) |fh| {
        switch (fh.field_id) {
            1 => ph.page_type = @fromBackingInt(@intCast(try r.readZigZagI32())),
            2 => ph.uncompressed_page_size = try r.readZigZagI32(),
            3 => ph.compressed_page_size = try r.readZigZagI32(),
            4 => ph.crc = try r.readZigZagI32(),
            5 => ph.data_page_header = try readDataPageHeader(&r),
            7 => ph.dictionary_page_header = try readDictionaryPageHeader(&r),
            8 => ph.data_page_header_v2 = try readDataPageHeaderV2(&r),
            else => try r.skipFieldValue(fh.wire_type),
        }
    }
    return .{ .header = ph, .consumed = r.pos };
}

fn readDataPageHeader(r: *thrift.Reader) Error!DataPageHeader {
    var h: DataPageHeader = .{};
    var last_id: i16 = 0;
    while (try r.readFieldHeader(&last_id)) |fh| {
        switch (fh.field_id) {
            1 => h.num_values = try r.readZigZagI32(),
            2 => h.encoding = @fromBackingInt(@intCast(try r.readZigZagI32())),
            3 => h.definition_level_encoding = @fromBackingInt(@intCast(try r.readZigZagI32())),
            4 => h.repetition_level_encoding = @fromBackingInt(@intCast(try r.readZigZagI32())),
            else => try r.skipFieldValue(fh.wire_type),
        }
    }
    return h;
}

fn readDictionaryPageHeader(r: *thrift.Reader) Error!DictionaryPageHeader {
    var h: DictionaryPageHeader = .{};
    var last_id: i16 = 0;
    while (try r.readFieldHeader(&last_id)) |fh| {
        switch (fh.field_id) {
            1 => h.num_values = try r.readZigZagI32(),
            2 => h.encoding = @fromBackingInt(@intCast(try r.readZigZagI32())),
            3 => h.is_sorted = fh.wire_type == .bool_true,
            else => try r.skipFieldValue(fh.wire_type),
        }
    }
    return h;
}

fn readDataPageHeaderV2(r: *thrift.Reader) Error!DataPageHeaderV2 {
    var h: DataPageHeaderV2 = .{};
    var last_id: i16 = 0;
    while (try r.readFieldHeader(&last_id)) |fh| {
        switch (fh.field_id) {
            1 => h.num_values = try r.readZigZagI32(),
            2 => h.num_nulls = try r.readZigZagI32(),
            3 => h.num_rows = try r.readZigZagI32(),
            4 => h.encoding = @fromBackingInt(@intCast(try r.readZigZagI32())),
            5 => h.definition_levels_byte_length = try r.readZigZagI32(),
            6 => h.repetition_levels_byte_length = try r.readZigZagI32(),
            7 => h.is_compressed = fh.wire_type == .bool_true,
            else => try r.skipFieldValue(fh.wire_type),
        }
    }
    return h;
}

/// Walk the pre-order Parquet schema tree to derive leaf columns and their max
/// definition / repetition levels.
fn buildLeafColumns(arena: Allocator, schema: []const SchemaElement) Error![]LeafColumn {
    if (schema.len == 0) return &.{};
    var leaves: std.ArrayList(LeafColumn) = .empty;
    var path_parts: std.ArrayList([]const u8) = .empty;
    var idx: usize = 0;
    try walkSchema(arena, schema, &idx, 0, 0, &path_parts, &leaves, true);
    return leaves.toOwnedSlice(arena);
}

fn walkSchema(
    arena: Allocator,
    schema: []const SchemaElement,
    idx: *usize,
    def_level: u16,
    rep_level: u16,
    path_parts: *std.ArrayList([]const u8),
    leaves: *std.ArrayList(LeafColumn),
    is_root: bool,
) Error!void {
    if (idx.* >= schema.len) return error.InvalidMetadata;
    const elem = schema[idx.*];
    idx.* += 1;

    var cur_def = def_level;
    var cur_rep = rep_level;
    if (!is_root) {
        if (elem.repetition_type) |rt| {
            switch (rt) {
                .optional => cur_def += 1,
                .repeated => {
                    cur_def += 1;
                    cur_rep += 1;
                },
                else => {},
            }
        }
        try path_parts.append(arena, elem.name);
    }
    defer if (!is_root) {
        _ = path_parts.pop();
    };

    const num_children = elem.num_children orelse 0;
    if (num_children > 0 or (is_root and elem.physical_type == null)) {
        const n: usize = std.math.cast(usize, num_children) orelse return error.InvalidMetadata;
        for (0..n) |_| {
            try walkSchema(arena, schema, idx, cur_def, cur_rep, path_parts, leaves, false);
        }
    } else {
        const pt = elem.physical_type orelse return error.InvalidMetadata;
        const path = try std.mem.join(arena, ".", path_parts.items);
        try leaves.append(arena, .{
            .path = path,
            .name = elem.name,
            .physical_type = pt,
            .type_length = elem.type_length,
            .converted_type = elem.converted_type,
            .max_def_level = cur_def,
            .max_rep_level = cur_rep,
            .is_optional = cur_def > 0,
        });
    }
}
