const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const options = b.addOptions();
    options.addOption([]const u8, "version", "0.2.0");

    const commons = b.dependency("zbiokit_commons", .{
        .target = target,
        .optimize = optimize,
    });
    const commons_mod = commons.module("zbiokit_commons");

    const lib = b.addModule("ztab", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "zbiokit_commons", .module = commons_mod },
        },
    });

    const exe = b.addExecutable(.{
        .name = "ztab",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "ztab", .module = lib },
                .{ .name = "zbiokit_commons", .module = commons_mod },
                .{ .name = "build_options", .module = options.createModule() },
            },
        }),
    });
    b.installArtifact(exe);

    const c_lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "ztab",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/c_api.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "ztab", .module = lib },
                .{ .name = "zbiokit_commons", .module = commons_mod },
            },
        }),
    });
    b.installArtifact(c_lib);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    run.addPassthruArgs();
    b.step("run", "Run ztab").dependOn(&run.step);

    const test_step = b.step("test", "Run unit tests");
    const lib_tests = b.addTest(.{ .root_module = lib });
    const c_lib_tests = b.addTest(.{ .root_module = c_lib.root_module, .filters = &.{"c_api.test."} });
    test_step.dependOn(&b.addRunArtifact(lib_tests).step);
    test_step.dependOn(&b.addRunArtifact(c_lib_tests).step);
    test_step.dependOn(&exe.step);
}
