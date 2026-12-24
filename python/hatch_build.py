"""Custom Hatchling build hook to compile and bundle libztab and the ztab CLI."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        if os.environ.get("ZTAB_NO_BUNDLE") == "1":
            return

        pkg_root = Path(self.root).resolve()
        repo_root = pkg_root.parent
        out_pkg = pkg_root / "ztab"

        if not (repo_root / "build.zig").exists():
            return

        subprocess.run(
            ["zig", "build", "-Doptimize=ReleaseFast"],
            cwd=repo_root,
            check=True,
        )

        lib_ext = ".dylib" if sys.platform == "darwin" else ".so"
        lib_src = repo_root / "zig-out" / "lib" / f"libztab{lib_ext}"
        if lib_src.exists():
            shutil.copy2(lib_src, out_pkg / lib_src.name)

        cli_src = repo_root / "zig-out" / "bin" / "ztab"
        if cli_src.exists():
            shutil.copy2(cli_src, out_pkg / cli_src.name)
            os.chmod(out_pkg / cli_src.name, 0o755)
