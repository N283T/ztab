#!/usr/bin/env python3
"""Export official TabICL v2 PyTorch checkpoints (.ckpt) to native .safetensors with config metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def export_ckpt(src: Path, dst: Path) -> None:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    sd = ckpt["state_dict"]

    tensors: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        t = v.detach().contiguous().cpu()
        if t.is_floating_point():
            t = t.to(torch.float32)
        tensors[k] = t

    metadata = {
        "architecture_name": "tabicl_v2",
        "config": json.dumps(config, sort_keys=True),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst), metadata=metadata)
    print(f"Exported {src.name} -> {dst} ({len(tensors)} tensors, {dst.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help="Input TabICL .ckpt path")
    parser.add_argument("dst", type=Path, help="Output .safetensors path")
    args = parser.parse_args()
    export_ckpt(args.src, args.dst)


if __name__ == "__main__":
    main()
