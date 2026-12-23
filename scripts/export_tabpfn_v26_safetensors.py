#!/usr/bin/env python3
"""Export official TabPFN v2.6 checkpoints (.ckpt) + pre-generated column embeddings to .safetensors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file


def spline_borders(num_buckets: int) -> torch.Tensor:
    pts = [
        (0, -128),
        (5, -16.9),
        (20, -13),
        (100, -9.9),
        (200, -8.47),
        (500, -6.48),
        (1000, -4.40),
    ]
    pts = pts + [(2500, 0)] + [(5000 - x, -y) for x, y in pts[::-1]]
    scale = num_buckets / 5000.0
    xp = np.array([x for x, _ in pts]) * scale
    yp = np.array([y for _, y in pts])
    return torch.tensor(np.interp(np.arange(num_buckets + 1), xp, yp), dtype=torch.float32)


def export_v26(src: Path, dst: Path, col_emb_path: Path) -> None:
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

    col_emb = torch.load(col_emb_path, map_location="cpu", weights_only=True).detach().contiguous().to(torch.float32)
    tensors["pre_generated_column_embeddings"] = col_emb

    # Also embed regression borders if regression model
    if config.get("max_num_classes", 0) == 0:
        if "criterion.borders" in tensors:
            tensors["regression_borders"] = tensors.pop("criterion.borders").clone()
        elif "borders" in ckpt:
            tensors["regression_borders"] = ckpt["borders"].detach().contiguous().to(torch.float32)
        else:
            tensors["regression_borders"] = spline_borders(config.get("num_buckets", 5000))

    metadata = {
        "architecture_name": "tabpfn_v2_6",
        "config": json.dumps(config, sort_keys=True),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst), metadata=metadata)
    print(f"Exported {src.name} -> {dst} ({len(tensors)} tensors, {dst.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--col-emb", type=Path, required=True)
    args = p.parse_args()
    export_v26(args.src, args.dst, args.col_emb)


if __name__ == "__main__":
    main()
