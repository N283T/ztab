#!/usr/bin/env python3
"""Export NVIDIA Kumo-Tabular .pt checkpoints to clean .safetensors for ztab."""

import json
import os
import torch
from safetensors.torch import save_file

CONFIGS = {
    "small": {
        "cell_channels": 128,
        "num_embedding_layers": 4,
        "num_embedding_heads": 4,
        "num_inducing_points": 128,
        "group_size": 3,
        "num_frequencies": 32,
        "num_readout_tokens": 4,
        "icl_channels": 512,
        "num_icl_layers": 12,
        "num_icl_heads": 8,
        "num_icl_key_value_heads_for_query": 0,
    },
    "large": {
        "cell_channels": 256,
        "num_embedding_layers": 6,
        "num_embedding_heads": 4,
        "num_inducing_points": 256,
        "group_size": 3,
        "num_frequencies": 32,
        "num_readout_tokens": 4,
        "icl_channels": 1024,
        "num_icl_layers": 24,
        "num_icl_heads": 16,
        "num_icl_key_value_heads_for_query": 2,
    },
}


def export_one(pt_path: str, out_path: str, size: str, task: str) -> None:
    if not os.path.exists(pt_path):
        print(f"SKIP missing: {pt_path}")
        return
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    tensors = {}
    rope_inv = None
    for k, v in sd.items():
        if k.endswith(".0.inv_freq"):
            if rope_inv is None:
                rope_inv = v.detach().contiguous().float().clone()
            continue
        nk = k.replace(".sdpa.query_scaling.", ".query_scaling.")
        tensors[nk] = v.detach().contiguous().float().clone()
    if rope_inv is not None:
        tensors["row_embedding.rope.inv_freq"] = rope_inv

    meta = {
        "format": "kumo-tabular-v1",
        "size": size,
        "task": task,
        "config": json.dumps(CONFIGS[size]),
    }
    save_file(tensors, out_path, metadata=meta)
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Wrote {out_path} ({mb:.1f} MB, {len(tensors)} tensors)")


def main() -> None:
    base = os.path.expanduser("~/.cache/ztab/kumo")
    for size in ("small", "large"):
        for task, fname in (("classification", "classifier"), ("regression", "regressor")):
            pt = os.path.join(base, f"{size}_{fname}.pt")
            st = os.path.join(base, f"{size}_{fname}.safetensors")
            export_one(pt, st, size, task)


if __name__ == "__main__":
    main()
