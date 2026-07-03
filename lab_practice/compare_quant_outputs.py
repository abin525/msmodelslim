#!/usr/bin/env python3
"""Compare two msmodelslim quant output directories (safetensors + description)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def load_index(path: Path) -> dict[str, str]:
    with (path / "quant_model_weights.safetensors.index.json").open(encoding="utf-8") as f:
        return json.load(f)["weight_map"]


def load_tensor(dir_path: Path, weight_map: dict[str, str], key: str) -> torch.Tensor:
    shard = dir_path / weight_map[key]
    tensors = load_file(str(shard))
    return tensors[key]


def compare_dirs(a: Path, b: Path) -> int:
    map_a = load_index(a)
    map_b = load_index(b)
    keys_a, keys_b = set(map_a), set(map_b)
    if keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)[:5]
        only_b = sorted(keys_b - keys_a)[:5]
        print(f"KEY MISMATCH: only_a={len(keys_a - keys_b)} only_b={len(keys_b - keys_a)}")
        if only_a:
            print("  sample only_a:", only_a)
        if only_b:
            print("  sample only_b:", only_b)
        return 1

    max_diff = 0.0
    mismatched = 0
    for key in sorted(keys_a):
        ta = load_tensor(a, map_a, key)
        tb = load_tensor(b, map_b, key)
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            print(f"SHAPE/DTYPE MISMATCH {key}: {ta.shape}/{ta.dtype} vs {tb.shape}/{tb.dtype}")
            return 1
        diff = (ta.float() - tb.float()).abs().max().item()
        max_diff = max(max_diff, diff)
        if diff != 0.0:
            mismatched += 1

    desc_a = json.loads((a / "quant_model_description.json").read_text(encoding="utf-8"))
    desc_b = json.loads((b / "quant_model_description.json").read_text(encoding="utf-8"))
    desc_equal = desc_a == desc_b

    print(f"Compared {len(keys_a)} tensors")
    print(f"max_abs_diff={max_diff}")
    print(f"nonzero_diff_tensors={mismatched}")
    print(f"quant_model_description.json equal={desc_equal}")
    return 0 if max_diff == 0.0 and desc_equal else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <dir_a> <dir_b>")
        sys.exit(2)
    sys.exit(compare_dirs(Path(sys.argv[1]), Path(sys.argv[2])))
