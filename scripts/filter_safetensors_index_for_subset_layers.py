#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 model.safetensors.index.json 裁剪为「仅前 N 个 decoder 层 + 全局权重」，且只保留磁盘上已存在的 shard。

用于 ModelScope/HF 减层下载后：若仍使用仓库自带的完整 index，Transformers 会按 index 打开
全部 shard（多卡时每个 rank 都会加载），缺文件即报错。加载前裁剪 index 可避免访问未下载的
model-XXXXX-of-YYYYY.safetensors。

用法:
  python scripts/filter_safetensors_index_for_subset_layers.py \\
    --model_dir /path/to/model --num_layers 5

首次运行会将原文件备份为 model.safetensors.index.json.bak_full。
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_dir", type=Path, required=True, help="含 model.safetensors.index.json 的模型目录")
    p.add_argument("--num_layers", type=int, required=True, help="保留的 decoder 层数 [0, num_layers)")
    args = p.parse_args()

    model_dir: Path = args.model_dir
    num_layers: int = args.num_layers
    if num_layers < 1:
        raise SystemExit("--num_layers must be >= 1")

    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise SystemExit(f"missing {index_path}")

    bak = model_dir / "model.safetensors.index.json.bak_full"
    if not bak.is_file():
        shutil.copy2(index_path, bak)
        print(f"backup: {bak}")

    data = json.loads(index_path.read_text())
    wm = data.get("weight_map")
    if not isinstance(wm, dict):
        raise SystemExit("invalid index: missing weight_map")

    existing = {f.name for f in model_dir.glob("model-*-of-*.safetensors")}

    def keep_key(k: str) -> bool:
        if "model.layers." in k:
            rest = k.split("model.layers.", 1)[1]
            lid = int(rest.split(".", 1)[0])
            return lid < num_layers
        return True

    new_wm: dict[str, str] = {}
    for k, shard in wm.items():
        if not keep_key(k):
            continue
        if shard not in existing:
            continue
        new_wm[k] = shard

    data["weight_map"] = new_wm
    meta = data.get("metadata")
    if isinstance(meta, dict) and "total_size" in meta:
        del meta["total_size"]

    index_path.write_text(json.dumps(data, indent=2))
    print(
        f"filtered {index_path}: keys {len(wm)} -> {len(new_wm)}, "
        f"shards used: {sorted(set(new_wm.values()))}"
    )


if __name__ == "__main__":
    main()
