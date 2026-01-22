# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

"""
AscendV1 export postprocess utilities.

This module provides reusable logic to rewrite exported artifacts produced by
`ascendv1_saver`:
  - `quant_model_description.json`
  - sharded `quant_model_weights-*-of-*.safetensors`
  - `quant_model_weights.safetensors.index.json`

Typical usage:
  remap_ascendv1_export(save_directory, {"*": "thinker.{0}"})
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence

from safetensors import safe_open

from msmodelslim.core.quant_service.modelslim_v1.save.utils.safetensors import (
    BufferedSafetensorsWriter,
)
from msmodelslim.model.common.weight_key_remap import build_key_remap_rules, remap_key
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.security import (
    MAX_READ_FILE_SIZE_32G,
    get_valid_read_path,
    json_safe_dump,
    json_safe_load,
)


ASCENDV1_DESC_JSON_NAME = "quant_model_description.json"
ASCENDV1_WEIGHTS_INDEX_NAME = "quant_model_weights.safetensors.index.json"
ASCENDV1_WEIGHTS_PREFIX = "quant_model_weights"

# Keys in quant_model_description.json that are not weight names.
DEFAULT_RESERVED_DESC_KEYS = {
    "version",
    "model_quant_type",
    "metadata",
    "group_size",
    "kv_cache_type",
    "kv_quant_type",
}


def _safe_is_noop_desc_remap(desc: Dict[str, Any], rules) -> bool:
    """
    Return True if applying rules would not change any non-reserved string keys.
    """
    for k in desc.keys():
        if not isinstance(k, str) or k in DEFAULT_RESERVED_DESC_KEYS:
            continue
        if remap_key(k, rules) != k:
            return False
    return True


def remap_ascendv1_export(
    save_directory: str,
    key_remap: Mapping[str, str] | Sequence[tuple[str, str]],
    *,
    max_part_file_gb: int = 4,
    weights_prefix: str = ASCENDV1_WEIGHTS_PREFIX,
    reserved_desc_keys: set[str] = DEFAULT_RESERVED_DESC_KEYS,
    tmp_prefix: str | None = None,
) -> None:
    """
    Rewrite AscendV1 export artifacts by remapping tensor names via glob rules.

    Args:
        save_directory: Directory containing AscendV1 export artifacts.
        key_remap: Ordered mapping (glob pattern -> replacement template).
        max_part_file_gb: Max GB size per output shard (used by BufferedSafetensorsWriter).
        weights_prefix: Weights prefix (default: "quant_model_weights").
        reserved_desc_keys: Keys in quant_model_description.json to keep unchanged.
        tmp_prefix: Optional temporary weights prefix. If not set, uses f"{weights_prefix}_tmp".
    """
    logger = get_logger()
    # 根据传入的key_map创建映射规则
    rules = build_key_remap_rules(key_remap)

    desc_path = os.path.join(save_directory, ASCENDV1_DESC_JSON_NAME)
    index_path = os.path.join(save_directory, f"{weights_prefix}.safetensors.index.json")

    if not os.path.exists(desc_path):
        logger.warning(f"AscendV1 remap skipped: missing {desc_path}")
        return

    desc = json_safe_load(desc_path, check_user_stat=False)
    if not isinstance(desc, dict):
        logger.warning("AscendV1 remap skipped: quant_model_description.json is not a dict")
        return

    # 1) Remap description keys (idempotent).
    if not _safe_is_noop_desc_remap(desc, rules):
        new_desc: Dict[str, Any] = {}
        for k, v in desc.items():
            if not isinstance(k, str) or k in reserved_desc_keys:
                new_desc[k] = v
                continue
            nk = remap_key(k, rules)
            new_desc[nk] = v
        json_safe_dump(new_desc, desc_path, indent=2, check_user_stat=False)
        logger.info("AscendV1 remap: updated quant_model_description.json")

    # 2) Remap safetensors + index (requires index).
    if not os.path.exists(index_path):
        logger.warning(
            f"AscendV1 remap: missing {index_path}; "
            "skipping safetensors remap (downstream may fail to load)."
        )
        return

    index = json_safe_load(index_path, check_user_stat=False)
    weight_map = index.get("weight_map", {})
    if not isinstance(weight_map, dict) or not weight_map:
        logger.warning("AscendV1 remap skipped: index weight_map is empty or invalid")
        return

    # If index keys already match remap (common case), skip heavy rewrite.
    # We treat this as a noop if every key maps to itself.
    all_keys = [k for k in weight_map.keys() if isinstance(k, str)]
    if all(remap_key(k, rules) == k for k in all_keys):
        logger.info("AscendV1 remap: safetensors keys already match rules; skip")
        return

    # Group original tensor keys by shard file.
    file_to_keys: Dict[str, List[str]] = defaultdict(list)
    for k, fname in weight_map.items():
        if isinstance(k, str) and isinstance(fname, str):
            file_to_keys[fname].append(k)

    tmp_prefix = tmp_prefix or f"{weights_prefix}_tmp"
    writer = BufferedSafetensorsWriter(
        logger=logger,
        max_gb_size=max_part_file_gb,
        save_directory=save_directory,
        save_prefix=tmp_prefix,
    )

    # Stream rewrite tensors.
    for fname, keys in file_to_keys.items():
        fpath = os.path.join(save_directory, fname)
        fpath = get_valid_read_path(fpath, extensions="safetensors", size_max=MAX_READ_FILE_SIZE_32G)
        with safe_open(fpath, framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                nk = remap_key(k, rules)
                writer.write(nk, t)
    writer.close()

    # Swap tmp artifacts into place.
    tmp_index_path = os.path.join(save_directory, f"{tmp_prefix}.safetensors.index.json")
    tmp_index = json_safe_load(tmp_index_path, check_user_stat=False)
    tmp_wm = tmp_index.get("weight_map", {})
    if not isinstance(tmp_wm, dict) or not tmp_wm:
        raise ValueError("AscendV1 remap failed: tmp index weight_map invalid/empty")

    # Determine old/new shard file names from indices (no globbing).
    old_shards = {v for v in weight_map.values() if isinstance(v, str)}
    new_shards = {v for v in tmp_wm.values() if isinstance(v, str)}

    # 1) backup old -> *.bak
    backups: List[tuple[str, str]] = []
    for fname in sorted(old_shards):
        src = os.path.join(save_directory, fname)
        if not os.path.exists(src):
            continue
        dst = src + ".bak"
        if os.path.exists(dst):
            os.remove(dst)
        os.replace(src, dst)
        backups.append((dst, src))
    if os.path.exists(index_path):
        dst = index_path + ".bak"
        if os.path.exists(dst):
            os.remove(dst)
        os.replace(index_path, dst)
        backups.append((dst, index_path))

    # 2) move new shards into old prefix filenames (by rewriting values in tmp index)
    # NOTE: weight_map keys are tensor names, values are filenames.
    fixed_wm: Dict[str, Any] = {}
    for k, v in tmp_wm.items():
        if isinstance(v, str) and v.startswith(tmp_prefix + "-"):
            fixed_wm[k] = v.replace(tmp_prefix + "-", weights_prefix + "-", 1)
        else:
            fixed_wm[k] = v
    tmp_index["weight_map"] = fixed_wm

    # move files according to rewritten filenames
    for fname in sorted(new_shards):
        src = os.path.join(save_directory, fname)
        if not os.path.exists(src):
            continue
        dst_name = fname.replace(tmp_prefix + "-", weights_prefix + "-", 1) if fname.startswith(tmp_prefix + "-") else fname
        dst = os.path.join(save_directory, dst_name)
        os.replace(src, dst)

    # write final index and delete tmp index file
    json_safe_dump(tmp_index, index_path, indent=2, check_user_stat=False)
    os.remove(tmp_index_path)

    # 3) delete backups after success
    for bak, _orig in backups:
        try:
            if os.path.exists(bak):
                os.remove(bak)
        except Exception:
            pass

    logger.info("AscendV1 remap: rewrote safetensors keys and index successfully")
