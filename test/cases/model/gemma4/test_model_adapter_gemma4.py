#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You may use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from msmodelslim.model.gemma4.model_adapter import Gemma4ModelAdapter
from msmodelslim.utils.security import json_safe_dump, json_safe_load


def test_ascendv1_save_postprocess_exports_tied_lm_head(tmp_path):
    """Tied Gemma4 checkpoints need an explicit FLOAT lm_head export for vLLM Ascend."""
    model_path = tmp_path / "float"
    save_directory = tmp_path / "quant"
    model_path.mkdir()
    save_directory.mkdir()

    embed_key = "model.language_model.embed_tokens.weight"
    embed_weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)

    save_file({embed_key: embed_weight}, model_path / "model-00001-of-00001.safetensors")
    json_safe_dump(
        {"weight_map": {embed_key: "model-00001-of-00001.safetensors"}},
        str(model_path / "model.safetensors.index.json"),
        indent=2,
    )

    json_safe_dump({embed_key: "FLOAT"}, str(save_directory / "quant_model_description.json"), indent=2)
    save_file({embed_key: embed_weight}, save_directory / "quant_model_weights-00001-of-00001.safetensors")

    adapter = Gemma4ModelAdapter.__new__(Gemma4ModelAdapter)
    adapter.model_path = Path(model_path)
    adapter.config = SimpleNamespace(tie_word_embeddings=True)

    adapter.ascendv1_save_postprocess(model=None, save_directory=str(save_directory))

    desc = json_safe_load(str(save_directory / "quant_model_description.json"))
    assert desc["lm_head.weight"] == "FLOAT"

    index = json_safe_load(str(save_directory / "quant_model_weights.safetensors.index.json"))
    weight_file = save_directory / index["weight_map"]["lm_head.weight"]
    with safe_open(str(weight_file), framework="pt", device="cpu") as f:
        lm_head_weight = f.get_tensor("lm_head.weight")
        exported_embed_weight = f.get_tensor(embed_key)

    torch.testing.assert_close(lm_head_weight, embed_weight)
    torch.testing.assert_close(exported_embed_weight, embed_weight)
    assert lm_head_weight.data_ptr() != exported_embed_weight.data_ptr()
