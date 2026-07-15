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

from msmodelslim.core.practice.interface import PracticeConfig
from msmodelslim.model.gemma4.model_adapter import (
    Gemma4ModelAdapter,
    _promote_float_buffers_to_parameters,
)
from msmodelslim.utils.security import json_safe_dump, json_safe_load, yaml_safe_load


def test_gemma4_w8a8_practice_has_verified_model_and_device_tags():
    """Gemma4 best practice contains only the verified model and device tags."""
    repo_root = Path(__file__).resolve().parents[4]
    config_path = repo_root / "lab_practice" / "gemma4" / "gemma4_w8a8.yaml"
    config = PracticeConfig.model_validate(yaml_safe_load(str(config_path)))

    assert config.metadata.config_id == config_path.stem
    assert config.metadata.label == {
        "w_bit": 8,
        "a_bit": 8,
        "is_sparse": False,
        "kv_cache": False,
    }
    assert config.metadata.verified_tags == {
        "gemma-4-31B-it": [
            ["vLLM_Ascend", "Atlas_A2_Inference"],
            ["vLLM_Ascend", "Atlas_A3_Inference"],
            ["vLLM_Ascend", "Atlas_A5_Interface"],
        ]
    }


def test_promote_float_buffers_to_parameters():
    """Gemma4 float buffers must be visible to the parameters-only saver."""
    module = torch.nn.Module()
    module.register_buffer("layer_scalar", torch.tensor([1.5], dtype=torch.bfloat16))

    _promote_float_buffers_to_parameters(module)

    assert "layer_scalar" not in module._buffers
    assert isinstance(module.layer_scalar, torch.nn.Parameter)
    assert module.layer_scalar.dtype == torch.float32
    assert not module.layer_scalar.requires_grad


def test_ascendv1_save_postprocess_exports_tied_lm_head(tmp_path):
    """Tied Gemma4 checkpoints need an explicit FLOAT lm_head export for vLLM Ascend."""
    save_directory = tmp_path / "quant"
    save_directory.mkdir()

    embed_key = "model.language_model.embed_tokens.weight"
    embed_weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    embed_file = "quant_model_weights-00001-of-00001.safetensors"

    json_safe_dump(
        {
            "metadata": {"total_size": embed_weight.numel() * embed_weight.element_size()},
            "weight_map": {embed_key: embed_file},
        },
        str(save_directory / "quant_model_weights.safetensors.index.json"),
        indent=2,
    )

    json_safe_dump({embed_key: "FLOAT"}, str(save_directory / "quant_model_description.json"), indent=2)
    save_file({embed_key: embed_weight}, save_directory / embed_file)

    adapter = Gemma4ModelAdapter.__new__(Gemma4ModelAdapter)
    adapter.config = SimpleNamespace(tie_word_embeddings=True)

    adapter.ascendv1_save_postprocess(model=None, save_directory=str(save_directory))
    adapter.ascendv1_save_postprocess(model=None, save_directory=str(save_directory))

    desc = json_safe_load(str(save_directory / "quant_model_description.json"))
    assert desc["lm_head.weight"] == "FLOAT"

    index = json_safe_load(str(save_directory / "quant_model_weights.safetensors.index.json"))
    weight_file = save_directory / index["weight_map"]["lm_head.weight"]
    with safe_open(str(weight_file), framework="pt", device="cpu") as f:
        lm_head_weight = f.get_tensor("lm_head.weight")
    with safe_open(str(save_directory / embed_file), framework="pt", device="cpu") as f:
        exported_embed_weight = f.get_tensor(embed_key)

    torch.testing.assert_close(lm_head_weight, embed_weight)
    torch.testing.assert_close(exported_embed_weight, embed_weight)
    assert lm_head_weight.data_ptr() != exported_embed_weight.data_ptr()
    assert index["metadata"]["total_size"] == 2 * embed_weight.numel() * embed_weight.element_size()
