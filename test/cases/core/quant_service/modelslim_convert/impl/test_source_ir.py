#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

msmodelslim.core.quant_service.modelslim_convert.impl.source_ir 模块的单元测试
"""

import json
from pathlib import Path

import pytest

from msmodelslim.core.convert.config import ConvertConfig, ModuleRule
from msmodelslim.core.convert.types import IRKind, TensorRef
from msmodelslim.core.quant_service.modelslim_convert.impl.source_ir import (
    bind_tensors_for_module,
    infer_source_ir,
)
from msmodelslim.core.quant_service.modelslim_convert.virtual_module import ModelFreeLinear


def _write_config(tmp_path: Path, payload: dict) -> str:
    model_dir = tmp_path / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return str(model_dir)


class TestInferSourceIr:
    """测试 infer_source_ir 函数"""

    def test_infer_source_ir_return_fp8_when_module_rule_declares_fp8(self):
        mod = ModelFreeLinear(
            full_name="layers.0.q_proj",
            tensor_bindings={"weight": TensorRef("weight", "layers.0.q_proj.weight", "s0", "bf16", (2, 2))},
        )
        config = ConvertConfig(
            model_path="/m",
            save_path="/o",
            module_rules=[
                ModuleRule(match="layers.*.q_proj", source_format="fp8_block", source_ir=IRKind.FP8_BLOCK),
            ],
        )
        result = infer_source_ir(mod, config)
        assert result.kind == IRKind.FP8_BLOCK

    def test_infer_source_ir_return_fp8_when_fp8_checkpoint_and_scale_inv(self, tmp_path: Path):
        model_path = _write_config(
            tmp_path,
            {"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}},
        )
        mod = ModelFreeLinear(
            full_name="layers.0.q_proj",
            tensor_bindings={
                "weight": TensorRef("weight", "layers.0.q_proj.weight", "s0", "bf16", (2, 2)),
                "weight_scale_inv": TensorRef(
                    "weight_scale_inv", "layers.0.q_proj.weight_scale_inv", "s0", "bf16", (1, 1)
                ),
            },
        )
        config = ConvertConfig(model_path=model_path, save_path="/o")
        result = infer_source_ir(mod, config)
        assert result.kind == IRKind.FP8_BLOCK
        assert "checkpoint_profile" in result.evidence

    def test_infer_source_ir_return_fp8_when_scale_inv_in_bindings_without_config(self):
        mod = ModelFreeLinear(
            full_name="layers.0.q_proj",
            tensor_bindings={
                "weight": TensorRef("weight", "layers.0.q_proj.weight", "s0", "float8_e4m3fn", (2, 2)),
                "weight_scale_inv": TensorRef(
                    "weight_scale_inv", "layers.0.q_proj.weight_scale_inv", "s0", "bf16", (1, 1)
                ),
            },
        )
        config = ConvertConfig(model_path="/m", save_path="/o")
        result = infer_source_ir(mod, config)
        assert result.kind == IRKind.FP8_BLOCK
        assert "module_bindings" in result.evidence

    def test_infer_source_ir_return_float_when_fp8_checkpoint_but_unquantized_layer(self, tmp_path: Path):
        model_path = _write_config(
            tmp_path,
            {"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}},
        )
        mod = ModelFreeLinear(
            full_name="layers.0.q_proj",
            tensor_bindings={"weight": TensorRef("weight", "layers.0.q_proj.weight", "s0", "bf16", (2, 2))},
        )
        config = ConvertConfig(model_path=model_path, save_path="/o")
        result = infer_source_ir(mod, config)
        assert result.kind == IRKind.FLOAT
        assert "checkpoint_profile_unquantized_layer" in result.evidence

    def test_infer_source_ir_return_int4_when_ct_checkpoint_and_weight_packed(self, tmp_path: Path):
        model_path = _write_config(
            tmp_path,
            {
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "pack-quantized",
                    "config_groups": {"group_0": {"weights": {"num_bits": 4}}},
                },
            },
        )
        mod = ModelFreeLinear(
            full_name="layers.0.q_proj",
            tensor_bindings={
                "weight_packed": TensorRef("weight_packed", "layers.0.q_proj.weight_packed", "s0", "int32", (2, 2)),
            },
        )
        config = ConvertConfig(model_path=model_path, save_path="/o")
        result = infer_source_ir(mod, config)
        assert result.kind == IRKind.INT4_PACKED

    def test_infer_source_ir_return_gptq_when_gptq_checkpoint_and_qweight(self, tmp_path: Path):
        model_path = _write_config(
            tmp_path,
            {"quantization_config": {"quant_method": "gptq", "bits": 4, "sym": True}},
        )
        mod = ModelFreeLinear(
            full_name="layers.0.q_proj",
            tensor_bindings={
                "qweight": TensorRef("qweight", "layers.0.q_proj.qweight", "s0", "int32", (2, 2)),
            },
        )
        config = ConvertConfig(model_path=model_path, save_path="/o")
        result = infer_source_ir(mod, config)
        assert result.kind == IRKind.GPTQ_INT4

    def test_infer_source_ir_distinguish_int4_and_gptq_with_same_dtype(self, tmp_path: Path):
        int4_path = _write_config(
            tmp_path / "int4",
            {
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "pack-quantized",
                    "config_groups": {"group_0": {"weights": {"num_bits": 4}}},
                },
            },
        )
        gptq_path = _write_config(
            tmp_path / "gptq",
            {"quantization_config": {"quant_method": "gptq", "bits": 4, "sym": True}},
        )
        int4_mod = ModelFreeLinear(
            full_name="layers.0.q_proj",
            tensor_bindings={
                "weight_packed": TensorRef("weight_packed", "layers.0.q_proj.weight_packed", "s0", "int32", (2, 2)),
            },
        )
        gptq_mod = ModelFreeLinear(
            full_name="layers.0.q_proj",
            tensor_bindings={
                "qweight": TensorRef("qweight", "layers.0.q_proj.qweight", "s0", "int32", (2, 2)),
            },
        )
        int4_result = infer_source_ir(int4_mod, ConvertConfig(model_path=int4_path, save_path="/o"))
        gptq_result = infer_source_ir(gptq_mod, ConvertConfig(model_path=gptq_path, save_path="/o"))
        assert int4_result.kind == IRKind.INT4_PACKED
        assert gptq_result.kind == IRKind.GPTQ_INT4

    def test_infer_source_ir_return_float_when_weight_only_binding(self, tmp_path: Path):
        model_path = _write_config(tmp_path, {})
        mod = ModelFreeLinear(
            full_name="layers.0.q_proj",
            tensor_bindings={"weight": TensorRef("weight", "layers.0.q_proj.weight", "s0", "bf16", (2, 2))},
        )
        config = ConvertConfig(model_path=model_path, save_path="/o")
        result = infer_source_ir(mod, config)
        assert result.kind == IRKind.FLOAT


class TestBindTensorsForModule:
    """测试 bind_tensors_for_module 函数"""

    def test_bind_tensors_for_module_resolve_weight_key_when_in_catalog(self):
        rule = ModuleRule(match="layers.*", tensor_map={"weight": "{module}.weight"})
        keys = {"layers.0.q_proj.weight", "layers.1.q_proj.weight"}
        bindings = bind_tensors_for_module("layers.0.q_proj", rule, keys)
        assert "weight" in bindings
        assert bindings["weight"].key == "layers.0.q_proj.weight"

    def test_bind_tensors_for_module_resolve_weight_scale_inv_alias(self):
        rule = ModuleRule(match="layers.*", tensor_map={"weight_scale": "{module}.weight_scale"})
        keys = {"layers.0.q_proj.weight_scale_inv"}
        bindings = bind_tensors_for_module("layers.0.q_proj", rule, keys)
        assert bindings["weight_scale_inv"].key == "layers.0.q_proj.weight_scale_inv"


class TestResolveQuantMode:
    """测试 checkpoint 级模式识别"""

    def test_resolve_quant_mode_raise_when_unsupported_quant_method(self, tmp_path: Path):
        from msmodelslim.core.convert.extend import resolve_quant_mode

        model_path = _write_config(tmp_path, {"quantization_config": {"quant_method": "unknown_fmt"}})
        cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
        with pytest.raises(ValueError, match="unsupported quant_method"):
            resolve_quant_mode(cfg)

    def test_resolve_quant_mode_raise_when_missing_quant_method(self, tmp_path: Path):
        from msmodelslim.core.convert.extend import resolve_quant_mode

        model_path = _write_config(tmp_path, {"quantization_config": {"format": "pack-quantized"}})
        cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
        with pytest.raises(ValueError, match="missing quant_method"):
            resolve_quant_mode(cfg)
