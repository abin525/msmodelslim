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

msmodelslim.processor.convert.kernels.gptq_int4 模块的单元测试
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from msmodelslim.processor.convert.kernels.gptq_int4 import (
    gptq_dequant_to_linear_weight,
    unpack_cols,
    unpack_rows,
)


class TestGptqDequantToLinearWeight:
    """测试 gptq_dequant_to_linear_weight 函数"""

    def test_gptq_dequant_to_linear_weight_return_float_weight_when_symmetric_without_qzeros(self):
        in_features, out_features, group_size = 128, 64, 32
        num_groups = in_features // group_size
        qweight = torch.zeros(in_features // 8, out_features, dtype=torch.int32)
        qweight[0, 0] = 8 << 0  # quantized zero -> dequant 0
        scales = torch.ones(num_groups, out_features, dtype=torch.float16) * 0.5
        g_idx = torch.div(torch.arange(in_features), group_size, rounding_mode="floor").to(torch.int32)

        weight = gptq_dequant_to_linear_weight(
            qweight,
            scales,
            bits=4,
            sym=True,
            qzeros=None,
            g_idx=g_idx,
            quant_cfg={"desc_act": False},
        )
        assert weight.shape == (out_features, in_features)
        assert weight.dtype == torch.float32
        assert torch.allclose(weight[0, 0], torch.tensor(0.0), atol=1e-4)

    def test_gptq_dequant_to_linear_weight_return_same_result_when_symmetric_with_qzeros_placeholder(self):
        """sym=true 时即使 checkpoint 带 qzeros 占位，也不走 qzeros 路径。"""
        in_features, out_features, group_size = 128, 64, 32
        num_groups = in_features // group_size
        qweight = torch.zeros(in_features // 8, out_features, dtype=torch.int32)
        qweight[0, 0] = 8 << 0
        scales = torch.ones(num_groups, out_features, dtype=torch.float16) * 0.5
        g_idx = torch.div(torch.arange(in_features), group_size, rounding_mode="floor").to(torch.int32)
        # dummy qzeros should not change symmetric dequant result
        qzeros = torch.full((num_groups, out_features // 8), -2004318072, dtype=torch.int32)

        with_qzeros = gptq_dequant_to_linear_weight(
            qweight,
            scales,
            bits=4,
            sym=True,
            qzeros=qzeros,
            g_idx=g_idx,
            quant_cfg={"desc_act": False, "checkpoint_format": "gptq"},
        )
        without_qzeros = gptq_dequant_to_linear_weight(
            qweight,
            scales,
            bits=4,
            sym=True,
            qzeros=None,
            g_idx=g_idx,
            quant_cfg={"desc_act": False},
        )
        assert torch.allclose(with_qzeros, without_qzeros, rtol=0, atol=1e-4)

    def test_gptq_dequant_to_linear_weight_raise_value_error_when_asymmetric_without_qzeros(self):
        qweight = torch.zeros(16, 8, dtype=torch.int32)
        scales = torch.ones(4, 8, dtype=torch.float16)
        g_idx = torch.zeros(128, dtype=torch.int32)
        with pytest.raises(ValueError, match="asymmetric GPTQ requires qzeros"):
            gptq_dequant_to_linear_weight(
                qweight,
                scales,
                bits=4,
                sym=False,
                qzeros=None,
                g_idx=g_idx,
                quant_cfg={},
            )

    def test_gptq_dequant_to_linear_weight_match_bf16_reference_when_fused_expert_checkpoint_given(self):
        """与原始 BF16 fused expert 权重对比（Qwen3.5 MoE gate/up/down）。"""
        bf16_path = Path("/data/models/Qwen3.5-35B-A3B")
        gptq_path = Path("/data/models/Qwen3.5-35B-A3B-GPTQ-Int4")
        if not bf16_path.is_dir() or not gptq_path.is_dir():
            pytest.skip("reference BF16/GPTQ checkpoints not available")

        from safetensors import safe_open

        bf16_idx = json.loads((bf16_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        gptq_idx = json.loads((gptq_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        quant_cfg = json.loads((gptq_path / "config.json").read_text(encoding="utf-8"))["quantization_config"]

        layer, expert = 0, 0
        gu_key = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
        dn_key = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
        with safe_open(bf16_path / bf16_idx["weight_map"][gu_key], framework="pt", device="cpu") as f:
            fused_gu = f.get_tensor(gu_key)
        with safe_open(bf16_path / bf16_idx["weight_map"][dn_key], framework="pt", device="cpu") as f:
            fused_dn = f.get_tensor(dn_key)

        cases = (
            ("gate_proj", fused_gu[expert, :512, :]),
            ("up_proj", fused_gu[expert, 512:, :]),
            ("down_proj", fused_dn[expert]),
        )
        for proj, ref_bf16 in cases:
            prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}"
            shard = gptq_idx["weight_map"][prefix + ".qweight"]
            with safe_open(gptq_path / shard, framework="pt", device="cpu") as f:
                qweight = f.get_tensor(prefix + ".qweight")
                scales = f.get_tensor(prefix + ".scales")
                qzeros = f.get_tensor(prefix + ".qzeros")
                g_idx = f.get_tensor(prefix + ".g_idx")

            weight = gptq_dequant_to_linear_weight(
                qweight,
                scales,
                bits=4,
                sym=True,
                qzeros=qzeros,
                g_idx=g_idx,
                quant_cfg=quant_cfg,
            ).to(torch.bfloat16)

            ref = ref_bf16.to(torch.bfloat16)
            cos = torch.nn.functional.cosine_similarity(
                weight.flatten().float(),
                ref.flatten().float(),
                dim=0,
            ).item()
            max_diff = (weight.float() - ref.float()).abs().max().item()
            assert cos >= 0.98, f"{proj}: cosine {cos:.4f} too low vs original BF16"
            assert max_diff <= 0.05, f"{proj}: max_diff {max_diff:.4f} too large vs original BF16"

    def test_gptq_dequant_to_linear_weight_return_expected_weight_when_asymmetric_with_qzeros(self):
        qweight = torch.zeros(16, 8, dtype=torch.int32)
        qweight[0, 0] = (3 << 0) | (5 << 4)
        scales = torch.ones(4, 8, dtype=torch.float32) * 2.0
        g_idx = torch.div(torch.arange(128), 32, rounding_mode="floor").to(torch.int32)
        qzeros = torch.zeros(4, 1, dtype=torch.int32)
        qzeros[0, 0] = (1 << 0) | (1 << 4)  # packed ones

        weight = gptq_dequant_to_linear_weight(
            qweight,
            scales,
            bits=4,
            sym=False,
            qzeros=qzeros,
            g_idx=g_idx,
            quant_cfg={"checkpoint_format": "marlin"},
        )
        wi = unpack_rows(qweight, 4)
        zeros = unpack_cols(qzeros, 4)
        expected = (wi.float() - zeros.float()[g_idx.long()]) * scales.float()[g_idx.long()]
        expected = expected.t().contiguous()
        assert torch.allclose(weight, expected, rtol=0, atol=1e-3)
