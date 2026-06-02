#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2
-------------------------------------------------------------------------
"""
import torch
import torch.nn as nn

from msmodelslim.processor.flat_quant.flat_quant import FlatQuantProcessorConfig
from msmodelslim.processor.flat_quant.flat_quant_utils.flat_fake_quant_linear import (
    FlatFakeQuantLinear,
    ForwardMode,
)
from msmodelslim.processor.flat_quant.flat_quant_utils.structure_pair import (
    AttnLinearLinearPair,
    AttnNormLinearPair,
    MLPLinearLinearPair,
    NormLinearPair,
    StructurePair,
)
from msmodelslim.processor.flat_quant.flat_quant_utils.trans_matrix import GeneralMatrixTrans


def _make_config(add_diag=False, diag_init="one_style", tran_type="svd", diag_relu=False):
    """构造一个用于测试的最小 FlatQuantProcessorConfig。"""
    # init=True 字段只包含 type/include/exclude，其余走默认值
    return FlatQuantProcessorConfig(
        type="flatquant",
        include=["*"],
        exclude=[],
    )


class _NormLinearModel(nn.Module):
    """带 Norm + Linear 的最小模型（适配 NormLinearPair）。"""

    def __init__(self, in_features=8, out_features=8):
        super().__init__()
        self.attn_norm = nn.LayerNorm(in_features)
        self.q_proj = nn.Linear(in_features, out_features)

    def tie_weights(self):
        pass


class _LinearLinearModel(nn.Module):
    """带 pre/post Linear 的最小模型（适配 LinearLinearPair）。"""

    def __init__(self, in_features=8, out_features=8):
        super().__init__()
        self.gate_proj = nn.Linear(in_features, out_features)
        self.up_proj = nn.Linear(in_features, out_features)
        self.down_proj = nn.Linear(out_features, in_features)

    def tie_weights(self):
        pass


class TestNormLinearPair:
    """Test suite for NormLinearPair — Norm + Linear PAI。"""

    def _make_pair(self, model, config, source="attn_norm", target="q_proj"):
        return NormLinearPair(
            config=config,
            norm_name=source,
            linear_name=target,
            prefix_name="",
            model=model,
        )

    def test_init_stores_config_and_sources(self):
        """主路径：构造时应记录 config、source、target。"""
        model = _NormLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)

        assert pair.config is config
        assert "attn_norm" in pair.source_modules
        assert "q_proj" in pair.target_modules

    def test_wrap_linear_replaces_target_with_flat_fake_quant_linear(self):
        """主路径：wrap_linear 应将 target Linear 替换为 FlatFakeQuantLinear。"""
        model = _NormLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)

        pair.wrap_linear()

        # q_proj 应该是 FlatFakeQuantLinear
        assert isinstance(model.q_proj, FlatFakeQuantLinear)

    def test_wrap_linear_creates_trans_matrix(self):
        """主路径：wrap_linear 应创建 linear_trans（GeneralMatrixTrans）。"""
        model = _NormLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)

        pair.wrap_linear()

        assert isinstance(pair.linear_trans, GeneralMatrixTrans)

    def test_wrap_linear_replaces_norm_with_flat_norm_wrapper(self):
        """主路径：wrap_linear 应将 source Norm 替换为 FlatNormWrapper。"""
        from msmodelslim.processor.flat_quant.flat_quant_utils.flat_fake_quant_linear import FlatNormWrapper
        model = _NormLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)

        pair.wrap_linear()

        # attn_norm 应该是 FlatNormWrapper
        assert isinstance(model.attn_norm, FlatNormWrapper)

    def test_change_mode_switches_internal_mode(self):
        """主路径：change_mode 应切换 linear_trans 模式（不抛错）。"""
        model = _NormLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)
        pair.wrap_linear()

        # 切换到 EVAL 模式
        pair.change_mode(ForwardMode.EVAL)

        # linear_trans 的子模块应都已切换（_eval_mode=True）
        assert pair.linear_trans.left_trans._eval_mode is True
        assert pair.linear_trans.right_trans._eval_mode is True

    def test_change_mode_to_calib_does_not_reparameterize(self):
        """主路径：change_mode(CALIB) 不应触发重参数化（保留 trainable 状态）。"""
        model = _NormLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)
        pair.wrap_linear()

        pair.change_mode(ForwardMode.CALIB)

        # CALIB 模式下不应重参数化
        assert pair.linear_trans.left_trans._eval_mode is False
        assert pair.linear_trans.right_trans._eval_mode is False

    def test_rollback_trans_is_no_op(self):
        """主路径：rollback_trans 是预留 no-op（不抛错）。"""
        model = _NormLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)
        pair.wrap_linear()

        pair.rollback_trans("attn_norm")

        # 不应抛错


class TestAttnNormLinearPair:
    """Test suite for AttnNormLinearPair — 注意力层 Norm+Linear PAI。"""

    def _make_pair(self, model, config):
        return AttnNormLinearPair(
            config=config,
            attn_norm_name="attn_norm",
            linear_name=["q_proj"],
            prefix_name="",
            model=model,
        )

    def test_init_sets_register_to_true(self):
        """主路径：AttnNormLinearPair 应被注册到 support_structure_pairs。"""
        assert AttnNormLinearPair._register is True
        assert AttnNormLinearPair in StructurePair.support_structure_pairs

    def test_wrap_linear_replaces_q_proj_with_flat_fake_quant_linear(self):
        """主路径：wrap_linear 应替换 attn 后的 q_proj 为 FlatFakeQuantLinear。"""
        model = _NormLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)

        pair.wrap_linear()

        assert isinstance(model.q_proj, FlatFakeQuantLinear)


class TestAttnLinearLinearPair:
    """Test suite for AttnLinearLinearPair — 注意力层 Linear+Linear PAI。"""

    def _make_pair(self, model, config):
        return AttnLinearLinearPair(
            config=config,
            pre_linear_name="q_proj",
            post_linear_name="up_proj",
            prefix_name="",
            model=model,
            head_dim=4,
            num_attention_heads=2,
        )

    def test_init_stores_config_and_source_target(self):
        """主路径：构造时应记录 source/target。"""
        model = _LinearLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)

        assert "q_proj" in pair.source_modules
        assert "up_proj" in pair.target_modules

    def test_wrap_linear_creates_flat_fake_quant_linear(self):
        """主路径：wrap_linear 应将 post Linear 替换为 FlatFakeQuantLinear。"""
        model = _LinearLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)

        pair.wrap_linear()

        # post_linear (up_proj) 应被替换
        assert isinstance(model.up_proj, FlatFakeQuantLinear)


class TestMLPLinearLinearPair:
    """Test suite for MLPLinearLinearPair — MLP 层 Linear+Linear PAI。"""

    def _make_pair(self, model, config):
        return MLPLinearLinearPair(
            config=config,
            pre_linear_name="gate_proj",
            post_linear_name="up_proj",
            prefix_name="",
            model=model,
        )

    def test_init_stores_config(self):
        """主路径：构造时应记录 config。"""
        model = _LinearLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)

        assert pair.config is config
        assert "gate_proj" in pair.source_modules
        assert "up_proj" in pair.target_modules

    def test_wrap_linear_creates_flat_fake_quant_linear(self):
        """主路径：wrap_linear 应将 post Linear 替换为 FlatFakeQuantLinear。"""
        model = _LinearLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)

        pair.wrap_linear()

        assert isinstance(model.up_proj, FlatFakeQuantLinear)

    def test_rollback_trans_does_not_raise_when_called(self):
        """主路径：rollback_trans 是预留 no-op。"""
        model = _LinearLinearModel()
        config = _make_config()
        pair = self._make_pair(model, config)
        pair.wrap_linear()

        pair.rollback_trans("up_proj")

        # 不应抛错


class TestStructurePairUtility:
    """Test suite for StructurePair 工具方法。"""

    def test_contain_returns_true_when_name_in_target_modules(self):
        """主路径：contain 应在 name 命中 target_modules 时返回 True。"""
        from msmodelslim.processor.flat_quant.flat_quant_utils.structure_pair import StructurePair
        # 用 Mock（_register=False 防污染）
        class _Mock(StructurePair, register=False):
            def __init__(self):
                self.target_modules = ["layer.weight", "layer.bias"]
            def wrap_linear(self): pass
            def rollback_trans(self, pair_name=""): pass
            def change_mode(self, mod): pass
        m = _Mock()

        assert m.contain("layer.weight") is True
        assert m.contain("layer.bias") is True
        assert m.contain("other") is False
