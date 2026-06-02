#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.
...
-------------------------------------------------------------------------
"""

import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.ir import FP8FakeQuantActivationPerHead, FakeQuantActivationPerToken
from msmodelslim.processor.quant.fa3 import (
    FA3QuantProcessor,
    FA3QuantProcessorConfig,
    FA3QuantAdapterInterface,
    FA3QuantPlaceHolder,
)
from msmodelslim.processor.quant.fa3.processor import FA3AttentionDetails, _FA3PerHeadObserver
from msmodelslim.utils.exception import UnsupportedError, SpecError
from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.ir.qal.qbase import QDType, QScope
from msmodelslim.ir.qal import QParam, QScheme


# ---------------------------------------------------------------------------
# 辅助工厂函数
# ---------------------------------------------------------------------------
def create_qconfig(dtype, scope, symmetric=True, method="minmax"):
    """创建合法的 QConfig 对象"""
    return QConfig(dtype=dtype, scope=scope, symmetric=symmetric, method=method)


def create_branch_qconfig_dict():
    """创建 FA3AttentionDetails 所需的字典"""
    return {
        "fa_q": {"dtype": "int8", "scope": "per_head", "symmetric": True, "method": "minmax"},
        "fa_k": {"dtype": "fp8_e4m3", "scope": "per_head", "symmetric": True, "method": "minmax"},
    }


def create_processor_config(include=None, exclude=None, qconfig=None):
    """直接构造 FA3QuantProcessorConfig 实例，补充必要字段"""
    kwargs = {
        "type": "fa3_quant",
        "include": include if include is not None else ["*"],
        "exclude": exclude if exclude is not None else [],
    }
    if qconfig is not None:
        kwargs["qconfig"] = qconfig
    return FA3QuantProcessorConfig(**kwargs)


def create_mock_adapter():
    """创建模拟适配器"""
    adapter = Mock(spec=FA3QuantAdapterInterface)
    adapter.inject_fa3_placeholders = Mock()
    return adapter


def create_simple_model():
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(64, 64)
            self.block = None
            self.layer = None

        def forward(self, x):
            return self.linear(x)

    return SimpleModel()


# ---------------------------------------------------------------------------
# 配置测试类
# ---------------------------------------------------------------------------
class TestFA3QuantProcessorConfig(unittest.TestCase):
    """测试 FA3QuantProcessorConfig 的构造和默认行为"""

    def test_qconfig_default_to_INT8_per_head_when_qconfig_not_provided(self):
        """未提供 qconfig 时，默认生成 INT8 per‑head 对称 QConfig"""
        config = create_processor_config()
        self.assertIsInstance(config.qconfig, QConfig)
        self.assertEqual(config.qconfig.dtype, QDType.INT8)
        self.assertEqual(config.qconfig.scope, QScope.PER_HEAD)
        self.assertTrue(config.qconfig.symmetric)

    def test_qconfig_stores_instance_when_qconfig_instance_given(self):
        """传入 QConfig 实例时，正确保存该实例"""
        qconfig = create_qconfig(QDType.FP8_E4M3, QScope.PER_HEAD, symmetric=True)
        config = create_processor_config(qconfig=qconfig)
        self.assertIsInstance(config.qconfig, QConfig)
        self.assertEqual(config.qconfig.dtype, QDType.FP8_E4M3)

    def test_qconfig_stores_attention_details_when_branch_dict_given(self):
        """传入包含 fa_q/fa_k/fa_v 的字典时，转换为 FA3AttentionDetails"""
        config = create_processor_config(qconfig=create_branch_qconfig_dict())
        self.assertIsInstance(config.qconfig, FA3AttentionDetails)
        self.assertIsNotNone(config.qconfig.fa_q)
        self.assertIsNotNone(config.qconfig.fa_k)
        self.assertIsNone(config.qconfig.fa_v)

    def test_type_equals_fa3_quant_when_created(self):
        """type 字段固定为 'fa3_quant'"""
        config = create_processor_config()
        self.assertEqual(config.type, "fa3_quant")

    def test_include_exclude_stored_when_provided(self):
        """提供 include/exclude 列表时，正确保存"""
        config = create_processor_config(include=["layer1"], exclude=["layer2"])
        self.assertEqual(config.include, ["layer1"])
        self.assertEqual(config.exclude, ["layer2"])


# ---------------------------------------------------------------------------
# 处理器测试类
# ---------------------------------------------------------------------------
class TestFA3QuantProcessor(unittest.TestCase):
    """测试 FA3QuantProcessor 的初始化、属性和 pre/postprocess 方法"""

    def setUp(self):
        self.adapter = create_mock_adapter()
        # 提供一个纯净的模型，用于那些不需要动态修改的测试
        self.simple_model = create_simple_model()

    # ---------- 初始化（正常/异常） ----------
    def test_init_stores_config_and_adapter_when_valid(self):
        config = create_processor_config()
        processor = FA3QuantProcessor(self.simple_model, config, self.adapter)
        self.assertEqual(processor.config, config)
        self.assertEqual(processor.adapter, self.adapter)
        self.assertIsNotNone(processor.include)
        self.assertIsNotNone(processor.exclude)

    def test_init_raises_UnsupportedError_when_adapter_is_None(self):
        config = create_processor_config()
        with self.assertRaises(UnsupportedError):
            FA3QuantProcessor(self.simple_model, config, adapter=None)

    def test_init_raises_UnsupportedError_when_adapter_not_interface(self):
        config = create_processor_config()
        with self.assertRaises(UnsupportedError):
            FA3QuantProcessor(self.simple_model, config, adapter=Mock())

    # ---------- 属性方法 ----------
    def test_is_data_free_returns_False_when_per_head_qconfig(self):
        config = create_processor_config()
        processor = FA3QuantProcessor(self.simple_model, config, self.adapter)
        self.assertFalse(processor.is_data_free())

    def test_support_distributed_returns_True_always(self):
        config = create_processor_config()
        processor = FA3QuantProcessor(self.simple_model, config, self.adapter)
        self.assertTrue(processor.support_distributed())

    # ---------- preprocess ----------
    @patch("msmodelslim.processor.quant.fa3.processor.dist.is_initialized", return_value=False)
    def test_preprocess_calls_adapter_and_replaces_placeholder_when_dist_not_init(self, mock_dist):
        config = create_processor_config(include=["block.fa_q"])
        # 创建包含 placeholder 的局部模型，不污染 self
        model = create_simple_model()
        block = nn.Module()
        block.fa_q = FA3QuantPlaceHolder(ratio=0.9)
        model.block = block

        processor = FA3QuantProcessor(model, config, self.adapter)
        request = BatchProcessRequest(name="block", module=block, datas=None, outputs=None)
        self.adapter.inject_fa3_placeholders.side_effect = None

        processor.preprocess(request)

        self.adapter.inject_fa3_placeholders.assert_called_once()
        call_args = self.adapter.inject_fa3_placeholders.call_args[0]
        self.assertEqual(call_args[0], "block")
        self.assertIs(call_args[1], block)
        should_inject = call_args[2]
        self.assertTrue(should_inject("block.fa_q"))
        self.assertFalse(should_inject("block.other"))
        self.assertIsInstance(block.fa_q, _FA3PerHeadObserver)

    @patch("msmodelslim.processor.quant.fa3.processor.dist.is_initialized", return_value=False)
    def test_preprocess_logs_warning_when_adapter_raises(self, mock_dist):
        self.adapter.inject_fa3_placeholders.side_effect = RuntimeError("mock error")
        config = create_processor_config()
        # 创建独立模型，不动态添加属性到 self
        model = create_simple_model()
        block = nn.Module()
        model.block = block
        processor = FA3QuantProcessor(model, config, self.adapter)

        request = BatchProcessRequest(name="block", module=block, datas=None, outputs=None)

        with self.assertLogs('msmodelslim.processor.fa3_quant', level='WARNING') as log:
            processor.preprocess(request)
        self.assertTrue(any("mock error" in msg for msg in log.output))

    # ---------- postprocess ----------
    def _prepare_postprocess_model(self, scope=QScope.PER_HEAD, collect_data=True):
        """构建一个包含 observer 子模块的模型，并返回 processor 和相关对象。
        此方法完全自包含，不使用 self.model。
        """
        model = create_simple_model()
        config = create_processor_config(
            include=["layer.fa_q"], qconfig=create_qconfig(QDType.INT8, scope, symmetric=True)
        )
        processor = FA3QuantProcessor(model, config, self.adapter)

        layer = nn.Module()
        observer = _FA3PerHeadObserver(ratio=1.0, name="layer.fa_q")
        layer.fa_q = observer
        model.layer = layer

        if collect_data:
            observer(torch.randn(2, 4, 10, 16))

        request = BatchProcessRequest(name="layer", module=layer, datas=None, outputs=None)
        return processor, request, layer, observer

    @patch("msmodelslim.processor.quant.fa3.processor.calculate_qparam")
    @patch("msmodelslim.ir.FP8FakeQuantActivationPerHead")
    def test_postprocess_replaces_observer_with_per_head_IR_when_calibrated(self, mock_activation, mock_calc):
        processor, request, layer, observer = self._prepare_postprocess_model(scope=QScope.PER_HEAD)

        fake_qparam = QParam(
            scheme=QScheme(scope=QScope.PER_HEAD, dtype=QDType.FP8_E4M3, symmetric=True), ext={"scale": torch.rand(4)}
        )
        mock_calc.return_value = fake_qparam
        real_ir = FP8FakeQuantActivationPerHead(fake_qparam)
        mock_activation.create.return_value = real_ir

        processor.postprocess(request)

        mock_calc.assert_called_once()
        _, kwargs = mock_calc.call_args
        self.assertTrue(torch.equal(kwargs["min_val"], observer.min_val.squeeze()))
        self.assertTrue(torch.equal(kwargs["max_val"], observer.max_val.squeeze()))
        self.assertEqual(kwargs["q_dtype"], QDType.INT8)

        self.assertIsInstance(layer.fa_q, FP8FakeQuantActivationPerHead)

        test_input = torch.randn(2, 4, 10, 16)
        with torch.no_grad():
            output = layer.fa_q(test_input)
        self.assertEqual(output.shape, test_input.shape)

    def test_postprocess_raises_SpecError_when_no_calibration_data(self):
        processor, request, _, _ = self._prepare_postprocess_model(scope=QScope.PER_HEAD, collect_data=False)
        with self.assertRaises(SpecError) as ctx:
            processor.postprocess(request)
        self.assertIn("no any update_stats", str(ctx.exception))

    @patch("msmodelslim.ir.auto.AutoFakeQuantActivation.create")
    def test_postprocess_replaces_observer_with_per_token_IR_when_per_token_qconfig(self, mock_create):
        # 使用自包含的模型构建方式
        model = create_simple_model()
        config = create_processor_config(
            include=["layer.fa_q"], qconfig=create_qconfig(QDType.FP8_E4M3, QScope.PER_TOKEN, symmetric=True)
        )
        processor = FA3QuantProcessor(model, config, self.adapter)

        layer = nn.Module()
        layer.fa_q = _FA3PerHeadObserver(ratio=1.0)
        model.layer = layer

        request = BatchProcessRequest(name="layer", module=layer, datas=None, outputs=None)

        fake_qparam = QParam(scheme=QScheme(scope=QScope.PER_TOKEN, dtype=QDType.FP8_E4M3, symmetric=True))
        real_ir = FakeQuantActivationPerToken(fake_qparam)
        mock_create.return_value = real_ir

        processor.postprocess(request)
        mock_create.assert_called_once()
        self.assertIs(layer.fa_q, real_ir)

    def test_postprocess_raises_UnsupportedError_when_unsupported_scope(self):
        model = create_simple_model()
        config = create_processor_config(
            include=["layer.fa_q"], qconfig=create_qconfig(QDType.INT8, QScope.PER_CHANNEL, symmetric=True)
        )
        processor = FA3QuantProcessor(model, config, self.adapter)

        layer = nn.Module()
        observer = _FA3PerHeadObserver(ratio=1.0)
        layer.fa_q = observer
        model.layer = layer
        observer(torch.randn(2, 4, 10, 16))

        request = BatchProcessRequest(name="layer", module=layer, datas=None, outputs=None)
        with self.assertRaises(UnsupportedError):
            processor.postprocess(request)

    def test_postprocess_clears_dist_helper_after_execution(self):
        processor, request, _, _ = self._prepare_postprocess_model()
        processor.dist_helper = Mock()
        processor.postprocess(request)
        self.assertIsNone(processor.dist_helper)


if __name__ == '__main__':
    unittest.main()
