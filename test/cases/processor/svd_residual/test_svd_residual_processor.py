from unittest.mock import patch

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.processor.svd_residual.processor import (
    SVDResidualProcessor,
    SVDResidualProcessorConfig,
)
from msmodelslim.utils.config_map import ConfigSet


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 有 L1/L2 的线性层，用于触发 hook 注册
        self.linear_with_svd = nn.Linear(4, 4)
        self.linear_with_svd.L1 = torch.nn.Parameter(torch.randn(4, 4))
        self.linear_with_svd.L2 = torch.nn.Parameter(torch.randn(4, 4))
        # 无 L1/L2 的线性层，用于走到 continue 分支
        self.linear_without_svd = nn.Linear(4, 4)
        # 嵌套模块，用于递归分支
        self.sub = nn.Module()
        self.sub.inner_linear = nn.Linear(4, 4)
        self.sub.inner_linear.L1 = torch.nn.Parameter(torch.randn(4, 4))
        self.sub.inner_linear.L2 = torch.nn.Parameter(torch.randn(4, 4))


class DummyLayerSVDDecomposer:
    def __init__(self, config, include, exclude):
        self.config = config
        self.include = include
        self.exclude = exclude
        self.calls = []

    def decompose(self, name, module):
        self.calls.append((name, module))


class DummyBatchProcessRequest(BatchProcessRequest):
    def __init__(self, name: str, module: nn.Module):
        self.name = name
        self.module = module


@pytest.fixture
def dummy_model():
    return DummyModel()


@pytest.fixture
def svd_config_default():
    return SVDResidualProcessorConfig()


@pytest.fixture
def svd_config_with_patterns():
    # include/exclude 配置包含可匹配与不可匹配的模式，以触发 unmatched_keys 分支
    return SVDResidualProcessorConfig(
        include=["linear_with_svd", "not_exists_include"],
        exclude=["linear_without_svd", "not_exists_exclude"],
    )


def test_SVDResidualProcessorConfig_given_default_when_create_then_has_expected_defaults():
    cfg = SVDResidualProcessorConfig()
    assert cfg.type == "svd_res"
    assert cfg.rank == 32
    assert cfg.include == ["*"]
    assert cfg.exclude == []


def test_SVDResidualProcessorConfig_given_custom_when_invalid_rank_then_fail_validation():
    with pytest.raises(Exception):
        SVDResidualProcessorConfig(rank=8)


def test_SVDResidualProcessor_given_model_and_config_when_init_then_internal_state_set(
    dummy_model, svd_config_default, monkeypatch
):
    # 使用假的 LayerSVDDecomposer，以便后续检查 process 调用情况
    monkeypatch.setattr(
        "msmodelslim.processor.svd_residual.processor.LayerSVDDecomposer",
        DummyLayerSVDDecomposer,
    )
    processor = SVDResidualProcessor(model=dummy_model, config=svd_config_default)

    assert processor.config is svd_config_default
    assert isinstance(processor.include, ConfigSet)
    assert isinstance(processor.exclude, ConfigSet)
    assert isinstance(processor.layer_svd_decomposer, DummyLayerSVDDecomposer)


def test_SVDResidualProcessor_given_any_when_is_data_free_then_true(
    dummy_model, svd_config_default, monkeypatch
):
    monkeypatch.setattr(
        "msmodelslim.processor.svd_residual.processor.LayerSVDDecomposer",
        DummyLayerSVDDecomposer,
    )
    processor = SVDResidualProcessor(model=dummy_model, config=svd_config_default)
    assert processor.is_data_free() is True


@patch("msmodelslim.processor.svd_residual.processor.get_logger")
def test_SVDResidualProcessor_given_patterns_when_post_run_then_log_unmatched(mock_get_logger, dummy_model, svd_config_with_patterns, monkeypatch):
    # 使用真正的 ConfigSet 行为，构造不匹配 key，触发 _warning_unmatched_pattern
    monkeypatch.setattr(
        "msmodelslim.processor.svd_residual.processor.LayerSVDDecomposer",
        DummyLayerSVDDecomposer,
    )
    processor = SVDResidualProcessor(model=dummy_model, config=svd_config_with_patterns)
    processor.post_run()

    # 校验 include/exclude 的 warning 是否被输出
    mock_get_logger().warning.assert_called()


@patch("msmodelslim.processor.svd_residual.processor.get_logger")
def test_SVDResidualProcessor_given_no_unmatched_when_post_run_then_no_warning(
    mock_get_logger, dummy_model, svd_config_default, monkeypatch
):
    # 默认 include=["*"], exclude=[]，不期望有 unmatched warning
    monkeypatch.setattr(
        "msmodelslim.processor.svd_residual.processor.LayerSVDDecomposer",
        DummyLayerSVDDecomposer,
    )
    processor = SVDResidualProcessor(model=dummy_model, config=svd_config_default)

    unmatched_include = processor.include.unmatched_keys()
    unmatched_exclude = processor.exclude.unmatched_keys()

    assert unmatched_include in (set(), {"*"}, ["*"], [])
    assert unmatched_exclude in (set(), {"*"}, ["*"], [])

    processor.post_run()

    # 默认配置不应输出 unmatched 的 warning
    mock_get_logger().warning.assert_not_called()


def test_SVDResidualProcessor_given_request_when_process_then_delegate_to_decomposer(
    dummy_model, svd_config_default, monkeypatch
):
    monkeypatch.setattr(
        "msmodelslim.processor.svd_residual.processor.LayerSVDDecomposer",
        DummyLayerSVDDecomposer,
    )
    processor = SVDResidualProcessor(model=dummy_model, config=svd_config_default)

    request = DummyBatchProcessRequest(name="block_name", module=dummy_model)
    processor.process(request)

    assert isinstance(processor.layer_svd_decomposer, DummyLayerSVDDecomposer)
    assert processor.layer_svd_decomposer.calls
    call_name, call_module = processor.layer_svd_decomposer.calls[0]
    assert call_name == "block_name"
    assert call_module is dummy_model


def test_SVDResidualProcessor_given_request_when_postprocess_then_set_hook_ir_called(
    dummy_model, svd_config_default, monkeypatch
):
    # 监控 set_hook_ir 是否被调用
    monkeypatch.setattr(
        "msmodelslim.processor.svd_residual.processor.LayerSVDDecomposer",
        DummyLayerSVDDecomposer,
    )
    processor = SVDResidualProcessor(model=dummy_model, config=svd_config_default)

    called = {"count": 0}
    original_set_hook_ir = processor.set_hook_ir

    def wrapped_set_hook_ir(block):
        called["count"] += 1
        return original_set_hook_ir(block)

    processor.set_hook_ir = wrapped_set_hook_ir  # type: ignore[assignment]

    request = DummyBatchProcessRequest(name="block_name", module=dummy_model)
    processor.postprocess(request)
    # 至少被调用一次即可
    assert called["count"] >= 1


def test_set_hook_ir_given_linear_with_L1_L2_when_called_then_register_hook(
    dummy_model, svd_config_default, monkeypatch
):
    # 使用真实的 SVDResidualHookIR，但只关心是否注册 hook
    import msmodelslim.ir as qir_module

    original_hook_ir = qir_module.SVDResidualHookIR

    registered = {"created": 0, "registered": 0}

    class FakeHookIR(original_hook_ir):  # type: ignore[misc]
        def __init__(self, L1, L2):
            super().__init__(L1, L2)
            registered["created"] += 1

        def __call__(self, module, input):
            return original_hook_ir.__call__(self, module, input)

        def set_hook_handle(self, handle):
            registered["registered"] += 1
            return super().set_hook_handle(handle)

    monkeypatch.setattr(qir_module, "SVDResidualHookIR", FakeHookIR)
    monkeypatch.setattr(
        "msmodelslim.processor.svd_residual.processor.LayerSVDDecomposer",
        DummyLayerSVDDecomposer,
    )

    processor = SVDResidualProcessor(model=dummy_model, config=svd_config_default)
    processor.set_hook_ir(dummy_model)

    # 有 L1/L2 的线性层至少注册一次 hook
    assert registered["created"] >= 1
    assert registered["registered"] >= 1

    # 确认 linear_with_svd 仍在模块字典中
    assert "linear_with_svd" in dummy_model._modules


def test_set_hook_ir_given_linear_without_L1_L2_when_called_then_skip_registration(
    dummy_model, svd_config_default, monkeypatch
):
    # 针对不带 L1/L2 的线性层，不应创建 HookIR
    import msmodelslim.ir as qir_module

    created = {"count": 0}

    class FakeHookIRNoCreate:
        def __init__(self, L1, L2):
            created["count"] += 1

        def __call__(self, module, input):
            return input

        def set_hook_handle(self, handle):
            pass

    monkeypatch.setattr(qir_module, "SVDResidualHookIR", FakeHookIRNoCreate)
    monkeypatch.setattr(
        "msmodelslim.processor.svd_residual.processor.LayerSVDDecomposer",
        DummyLayerSVDDecomposer,
    )

    # 移除所有线性层上的 L1/L2，保证不会触发 HookIR 创建
    for m in dummy_model.modules():
        if isinstance(m, nn.Linear):
            if hasattr(m, "L1"):
                delattr(m, "L1")
            if hasattr(m, "L2"):
                delattr(m, "L2")

    processor = SVDResidualProcessor(model=dummy_model, config=svd_config_default)
    processor.set_hook_ir(dummy_model)

    # 未创建任何 HookIR，说明 continue 分支被命中
    assert created["count"] == 0


def test_set_hook_ir_given_nested_modules_when_called_then_recurse_into_children(
    dummy_model, svd_config_default, monkeypatch
):
    import msmodelslim.ir as qir_module

    created = {"names": []}

    class FakeHookIRRecord:
        def __init__(self, L1, L2):
            created["names"].append("hook")

        def __call__(self, module, input):
            return input

        def set_hook_handle(self, handle):
            pass

    monkeypatch.setattr(qir_module, "SVDResidualHookIR", FakeHookIRRecord)
    monkeypatch.setattr(
        "msmodelslim.processor.svd_residual.processor.LayerSVDDecomposer",
        DummyLayerSVDDecomposer,
    )

    processor = SVDResidualProcessor(model=dummy_model, config=svd_config_default)
    processor.set_hook_ir(dummy_model)

    # 包含嵌套子模块的 inner_linear 也应被遍历到
    assert len(created["names"]) >= 1
