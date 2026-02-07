from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from msmodelslim.processor.svd_residual.svd_decomposer import LayerSVDDecomposer
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.exception import SchemaValidateError


def _build_simple_config(rank_value=None):
    if rank_value is None:
        return SimpleNamespace()
    return SimpleNamespace(rank=rank_value)


def _build_configset_from_names(*names):
    cfg_list = list(names)
    return ConfigSet(cfg_list=cfg_list)


def test__validate_config_given_no_rank_when_init_then_raise_schema_validate_error():
    config = _build_simple_config()
    include = _build_configset_from_names()
    exclude = _build_configset_from_names()
    with pytest.raises(SchemaValidateError) as exc_info:
        LayerSVDDecomposer(config, include, exclude)
    assert "rank" in str(exc_info.value)


def test__validate_config_given_non_int_rank_when_init_then_raise_schema_validate_error():
    config = SimpleNamespace(rank="not_int")
    include = _build_configset_from_names()
    exclude = _build_configset_from_names()
    with pytest.raises(SchemaValidateError) as exc_info:
        LayerSVDDecomposer(config, include, exclude)
    assert "must be an integer" in str(exc_info.value)


def test__validate_config_given_negative_rank_when_init_then_raise_schema_validate_error():
    config = _build_simple_config(rank_value=-1)
    include = _build_configset_from_names()
    exclude = _build_configset_from_names()
    with pytest.raises(SchemaValidateError) as exc_info:
        LayerSVDDecomposer(config, include, exclude)
    assert "must be positive" in str(exc_info.value)


def test__validate_config_given_zero_rank_when_init_then_raise_schema_validate_error():
    config = _build_simple_config(rank_value=0)
    include = _build_configset_from_names()
    exclude = _build_configset_from_names()
    with pytest.raises(SchemaValidateError) as exc_info:
        LayerSVDDecomposer(config, include, exclude)
    assert "must be positive" in str(exc_info.value)


def test___init___given_valid_rank_when_create_instance_then_store_config_and_sets():
    rank = 2
    config = _build_simple_config(rank_value=rank)
    include = _build_configset_from_names("root.linear")
    exclude = _build_configset_from_names()
    decomposer = LayerSVDDecomposer(config, include, exclude)
    assert decomposer.config.rank == rank
    assert decomposer.include is not None
    assert decomposer.exclude is not None
    assert "root.linear" in decomposer.include


def test_decompose_given_no_linear_included_when_run_then_no_L1_L2_and_weight_unchanged():
    class DummyModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 3, bias=False)

    module = DummyModule()
    original_weight = module.linear.weight.detach().clone()
    config = _build_simple_config(rank_value=1)
    include = _build_configset_from_names()
    exclude = _build_configset_from_names()
    decomposer = LayerSVDDecomposer(config, include, exclude)

    decomposer.decompose(prefix="root", module=module)

    assert not hasattr(module.linear, "L1")
    assert not hasattr(module.linear, "L2")
    assert torch.allclose(module.linear.weight, original_weight)


def test_decompose_given_linear_included_and_not_excluded_when_run_then_L1_L2_added_and_residual_updated():
    class DummyModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(5, 4, bias=False)

    module = DummyModule()
    original_weight = module.linear.weight.detach().clone()
    rank = 2
    config = _build_simple_config(rank_value=rank)
    include = _build_configset_from_names("root.linear")
    exclude = _build_configset_from_names()
    decomposer = LayerSVDDecomposer(config, include, exclude)

    decomposer.decompose(prefix="root", module=module)

    assert hasattr(module.linear, "L1")
    assert hasattr(module.linear, "L2")
    assert module.linear.L1.shape[0] == module.linear.weight.shape[0]
    assert module.linear.L1.shape[1] == rank
    assert module.linear.L2.shape[0] == rank
    assert module.linear.L2.shape[1] == module.linear.weight.shape[1]
    assert not torch.allclose(module.linear.weight, original_weight)
    assert module.linear.L1.requires_grad is False
    assert module.linear.L2.requires_grad is False


def test_decompose_given_linear_included_but_excluded_when_run_then_L1_L2_not_added_and_weight_unchanged():
    class DummyModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(3, 3, bias=False)

    module = DummyModule()
    original_weight = module.linear.weight.detach().clone()
    config = _build_simple_config(rank_value=1)
    include = _build_configset_from_names("root.linear")
    exclude = _build_configset_from_names("root.linear")
    decomposer = LayerSVDDecomposer(config, include, exclude)

    decomposer.decompose(prefix="root", module=module)

    assert not hasattr(module.linear, "L1")
    assert not hasattr(module.linear, "L2")
    assert torch.allclose(module.linear.weight, original_weight)


def test_decompose_given_rank_smaller_than_dimensions_when_run_then_residual_plus_L1L2_equal_original():
    torch.manual_seed(42)

    class DummyModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(6, 4, bias=False)

    module = DummyModule()
    original_weight = module.linear.weight.detach().clone()
    rank = 2
    config = _build_simple_config(rank_value=rank)
    include = _build_configset_from_names("root.linear")
    exclude = _build_configset_from_names()
    decomposer = LayerSVDDecomposer(config, include, exclude)

    decomposer.decompose(prefix="root", module=module)

    L1 = module.linear.L1
    L2 = module.linear.L2
    recon = L1 @ L2
    residual = module.linear.weight
    assert torch.allclose(recon + residual, original_weight, atol=1e-5, rtol=1e-4)


def test_decompose_given_second_call_when_L1_L2_already_exist_then_parameters_are_updated_not_recreated():
    class DummyModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4, bias=False)

    module = DummyModule()
    config = _build_simple_config(rank_value=2)
    include = _build_configset_from_names("root.linear")
    exclude = _build_configset_from_names()
    decomposer = LayerSVDDecomposer(config, include, exclude)

    decomposer.decompose(prefix="root", module=module)
    first_L1 = module.linear.L1
    first_L2 = module.linear.L2

    torch.manual_seed(123)
    with torch.no_grad():
        module.linear.weight.copy_(torch.randn_like(module.linear.weight))

    decomposer.decompose(prefix="root", module=module)
    second_L1 = module.linear.L1
    second_L2 = module.linear.L2

    # 只校验“参数对象被复用”，不强行要求数值发生变化
    assert first_L1 is second_L1
    assert first_L2 is second_L2


def test_decompose_given_bfloat16_weight_when_run_then_dtype_and_device_preserved_and_L1_L2_match():
    device = torch.device("cpu")

    class DummyModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(5, 5, bias=False).to(device=device, dtype=torch.bfloat16)

    module = DummyModule()
    original_weight = module.linear.weight.detach().clone()
    config = _build_simple_config(rank_value=2)
    include = _build_configset_from_names("root.linear")
    exclude = _build_configset_from_names()
    decomposer = LayerSVDDecomposer(config, include, exclude)

    decomposer.decompose(prefix="root", module=module)

    assert module.linear.weight.dtype == original_weight.dtype
    assert module.linear.weight.device == original_weight.device
    assert module.linear.L1.dtype == original_weight.dtype
    assert module.linear.L2.dtype == original_weight.dtype
    assert module.linear.L1.device == original_weight.device
    assert module.linear.L2.device == original_weight.device
