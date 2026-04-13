import pytest
import torch
from torch import nn

from msmodelslim.model.kimi_k2_5 import convert_int4_to_bf16 as target


@pytest.fixture(autouse=True)
def test_cleanup_given_cache_when_each_case_then_clear():
    target.get_full_weight_map.cache_clear()
    target.get_int4_weight_map.cache_clear()
    target._load_int4_file_state_dict.cache_clear()
    yield


def test_get_full_weight_map_given_model_path_when_json_loaded_then_return_weight_map(monkeypatch, tmp_path):
    monkeypatch.setattr(target, "json_safe_load", lambda p: {"weight_map": {"a.weight": "f.safetensors"}})
    assert target.get_full_weight_map(str(tmp_path)) == {"a.weight": "f.safetensors"}


def test_load_tensor_by_full_name_given_name_when_missing_then_return_none(monkeypatch):
    monkeypatch.setattr(target, "get_full_weight_map", lambda _: {})
    assert target.load_tensor_by_full_name("/tmp/m", "x.weight") is None


def test_load_tensor_by_full_name_given_name_when_exists_then_return_tensor(monkeypatch):
    monkeypatch.setattr(target, "get_full_weight_map", lambda _: {"x.weight": "a.safetensors"})
    monkeypatch.setattr(target, "get_valid_read_path", lambda p, **kwargs: p)
    monkeypatch.setattr(target, "load_file", lambda p, device="cpu": {"x.weight": torch.tensor([1])})
    out = target.load_tensor_by_full_name("/tmp/m", "x.weight")
    assert torch.equal(out, torch.tensor([1]))


def test_unpack_from_int32_torch_given_dtype_when_not_int32_then_raise_value_error():
    with pytest.raises(ValueError):
        target._unpack_from_int32_torch(torch.tensor([[1]], dtype=torch.int64), 4, torch.Size([1, 8]), 1)


def test_unpack_from_int32_torch_given_num_bits_when_gt8_then_raise_value_error():
    with pytest.raises(ValueError):
        target._unpack_from_int32_torch(torch.tensor([[1]], dtype=torch.int32), 16, torch.Size([1, 8]), 1)


def test_unpack_from_int32_torch_given_packed_dim_when_one_then_success():
    out = target._unpack_from_int32_torch(torch.tensor([[0x76543210]], dtype=torch.int32), 4, torch.Size([1, 8]), 1)
    assert out.shape == (1, 8)
    assert out.dtype == torch.int8


def test_unpack_from_int32_torch_given_packed_dim_when_zero_then_success():
    out = target._unpack_from_int32_torch(torch.tensor([[0x76543210]], dtype=torch.int32), 4, torch.Size([8, 1]), 0)
    assert out.shape == (8, 1)


def test_unpack_from_int32_numpy_given_np_none_when_called_then_fallback(monkeypatch):
    monkeypatch.setattr(target, "np", None)
    out = target._unpack_from_int32_numpy(torch.tensor([[0x76543210]], dtype=torch.int32), 4, torch.Size([1, 8]), 1)
    assert out.shape == (1, 8)


def test_unpack_from_int32_given_input_when_called_then_delegate_numpy(monkeypatch):
    called = {"ok": False}

    def fake(*_args, **_kwargs):
        called["ok"] = True
        return torch.zeros((1, 1), dtype=torch.int8)

    monkeypatch.setattr(target, "_unpack_from_int32_numpy", fake)
    out = target.unpack_from_int32(torch.tensor([[1]], dtype=torch.int32), 4, torch.Size([1, 1]), 1)
    assert called["ok"]
    assert out.dtype == torch.int8


def test_weight_dequant_given_n_when_not_divisible_then_raise_value_error():
    with pytest.raises(ValueError):
        target.weight_dequant(torch.ones((2, 5), dtype=torch.int8), torch.ones((2, 2), dtype=torch.float32))


def test_weight_dequant_given_rows_when_mismatch_then_raise_value_error():
    with pytest.raises(ValueError):
        target.weight_dequant(torch.ones((2, 4), dtype=torch.int8), torch.ones((3, 2), dtype=torch.float32))


def test_weight_dequant_given_valid_inputs_when_called_then_return_tensor():
    out = target.weight_dequant(torch.tensor([[1, 2, 3, 4]], dtype=torch.int8), torch.tensor([[1.0, 2.0]], dtype=torch.float32))
    assert out.shape == (1, 4)


def test_get_int4_weight_map_given_weight_map_when_called_then_filter(monkeypatch, tmp_path):
    monkeypatch.setattr(target, "json_safe_load", lambda p: {"weight_map": {"a.weight_packed": "f1", "b": "f2"}})
    assert target.get_int4_weight_map(str(tmp_path)) == {"a": "f1"}


def test_load_int4_file_state_dict_given_model_path_when_called_then_return_state(monkeypatch):
    monkeypatch.setattr(target, "get_valid_read_path", lambda p, *args, **kwargs: p)
    monkeypatch.setattr(target, "load_file", lambda p, device="cpu": {"ok": torch.tensor(1)})
    out = target._load_int4_file_state_dict("/tmp/model", "x.safetensors")
    assert "ok" in out


def test_set_submodule_given_root_name_when_empty_relative_then_raise_value_error():
    with pytest.raises(ValueError):
        target._set_submodule(nn.Linear(2, 2), "root", nn.Linear(2, 2), root_name="root")


def test_set_submodule_given_child_when_called_then_replaced():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.child = nn.Linear(2, 2)

    m = M()
    new_layer = nn.Linear(2, 2)
    target._set_submodule(m, "child", new_layer)
    assert m.child is new_layer


def test_replace_compressed_linear_with_bf16_given_root_compressed_when_loaded_then_return_linear(monkeypatch):
    class CompressedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features = 2
            self.out_features = 2
            self.weight = torch.zeros((2, 2), dtype=torch.float32)
            self.bias = torch.zeros(2, dtype=torch.float32)

    monkeypatch.setattr(target, "load_tensor_by_full_name", lambda p, n: torch.ones((2, 2), dtype=torch.float32) if n.endswith(".weight") else torch.ones(2, dtype=torch.float32))
    out = target.replace_compressed_linear_with_bf16(CompressedLinear(), "root", "/tmp/model")
    assert isinstance(out, nn.Linear)
    assert out.weight.dtype == torch.bfloat16


def test_auto_convert_module_int4_to_bf16_given_empty_weight_map_when_called_then_skip(monkeypatch):
    called = {"ok": False}
    monkeypatch.setattr(target, "get_int4_weight_map", lambda _: {})
    monkeypatch.setattr(target, "convert_module_int4_to_bf16", lambda *args, **kwargs: called.__setitem__("ok", True))
    target.auto_convert_module_int4_to_bf16("m", nn.Linear(2, 2), "/tmp/model")
    assert called["ok"] is False


def test_auto_convert_module_int4_to_bf16_given_key_error_when_convert_then_log(monkeypatch):
    class L:
        def __init__(self):
            self.w = []

        def warning(self, msg):
            self.w.append(msg)

    logger = L()
    monkeypatch.setattr(target, "get_int4_weight_map", lambda _: {"m.0": "f"})
    monkeypatch.setattr(target, "convert_module_int4_to_bf16", lambda *args, **kwargs: (_ for _ in ()).throw(KeyError("x")))
    monkeypatch.setattr(target, "get_logger", lambda: logger)
    target.auto_convert_module_int4_to_bf16("m", nn.Sequential(nn.Linear(2, 2)), "/tmp/model")
    assert len(logger.w) == 2


def test_convert_module_int4_to_bf16_given_compressed_linear_when_called_then_replace(monkeypatch):
    class CompressedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features = 8
            self.out_features = 2
            self.bias = torch.zeros(2)

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.sub = CompressedLinear()

    root = Root()
    monkeypatch.setattr(target, "_load_int4_file_state_dict", lambda *args, **kwargs: {
        "root.sub.weight_packed": torch.zeros((2, 1), dtype=torch.int32),
        "root.sub.weight_scale": torch.ones((2, 1), dtype=torch.float32),
        "root.sub.weight_shape": torch.tensor([2, 8]),
    })
    monkeypatch.setattr(target, "unpack_from_int32", lambda *args, **kwargs: torch.ones((2, 8), dtype=torch.int8))
    monkeypatch.setattr(target, "weight_dequant", lambda *args, **kwargs: torch.ones((2, 8), dtype=torch.float32))
    target.convert_module_int4_to_bf16("root", root, "/tmp/model", {"root.sub": "f"})
    assert isinstance(root.sub, nn.Linear)


def test_convert_module_int4_to_bf16_given_regular_module_when_called_then_assign_weight(monkeypatch):
    class R(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros((2, 8), dtype=torch.float32))

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.sub = R()

    root = Root()
    monkeypatch.setattr(target, "_load_int4_file_state_dict", lambda *args, **kwargs: {
        "root.sub.weight_packed": torch.zeros((2, 1), dtype=torch.int32),
        "root.sub.weight_scale": torch.ones((2, 1), dtype=torch.float32),
        "root.sub.weight_shape": torch.tensor([2, 8]),
    })
    monkeypatch.setattr(target, "unpack_from_int32", lambda *args, **kwargs: torch.ones((2, 8), dtype=torch.int8))
    monkeypatch.setattr(target, "weight_dequant", lambda *args, **kwargs: torch.full((2, 8), 3.0, dtype=torch.float32))
    target.convert_module_int4_to_bf16("root", root, "/tmp/model", {"root.sub": "f"})
    assert torch.allclose(root.sub.weight, torch.full((2, 8), 3.0))


def test_convert_module_int4_to_bf16_given_loader_has_cache_clear_when_done_then_call_cache_clear(monkeypatch):
    class R(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros((2, 8), dtype=torch.float32))

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.sub = R()

    class Loader:
        def __init__(self):
            self.cache_cleared = False

        def __call__(self, *args, **kwargs):
            return {
                "root.sub.weight_packed": torch.zeros((2, 1), dtype=torch.int32),
                "root.sub.weight_scale": torch.ones((2, 1), dtype=torch.float32),
                "root.sub.weight_shape": torch.tensor([2, 8]),
            }

        def cache_clear(self):
            self.cache_cleared = True

    root = Root()
    loader = Loader()
    monkeypatch.setattr(target, "_load_int4_file_state_dict", loader)
    monkeypatch.setattr(target, "unpack_from_int32", lambda *args, **kwargs: torch.ones((2, 8), dtype=torch.int8))
    monkeypatch.setattr(target, "weight_dequant", lambda *args, **kwargs: torch.ones((2, 8), dtype=torch.float32))

    target.convert_module_int4_to_bf16("root", root, "/tmp/model", {"root.sub": "f"})

    assert loader.cache_cleared is True


def test_unpack_from_int32_numpy_given_bad_dtype_when_called_then_raise_value_error():
    if target.np is None:
        pytest.skip("numpy unavailable")
    with pytest.raises(ValueError):
        target._unpack_from_int32_numpy(torch.tensor([[1]], dtype=torch.int64), 4, torch.Size([1, 8]), 1)


def test_unpack_from_int32_numpy_given_bits_gt8_when_called_then_raise_value_error():
    if target.np is None:
        pytest.skip("numpy unavailable")
    with pytest.raises(ValueError):
        target._unpack_from_int32_numpy(torch.tensor([[1]], dtype=torch.int32), 16, torch.Size([1, 8]), 1)


def test_unpack_from_int32_numpy_given_packed_dim_zero_when_called_then_return_expected_shape():
    if target.np is None:
        pytest.skip("numpy unavailable")
    out = target._unpack_from_int32_numpy(torch.tensor([[0x76543210]], dtype=torch.int32), 4, torch.Size([8, 1]), 0)
    assert out.shape == (8, 1)


def test_replace_compressed_linear_with_bf16_given_root_weight_shape_mismatch_when_called_then_return_original(monkeypatch):
    class CompressedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features = 2
            self.out_features = 2
            self.weight = torch.zeros((1, 2), dtype=torch.float32)
            self.bias = None

    root = CompressedLinear()
    monkeypatch.setattr(target, "load_tensor_by_full_name", lambda *args, **kwargs: None)
    out = target.replace_compressed_linear_with_bf16(root, "root", "/tmp/model")
    assert out is root


def test_replace_compressed_linear_with_bf16_given_packed_weight_when_called_then_convert_success(monkeypatch):
    class CompressedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features = 8
            self.out_features = 2
            self.weight_packed = torch.zeros((2, 1), dtype=torch.int32)
            self.weight_scale = torch.ones((2, 1), dtype=torch.float32)
            self.weight_shape = torch.tensor([2, 8])
            self.bias = None

    monkeypatch.setattr(target, "load_tensor_by_full_name", lambda *args, **kwargs: None)
    monkeypatch.setattr(target, "unpack_from_int32", lambda *args, **kwargs: torch.ones((2, 8), dtype=torch.int8))
    monkeypatch.setattr(target, "weight_dequant", lambda *args, **kwargs: torch.ones((2, 8), dtype=torch.float32))

    out = target.replace_compressed_linear_with_bf16(CompressedLinear(), "root", "/tmp/model")
    assert isinstance(out, nn.Linear)
    assert out.bias is None


def test_replace_compressed_linear_with_bf16_given_child_not_convertible_when_called_then_keep_original(monkeypatch):
    class CompressedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features = 2
            self.out_features = 2
            self.weight = torch.zeros((1, 2), dtype=torch.float32)
            self.bias = None

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.sub = CompressedLinear()

    monkeypatch.setattr(target, "load_tensor_by_full_name", lambda *args, **kwargs: None)
    root = Root()
    before = root.sub
    out = target.replace_compressed_linear_with_bf16(root, "root", "/tmp/model")
    assert out.sub is before
