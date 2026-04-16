import pytest
import torch
from torch import nn

from msmodelslim.model.kimi_k2_5 import convert_int4_to_bf16 as target
from msmodelslim.utils.exception import SchemaValidateError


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
    with pytest.raises(SchemaValidateError):
        target._unpack_from_int32_torch(torch.tensor([[1]], dtype=torch.int64), 4, torch.Size([1, 8]), 1)


def test_unpack_from_int32_torch_given_num_bits_when_gt8_then_raise_value_error():
    with pytest.raises(SchemaValidateError):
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
    with pytest.raises(SchemaValidateError):
        target.weight_dequant(torch.ones((2, 5), dtype=torch.int8), torch.ones((2, 2), dtype=torch.float32))


def test_weight_dequant_given_rows_when_mismatch_then_raise_value_error():
    with pytest.raises(SchemaValidateError):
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


def test_auto_convert_module_int4_to_bf16_given_partial_map_when_convert_then_only_pass_existing_submodules(monkeypatch):
    captured = {}

    def fake_convert(name, module, model_path, weight_map):
        captured["name"] = name
        captured["module"] = module
        captured["model_path"] = model_path
        captured["weight_map"] = weight_map

    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    monkeypatch.setattr(target, "get_int4_weight_map", lambda _: {"m.0": "f0", "m.9": "f9"})
    monkeypatch.setattr(target, "convert_module_int4_to_bf16", fake_convert)

    target.auto_convert_module_int4_to_bf16("m", model, "/tmp/model")

    assert captured["name"] == "m"
    assert captured["module"] is model
    assert captured["model_path"] == "/tmp/model"
    assert captured["weight_map"] == {"m.0": "f0"}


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
    with pytest.raises(SchemaValidateError):
        target._unpack_from_int32_numpy(torch.tensor([[1]], dtype=torch.int64), 4, torch.Size([1, 8]), 1)


def test_unpack_from_int32_numpy_given_bits_gt8_when_called_then_raise_value_error():
    if target.np is None:
        pytest.skip("numpy unavailable")
    with pytest.raises(SchemaValidateError):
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


def test_replace_compressed_linear_with_bf16_given_loaded_weight_bias_when_forward_then_matches_reference(monkeypatch):
    class CompressedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features = 3
            self.out_features = 2
            self.bias = torch.zeros(2, dtype=torch.float32)

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.sub = CompressedLinear()

    weight = torch.tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 4.0]], dtype=torch.float32)
    bias = torch.tensor([0.25, -0.5], dtype=torch.float32)

    def fake_load(_model_path, full_name):
        if full_name.endswith(".weight"):
            return weight
        if full_name.endswith(".bias"):
            return bias
        return None

    monkeypatch.setattr(target, "load_tensor_by_full_name", fake_load)

    root = Root()
    out = target.replace_compressed_linear_with_bf16(root, "root", "/tmp/model")

    assert isinstance(out.sub, nn.Linear)
    x = torch.tensor([[0.1, -0.2, 0.3], [1.0, 0.0, -1.0]], dtype=torch.float32)
    y = out.sub(x.to(torch.bfloat16)).to(torch.float32)
    expected = x @ weight.t() + bias
    assert torch.allclose(y, expected, rtol=2e-2, atol=2e-2)


def test_convert_module_int4_to_bf16_given_two_submodules_same_file_when_called_then_outputs_match_expected(monkeypatch):
    class CompressedLinear(nn.Module):
        def __init__(self, in_features, out_features, with_bias):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.bias = torch.tensor([0.25, -0.75], dtype=torch.float32) if with_bias else None

    class Plain(nn.Module):
        def __init__(self, in_features, out_features):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros((out_features, in_features), dtype=torch.float32))

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = CompressedLinear(4, 2, with_bias=True)
            self.b = Plain(4, 2)

    root = Root()
    state = {
        "root.a.weight_packed": torch.tensor([[7], [7]], dtype=torch.int16),
        "root.a.weight_scale": torch.ones((2, 1), dtype=torch.float32),
        "root.a.weight_shape": torch.tensor([2, 4]),
        "root.b.weight_packed": torch.tensor([[1], [1]], dtype=torch.int32),
        "root.b.weight_scale": torch.ones((2, 1), dtype=torch.float32),
        "root.b.weight_shape": torch.tensor([2, 4]),
    }

    call_count = {"loader": 0, "unpack": 0}

    def fake_loader(*_args, **_kwargs):
        call_count["loader"] += 1
        return state

    def fake_unpack(packed, num_bits, shape, packed_dim):
        call_count["unpack"] += 1
        assert num_bits == 4
        assert packed_dim == 1
        assert packed.dtype is torch.int32
        rows, cols = int(shape[0]), int(shape[1])
        if rows == 2 and cols == 4 and packed[0, 0].item() == 7:
            return torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=torch.int8)
        return torch.tensor([[2, 0, -2, 1], [1, -1, 0, 2]], dtype=torch.int8)

    def fake_dequant(weight_int8, scale):
        return weight_int8.to(torch.float32) * scale.repeat_interleave(weight_int8.shape[1], dim=1)

    monkeypatch.setattr(target, "_load_int4_file_state_dict", fake_loader)
    monkeypatch.setattr(target, "unpack_from_int32", fake_unpack)
    monkeypatch.setattr(target, "weight_dequant", fake_dequant)

    target.convert_module_int4_to_bf16("root", root, "/tmp/model", {"root.a": "f0", "root.b": "f0"})

    assert call_count["loader"] == 1
    assert call_count["unpack"] == 2
    assert isinstance(root.a, nn.Linear)

    x = torch.tensor([[1.0, -1.0, 0.5, 2.0]], dtype=torch.float32)
    a_weight = torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]], dtype=torch.float32)
    a_bias = torch.tensor([0.25, -0.75], dtype=torch.float32)
    y_a = root.a(x).to(torch.float32)
    expected_a = x @ a_weight.t() + a_bias
    assert torch.allclose(y_a, expected_a, rtol=1e-4, atol=1e-4)

    expected_b = torch.tensor([[2.0, 0.0, -2.0, 1.0], [1.0, -1.0, 0.0, 2.0]], dtype=torch.float32)
    assert torch.allclose(root.b.weight.detach(), expected_b, rtol=1e-6, atol=1e-6)
