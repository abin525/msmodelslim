from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from msmodelslim.core.const import DeviceType
from msmodelslim.model.kimi_k2_5 import model_adapter as target
from msmodelslim.model.kimi_k2_5.model_adapter import KimiK25ModelAdapter, default_dtype
from msmodelslim.utils.exception import UnsupportedError


def test_default_dtype_given_dtype_when_context_exit_then_restore_original():
    original = torch.get_default_dtype()
    with default_dtype(torch.bfloat16):
        assert torch.get_default_dtype() == torch.bfloat16
    assert torch.get_default_dtype() == original


def test_get_model_pedigree_given_adapter_when_called_then_return_kimi_k2_5():
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    assert adapter.get_model_pedigree() == "kimi_k2_5"


def test_get_model_type_given_model_type_when_called_then_return_model_type():
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.model_type = "kimi"
    assert adapter.get_model_type() == "kimi"


def test_get_preferred_offload_device_given_adapter_when_called_then_return_meta():
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    assert adapter.get_preferred_offload_device() == "meta"


def test_handle_dataset_given_item_when_missing_image_then_raise_unsupported_error(monkeypatch):
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.model_path = Path(".")
    adapter.trust_remote_code = False
    adapter._collect_inputs_to_device = lambda *args, **kwargs: {}

    class DummyProcessor:
        def __call__(self, messages=None, return_tensors="pt"):
            return {"input_ids": torch.ones((1, 2), dtype=torch.long)}

    monkeypatch.setattr(target.AutoProcessor, "from_pretrained", lambda *args, **kwargs: DummyProcessor())

    with pytest.raises(UnsupportedError):
        adapter.handle_dataset([SimpleNamespace(image=None, text="hi")], DeviceType.CPU)


def test_handle_dataset_given_processor_fails_when_tokenizer_fails_then_raise_unsupported_error(monkeypatch):
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.model_path = Path(".")
    adapter.trust_remote_code = False

    monkeypatch.setattr(target.AutoProcessor, "from_pretrained", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("p")))
    monkeypatch.setattr(target.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("t")))

    with pytest.raises(UnsupportedError):
        adapter.handle_dataset([], DeviceType.CPU)


def test_handle_dataset_given_processor_fails_when_tokenizer_ok_then_raise_multimodal_unsupported(monkeypatch):
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.model_path = Path(".")
    adapter.trust_remote_code = False

    monkeypatch.setattr(target.AutoProcessor, "from_pretrained", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("p")))
    monkeypatch.setattr(target.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())

    with pytest.raises(UnsupportedError):
        adapter.handle_dataset([], DeviceType.CPU)


def test_handle_dataset_given_valid_item_when_called_then_return_processed_data(monkeypatch):
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.model_path = Path(".")
    adapter.trust_remote_code = False

    class DummyProcessor:
        def __call__(self, messages=None, return_tensors="pt"):
            return {
                "input_ids": torch.ones((1, 2), dtype=torch.long),
                "pixel_values": torch.ones((1, 3, 2, 2), dtype=torch.float32),
                "grid_thws": torch.ones((1, 3), dtype=torch.long),
                "attention_mask": torch.ones((1, 2), dtype=torch.long),
            }

    monkeypatch.setattr(target.AutoProcessor, "from_pretrained", lambda *args, **kwargs: DummyProcessor())
    monkeypatch.setattr(target, "get_valid_read_path", lambda p, **kwargs: p)
    adapter._collect_inputs_to_device = lambda inputs, device, keys, defaults: {k: inputs[k] for k in keys if k in inputs}

    out = adapter.handle_dataset([SimpleNamespace(image="a.jpg", text="hello")], DeviceType.CPU)

    assert isinstance(out, list)
    assert len(out) == 1


def test_generate_decoder_layer_given_num_layers_when_called_then_return_all_layers():
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=2))
    adapter._load_decoder_if_not_exist = lambda model, name, idx: f"layer_{idx}"
    assert list(adapter.generate_decoder_layer(object())) == [
        ("language_model.model.layers.0", "layer_0"),
        ("language_model.model.layers.1", "layer_1"),
    ]


def test_enable_kv_cache_given_need_flag_when_called_then_set_use_cache():
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    model = SimpleNamespace(config=SimpleNamespace(use_cache=False))
    adapter.enable_kv_cache(model, True)
    assert model.config.use_cache is True


def test_get_adapter_config_for_subgraph_given_layers_when_called_then_return_configs():
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.config = SimpleNamespace(text_config=SimpleNamespace(
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=4,
        qk_nope_head_dim=128,
        v_head_dim=128,
    ))
    out = adapter.get_adapter_config_for_subgraph()
    assert len(out) == 6


def test_get_ln_fuse_map_given_called_when_return_then_empty():
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    assert adapter.get_ln_fuse_map() == ({}, {})


def test_get_bake_names_given_called_when_return_then_empty():
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    assert adapter.get_bake_names() == ([], [])


def test_get_rotate_map_given_block_size_when_called_then_empty():
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    assert adapter.get_rotate_map(64) == ([], [])


def test_ascendv1_save_postprocess_given_tiktoken_exists_when_called_then_copy_and_chmod(monkeypatch, tmp_path):
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.model_path = str(tmp_path)
    (tmp_path / "tiktoken.model").write_text("x", encoding="utf-8")

    called = {"copy": 0, "chmod": 0}
    monkeypatch.setattr(target, "safe_copy_file", lambda src_path, dest_path: called.__setitem__("copy", 1))
    monkeypatch.setattr(target.os, "chmod", lambda p, m: called.__setitem__("chmod", 1))

    adapter.ascendv1_save_postprocess(nn.Linear(2, 2), str(tmp_path / "save"))
    assert called["copy"] == 1
    assert called["chmod"] == 1


def test_get_weight_map_given_index_json_when_loaded_then_return_weight_map(monkeypatch):
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.model_path = "/tmp/model"
    monkeypatch.setattr(target, "json_safe_load", lambda p: {"weight_map": {"a": "f"}})
    assert adapter._get_weight_map() == {"a": "f"}


def test_get_state_dict_given_named_parameters_when_in_map_then_return_state_dict(monkeypatch):
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.model_path = "/tmp/model"
    adapter._get_weight_map = lambda: {"weight": "a.safetensors", "bias": "a.safetensors"}
    module = nn.Linear(2, 2)

    monkeypatch.setattr(target, "get_valid_read_path", lambda p, **kwargs: p)

    class FakeSafeOpen:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def get_tensor(self, name):
            if name.endswith("weight"):
                return torch.ones((2, 2), dtype=torch.float32)
            return torch.ones(2, dtype=torch.float32)

    monkeypatch.setattr(target, "safe_open", lambda *args, **kwargs: FakeSafeOpen())

    out = adapter._get_state_dict(module)
    assert "weight" in out and "bias" in out


def test_load_decoder_if_not_exist_given_loaded_decoder_when_access_ok_then_return_loaded():
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)

    class L(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = SimpleNamespace(weight=torch.ones(1))

    layer = L()

    class M:
        def get_submodule(self, name):
            return layer

    assert adapter._load_decoder_if_not_exist(M(), "language_model.model.layers.0", 0) is layer


def test_load_decoder_if_not_exist_given_missing_layer_cls_when_called_then_raise_unsupported_error():
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.config = SimpleNamespace(text_config=SimpleNamespace())
    adapter.model_path = "/tmp/model"

    class M:
        def get_submodule(self, name):
            raise AttributeError("missing")

        language_model = SimpleNamespace(model=SimpleNamespace(layers=[]))

    with pytest.raises(UnsupportedError):
        adapter._load_decoder_if_not_exist(M(), "language_model.model.layers.1", 1)


def test_generate_model_forward_given_no_pixel_values_when_called_then_yield_decoder_request():
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.generate_decoder_layer = lambda model: iter([("language_model.model.layers.0", nn.Identity())])

    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(embed_tokens=nn.Embedding(10, 4))),
        vision_tower=SimpleNamespace(patch_embed=SimpleNamespace(proj=SimpleNamespace(weight=torch.ones(1, dtype=torch.float32)))),
    )

    gen = adapter.generate_model_forward(model, {"input_ids": torch.tensor([[1, 2]], dtype=torch.long), "pixel_values": None})
    req = next(gen)
    assert req.name == "language_model.model.layers.0"


def test_generate_model_forward_given_pixel_values_when_with_mm_projector_then_yield_vision_mm_and_decoder(monkeypatch):
    adapter = KimiK25ModelAdapter.__new__(KimiK25ModelAdapter)
    adapter.generate_decoder_layer = lambda model: iter([("language_model.model.layers.0", nn.Identity())])

    class M:
        def __init__(self):
            self.language_model = SimpleNamespace(model=SimpleNamespace(embed_tokens=nn.Embedding(10, 4)))
            self.vision_tower = SimpleNamespace(patch_embed=SimpleNamespace(proj=SimpleNamespace(weight=torch.ones(1, dtype=torch.float32))))
            self.mm_projector = object()

        def _merge_input_ids_with_image_features(self, image_features, inputs_embeds, input_ids, attention_mask, labels):
            return inputs_embeds, attention_mask, None, torch.arange(input_ids.shape[1]).unsqueeze(0)

    monkeypatch.setattr(target, "_prepare_4d_causal_attention_mask", lambda *args, **kwargs: torch.ones((1, 1, 2, 2)))

    sample = {
        "input_ids": torch.tensor([[1, 2]], dtype=torch.long),
        "attention_mask": torch.ones((1, 2), dtype=torch.long),
        "pixel_values": torch.ones((1, 3, 2, 2), dtype=torch.float32),
        "grid_thws": torch.ones((1, 3), dtype=torch.long),
    }

    gen = adapter.generate_model_forward(M(), sample)
    r1 = next(gen)
    assert r1.name == "vision_tower"
    r2 = gen.send([torch.ones((1, 2, 4), dtype=torch.float32)])
    assert r2.name == "mm_projector"
    r3 = gen.send([torch.ones((1, 2, 4), dtype=torch.float32)])
    assert r3.name == "language_model.model.layers.0"
