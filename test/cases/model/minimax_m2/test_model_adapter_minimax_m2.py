import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from torch import nn
from msmodelslim.core.const import DeviceType
from msmodelslim.model.minimax_m2 import model_adapter as target
from msmodelslim.model.minimax_m2.model_adapter import (
    MiniMaxM2ModelAdapter,
    _weight_dequant_block,
)

sys.modules.setdefault("pygtrie", MagicMock())


def _adapter(**kwargs):
    adapter = MiniMaxM2ModelAdapter.__new__(MiniMaxM2ModelAdapter)
    for key, value in kwargs.items():
        setattr(adapter, key, value)
    return adapter


class MiniMaxM2SparseMoeBlock(nn.Module):
    def __init__(self, gate_dtype=torch.bfloat16, bias_dtype=torch.bfloat16):
        super().__init__()
        self.gate = nn.Linear(4, 2, bias=False, dtype=gate_dtype)
        self.register_buffer(
            "e_score_correction_bias",
            torch.ones(2, dtype=bias_dtype),
        )


class _ModelBody(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity()])


class _ForwardModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _ModelBody()


def test_should_return_expected_values_when_basic_getters_called_given_adapter_fields():
    # given
    adapter = _adapter(model_type="MiniMax-M2")

    # when
    pedigree = adapter.get_model_pedigree()
    model_type = adapter.get_model_type()

    # then
    assert pedigree == "minimax_m2"
    assert model_type == "MiniMax-M2"


def test_should_delegate_to_tokenizer_helper_when_handle_dataset_called_given_dataset_and_device():
    # given
    adapter = _adapter()
    adapter._get_tokenized_data = lambda dataset, device, padding=False: [
        dataset,
        device,
        padding,
    ]

    # when
    out = adapter.handle_dataset("sample", device=DeviceType.CPU)

    # then
    assert out == ["sample", DeviceType.CPU, False]


def test_should_build_expected_layer_and_expert_mappings_when_get_adapter_config_for_subgraph_called_given_config():
    # given
    adapter = _adapter(config=SimpleNamespace(num_hidden_layers=2, num_local_experts=3))

    # when
    out = adapter.get_adapter_config_for_subgraph()

    # then
    norm_linear = [cfg for cfg in out if cfg.subgraph_type == "norm-linear"]
    ov = [cfg for cfg in out if cfg.subgraph_type == "ov"]
    up_down = [cfg for cfg in out if cfg.subgraph_type == "up-down"]

    assert len(out) == 10
    assert len(norm_linear) == 2
    assert len(ov) == 2
    assert len(up_down) == 6
    assert norm_linear[0].mapping.source == "model.layers.0.input_layernorm"
    assert norm_linear[0].mapping.targets == [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
    ]
    assert ov[0].mapping.source == "model.layers.0.self_attn.v_proj"
    assert ov[0].mapping.targets == ["model.layers.0.self_attn.o_proj"]
    assert ov[0].extra_config["group_method"] == "max"
    assert up_down[0].mapping.source == "model.layers.0.block_sparse_moe.experts.0.w3"
    assert up_down[0].mapping.targets == [
        "model.layers.0.block_sparse_moe.experts.0.w2"
    ]


def test_should_build_pre_run_and_layer_rotations_when_get_rotate_map_called_given_block_size(
    monkeypatch,
):
    # given
    calls = []

    def fake_rotate_command(size, block_size, mode):
        calls.append((size, block_size, mode))
        return f"rot-{size}-{block_size}"

    monkeypatch.setattr(
        target.QuaRotInterface,
        "get_rotate_command",
        staticmethod(fake_rotate_command),
    )

    adapter = _adapter(
        config=SimpleNamespace(
            hidden_size=16,
            head_dim=4,
            num_hidden_layers=2,
            num_local_experts=2,
        )
    )

    # when
    pre_run, rotate_pairs = adapter.get_rotate_map(block_size=8)

    # then
    assert len(calls) == 2
    assert len(pre_run) == 1
    assert len(rotate_pairs) == 2
    assert pre_run[0].right_rot["model.embed_tokens"] == "rot-16-8"
    assert rotate_pairs[0].right_rot["lm_head"] == "rot-16-8"
    assert (
        rotate_pairs[0].right_rot["model.layers.0.block_sparse_moe.experts.1.w3"]
        == "rot-16-8"
    )
    assert (
        rotate_pairs[0].left_rot["model.layers.1.block_sparse_moe.experts.1.w2"]
        == "rot-16-8"
    )
    assert rotate_pairs[1].left_rot["model.layers.0.self_attn.v_proj"] == "rot-4-8"
    assert rotate_pairs[1].right_rot["model.layers.1.self_attn.o_proj"] == "rot-4-8"


def test_should_register_hook_with_use_cache_when_enable_kv_cache_called_given_forward_model():
    # given
    model = _ForwardModel()
    adapter = _adapter()

    # when
    adapter.enable_kv_cache(model, True)

    # then
    _, kwargs = model.model._forward_pre_hooks[
        next(iter(model.model._forward_pre_hooks))
    ](model.model, (), {})
    assert kwargs["use_cache"] is True


def test_should_keep_router_pieces_in_fp32_and_promote_bias_when_ascendv1_save_module_preprocess_called_given_moe_block():
    # given
    adapter = _adapter()
    moe = MiniMaxM2SparseMoeBlock()

    # when
    prefix, processed = adapter.ascendv1_save_module_preprocess(
        "model.layers.0.block_sparse_moe", moe, nn.Identity()
    )

    # then
    assert prefix == "model.layers.0.block_sparse_moe"
    assert processed.gate.weight.dtype == torch.float32
    assert isinstance(processed.e_score_correction_bias, nn.Parameter)
    assert processed.e_score_correction_bias.dtype == torch.float32


def test_should_expand_scale_by_block_when_weight_dequant_block_called_given_weight_and_scale():
    # given
    weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    scale = torch.tensor([[2.0]], dtype=torch.float32)

    # when
    out = _weight_dequant_block(weight, scale, block_size=2)

    # then
    assert out.dtype == torch.bfloat16
    assert torch.equal(
        out, torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.bfloat16)
    )
