#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
MiMo-V2-Flash 模型适配器
适用于 Xiaomi MiMo-V2-Flash 模型

模型特点：
1. Hybrid Attention: 通过 hybrid_layer_pattern 交替 Full Attention 和 Sliding Window Attention
2. MoE 混合: 48层中44层使用 MoE (256 experts, 8 per token)，4层使用标准 MLP
3. 非对称 Head Dim: Q/K=192, V=128
4. 两套 RoPE: 普通 RoPE 和 SWA RoPE
"""

import os
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache, wraps
from importlib import import_module
from typing import List, Any, Generator, Dict, Tuple, Optional, Callable
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
    transformers_generated_forward_func
)
from msmodelslim.model.common.transformers import TransformersModel
from msmodelslim.model.interface_hub import (
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    FA3QuantAdapterInterface,
    FA3QuantPlaceHolder,
)
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import get_valid_read_path, json_safe_load


@contextmanager
def default_dtype(dtype: torch.dtype):
    original = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(original)


@logger_setter()
class MiMoV2FlashAdapter(TransformersModel,
                         ModelInfoInterface,
                         ModelSlimPipelineInterfaceV1,
                         FA3QuantAdapterInterface):

    # ==================== ModelInfoInterface ====================
    def get_model_pedigree(self) -> str:
        return "MiMo-V2-Flash"

    def get_model_type(self) -> str:
        return self.model_type

    # ==================== ModelSlimPipelineInterfaceV1 ====================
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_tokenized_data(dataset, device)

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """
        逐层加载初始化（MiMo-V2-Flash）：
        1) 临时将层数改为 1
        2) 初始化模型骨架 + 首层
        3) 恢复原始层数，其余层在 generate_decoder_layer 按需加载
        """
        _ = device
        if not hasattr(self.config, "num_hidden_layers"):
            raise InvalidModelError(
                "MiMo-V2-Flash config 缺少 num_hidden_layers。",
                action="请按目标模型实际 config 字段改写 init_model。",
            )

        origin_layers = self.config.num_hidden_layers
        self.config.num_hidden_layers = 1
        self.config.use_cache = False
        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)

        model = self._create_model_instance().eval()

        self.config.num_hidden_layers = origin_layers
        state_dict = self._get_state_dict(model)
        model.load_state_dict(state_dict, strict=False)
        get_logger().info("MiMo-V2-Flash 初始化完成：首层已加载，其余层按需加载。")
        return model

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        yield from generated_decoder_layer_visit_func(
            model,
            transformer_blocks=self.generate_decoder_layer(model),
        )

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        yield from transformers_generated_forward_func(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        return self._enable_kv_cache(model, need_kv_cache)

    # ==================== Layer-wise Helpers ====================
    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
        num_layers = self.config.num_hidden_layers
        for idx in range(num_layers):
            name = f"{self._decoder_layer_prefix()}.{idx}"
            layer = self._load_decoder_if_not_exist(model, name, idx)
            yield name, layer

    def _decoder_layer_prefix(self) -> str:
        """
        MiMo-V2-Flash decoder 层路径
        """
        return "model.layers"

    def _get_decoder_module_list(self, model: nn.Module) -> nn.ModuleList:
        path = self._decoder_layer_prefix()
        module_list = model.get_submodule(path)
        if not isinstance(module_list, nn.ModuleList):
            raise InvalidModelError(
                f"decoder 路径不是 ModuleList: {path}",
                action="请检查 _decoder_layer_prefix() 返回值是否正确。",
            )
        return module_list

    @lru_cache(maxsize=1)
    def _get_weight_map(self) -> Dict[str, str]:
        index_path = os.path.join(self.model_path, "model.safetensors.index.json")
        index_data = json_safe_load(index_path)
        return index_data["weight_map"]

    def _get_state_dict(self, module: nn.Module, prefix: str = "") -> Dict[str, torch.Tensor]:
        weight_map = self._get_weight_map()
        file_groups = defaultdict(list)
        for param_name, _ in module.named_parameters():
            full_name = f"{prefix}.{param_name}" if prefix else param_name
            if full_name in weight_map:
                file_groups[weight_map[full_name]].append(param_name)

        state_dict = {}
        for file_name, names in tqdm(file_groups.items(), desc=f"Loading {prefix}", leave=False):
            file_path = os.path.join(self.model_path, file_name)
            with safe_open(file_path, framework="pt", device="cpu") as f:
                for param_name in names:
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    state_dict[param_name] = f.get_tensor(full_name)
        return state_dict

    def _is_layer_loaded(self, layer: nn.Module) -> bool:
        probe = next(layer.parameters(), None)
        return probe is not None and probe.device.type != "meta"

    def _post_process_loaded_decoder(self, layer: nn.Module) -> nn.Module:
        """
        MiMo-V2-Flash 后处理：记录 attention 类型和 MoE/MLP 类型
        """
        return layer

    def _load_decoder_if_not_exist(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        """
        按需加载 decoder 层
        MiMo-V2-Flash 特殊处理：
        - Hybrid Attention: 根据 hybrid_layer_pattern 判断 attention 类型
        - MoE/MLP 混合: 根据 moe_layer_freq 判断使用 MoE 还是 MLP
        """
        with patch.object(nn.Linear, "reset_parameters", lambda _self: None), default_dtype(torch.bfloat16):
            try:
                decoder = model.get_submodule(name)
                if self._is_layer_loaded(decoder):
                    return self._post_process_loaded_decoder(decoder)
            except (AttributeError, RuntimeError):
                pass

            get_logger().info(f"Loading MiMo-V2-Flash decoder layer {idx}: {name}")
            
            # 获取层配置信息
            is_swa = hasattr(self.config, 'hybrid_layer_pattern') and self.config.hybrid_layer_pattern[idx] == 1
            is_moe = hasattr(self.config, 'moe_layer_freq') and self.config.moe_layer_freq[idx] == 1
            
            get_logger().info(f"  Layer {idx}: attention={'SWA' if is_swa else 'Full'}, mlp={'MoE' if is_moe else 'MLP'}")
            
            module_list = self._get_decoder_module_list(model)
            template_module = module_list[0]
            
            # MiMo-V2-Flash 的 decoder layer 需要 layer_idx 参数
            decoder = template_module.__class__(config=self.config, layer_idx=idx)

            state_dict = self._get_state_dict(decoder, prefix=name)
            decoder.load_state_dict(state_dict, strict=False)
            decoder.eval()
            decoder = self._post_process_loaded_decoder(decoder)

            if len(module_list) <= idx:
                module_list.append(decoder)
            else:
                module_list[idx] = decoder
            return decoder

    def _create_model_instance(self) -> nn.Module:
        """
        创建 MiMo-V2-Flash 模型实例
        """
        model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=str(self.model_path),
            config=self.config,
            trust_remote_code=True,
            device_map="cpu",
            torch_dtype="auto"
        )
        self._patch_eager_attention_forward(model)
        return model

    @staticmethod
    def _patch_eager_attention_forward(model: nn.Module) -> None:
        """Patch MiMo-V2-Flash remote-code attention helpers for newer transformers call sites.

        新版 transformers 的 attention_interface 会传递 position_ids 等额外参数给
        eager_attention_forward，但 MiMo-V2-Flash 的原始实现不接受这些参数，
        导致 TypeError: eager_attention_forward() got an unexpected keyword argument 'position_ids'。
        修复方式：用 **kwargs 包装原始函数，丢弃多余参数。
        """
        model_type = getattr(getattr(model, "config", None), "model_type", None)
        if model_type != "mimo_v2_flash":
            return
        try:
            modeling_module = import_module(model.__class__.__module__)
        except ImportError:
            return
        eager_fn = getattr(modeling_module, "eager_attention_forward", None)
        if eager_fn is None or getattr(eager_fn, "_msmodelslim_mimo_patch", False):
            return

        @wraps(eager_fn)
        def _patched_eager_attention_forward(
            module_obj,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=0.0,
            sinks=None,
            **kwargs,
        ):
            del kwargs
            return eager_fn(module_obj, query, key, value, attention_mask, scaling, dropout, sinks)

        _patched_eager_attention_forward._msmodelslim_mimo_patch = True
        modeling_module.eager_attention_forward = _patched_eager_attention_forward
        get_logger().info("MiMo-V2-Flash: patched eager_attention_forward for newer transformers compatibility.")

    # ==================== FA3QuantAdapterInterface ====================
    def inject_fa3_placeholders(self, root_name: str, root_module: nn.Module, should_inject) -> None:
        """为 MiMo-V2-Flash 注意力模块安装 FA3 占位，并包裹 forward 调用这些占位。

        MiMo-V2-Flash 使用标准 MHA（非 MLA），QKV 通过 qkv_proj 合并投影后 split：
            qkv = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.k_size, self.v_size], dim=-1)

        - 在每个 Attention 模块下注入子模块：fa3_q, fa3_k, fa3_v
        - 包裹其 forward，在 Q/K/V reshape + RoPE 之后、注意力计算之前，依次调用占位：
            q = self.fa3_q(q)
            k = self.fa3_k(k)
            v = self.fa3_v(v)
        """

        def _wrap_attention_forward(attn_mod: nn.Module):
            mimo_module = import_module(attn_mod.forward.__module__)
            apply_rotary_pos_emb = mimo_module.apply_rotary_pos_emb

            def new_forward(
                    self,
                    hidden_states: torch.Tensor,
                    attention_mask: Optional[torch.Tensor] = None,
                    position_ids: Optional[torch.LongTensor] = None,
                    past_key_value: Optional[Any] = None,
                    output_attentions: bool = False,
                    use_cache: bool = False,
                    **kwargs,
            ):
                bsz, q_len, _ = hidden_states.size()

                qkv = self.qkv_proj(hidden_states)
                q, k, v = qkv.split([self.q_size, self.k_size, self.v_size], dim=-1)

                q = q.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
                k = k.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
                v = v.view(bsz, q_len, self.num_key_value_heads, self.v_head_dim).transpose(1, 2)

                kv_seq_len = q_len
                if past_key_value is not None:
                    if hasattr(self, 'layer_idx'):
                        kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

                cos, sin = self.rotary_emb(v, seq_len=kv_seq_len)
                q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)

                if past_key_value is not None:
                    cache_kwargs = {"sin": sin, "cos": cos}
                    k, v = past_key_value.update(k, v, self.layer_idx, cache_kwargs)

                if hasattr(self, 'v_scale') and self.v_scale is not None:
                    v = v * self.v_scale

                # ===== 插入 FA3 占位 =====
                if hasattr(self, 'fa3_q'):
                    q = self.fa3_q(q)
                if hasattr(self, 'fa3_k'):
                    k = self.fa3_k(k)
                if hasattr(self, 'fa3_v'):
                    v = self.fa3_v(v)
                # ========================

                key_states = k
                value_states = v

                num_key_value_groups = self.num_heads // self.num_key_value_heads
                if num_key_value_groups > 1:
                    key_states = torch.repeat_interleave(key_states, dim=1, repeats=num_key_value_groups)
                    value_states = torch.repeat_interleave(value_states, dim=1, repeats=num_key_value_groups)

                attn_weights = torch.matmul(q, key_states.transpose(2, 3)) * self.scaling

                if attention_mask is not None:
                    causal_mask = attention_mask[:, :, :, :key_states.shape[-2]]
                    attn_weights = attn_weights + causal_mask

                if hasattr(self, 'attention_sink_bias') and self.attention_sink_bias is not None:
                    sinks = self.attention_sink_bias.reshape(1, -1, 1, 1).expand(
                        q.shape[0], -1, q.shape[-2], -1)
                    attn_weights = torch.cat([attn_weights, sinks], dim=-1)

                attn_weights = attn_weights - attn_weights.max(dim=-1, keepdim=True).values
                probs = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=attn_weights.dtype)

                if hasattr(self, 'attention_sink_bias') and self.attention_sink_bias is not None:
                    probs = probs[..., :-1]

                attn_weights = torch.nn.functional.dropout(
                    probs, p=self.attention_dropout if hasattr(self, 'attention_dropout') else 0.0,
                    training=self.training)
                attn_output = torch.matmul(attn_weights, value_states)

                attn_output = attn_output.transpose(1, 2).contiguous()
                attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.v_head_dim)
                attn_output = self.o_proj(attn_output)

                if not output_attentions:
                    attn_weights_out = None
                else:
                    attn_weights_out = attn_weights
                return attn_output, attn_weights_out, past_key_value

            attn_mod.forward = new_forward.__get__(attn_mod, attn_mod.__class__)

        for name, module in root_module.named_modules():
            if 'Attention' in module.__class__.__name__ and should_inject(f"{root_name}.{name}" if root_name else name):
                root_module.set_submodule(f"{name}.fa3_q", FA3QuantPlaceHolder(ratio=0.9999))
                root_module.set_submodule(f"{name}.fa3_k", FA3QuantPlaceHolder(ratio=0.9999))
                root_module.set_submodule(f"{name}.fa3_v", FA3QuantPlaceHolder(ratio=1.0))
                _wrap_attention_forward(module)