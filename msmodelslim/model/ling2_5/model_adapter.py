#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

Ling-2.5-1T (BailingMoeV2_5) 模型适配器

模型特点:
- 混合 Attention 架构: Linear Attention + MLA (Multi-Latent Attention)
- MoE: 256 专家，每 token 选 8 个
- 80 层，hidden_size=8192
- 使用 fla 库实现 Linear Attention
"""

import os
import sys
import os.path
from collections import defaultdict
from functools import lru_cache
from typing import Generator, Any, List, Optional, Tuple, Dict
from unittest.mock import patch

import torch
from torch import distributed as dist
from safetensors import safe_open
from torch import nn
from tqdm import tqdm
from transformers import AutoConfig

from msmodelslim.app.naive_quantization.model_info_interface import ModelInfoInterface
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig, MappingConfig, FusionConfig
from msmodelslim.model.common.layer_wise_forward import generated_decoder_layer_visit_func
from msmodelslim.model.default.model_adapter import DefaultModelAdapter
from msmodelslim.model.interface_hub import ModelSlimPipelineInterfaceV1, FlexSmoothQuantInterface, QuaRotInterface
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.security.model import SafeGenerator
from msmodelslim.utils.logging import logger_setter, get_logger
from msmodelslim.utils.security import get_valid_read_path, json_safe_load, json_safe_dump, MAX_READ_FILE_SIZE_32G
from .convert_fp8_to_bf16 import auto_convert_module_fp8_to_bf16


def _promote_expert_bias_buffers_to_parameters(root: nn.Module) -> int:
    """
    将 MoE gate 上的 expert_bias 从 buffer 转为 nn.Parameter（requires_grad=False），
    与建模侧 register_buffer 兼容：from_pretrained 仍按 buffer 加载，此处再提升以便 state_dict / Saver 落盘。
    """
    n = 0
    for module in root.modules():
        if "expert_bias" not in module._buffers:
            continue
        if isinstance(getattr(module, "expert_bias", None), nn.Parameter):
            continue
        if not isinstance(getattr(module, "weight", None), nn.Parameter):
            continue
        tensor = module._buffers.pop("expert_bias")
        module._non_persistent_buffers_set.discard("expert_bias")
        module.register_parameter("expert_bias", nn.Parameter(tensor, requires_grad=False))
        n += 1
    return n


# 添加模型路径到 sys.path 以便导入模型代码
def _add_model_path_to_sys(model_path: str):
    """将模型目录添加到 sys.path 以便导入模型代码"""
    if model_path not in sys.path:
        sys.path.insert(0, model_path)


@logger_setter("msmodelslim.model.ling2_5")
class Ling25ModelAdapter(DefaultModelAdapter,
                         ModelInfoInterface,
                         ModelSlimPipelineInterfaceV1,
                         FlexSmoothQuantInterface,
                         QuaRotInterface):
    """
    Ling-2.5-1T (BailingMoeV2_5) 模型适配器

    支持 W8A8/W4A16 量化流程
    """

    def __init__(self, model_type: str, model_path: str, trust_remote_code: bool = True):
        # 先添加模型路径到 sys.path
        _add_model_path_to_sys(str(model_path))

        super().__init__(model_type, model_path, trust_remote_code)

        # 加载配置
        self.config = self._load_config(trust_remote_code)
        # 覆盖 model_type
        self._model_type = "bailing_hybrid"

    def get_model_pedigree(self) -> str:
        return 'ling2_5'

    def get_model_type(self) -> str:
        return "bailing_hybrid"

    def _load_config(self, trust_remote_code: bool = False) -> object:
        """加载模型配置"""
        config = AutoConfig.from_pretrained(
            self.model_path,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch.bfloat16,
        )
        get_logger().info(f"Loaded config: {config.model_type}, layers: {config.num_hidden_layers}")
        return config

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_tokenized_data(dataset, device)

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        model = self._load_model(device)
        auto_convert_module_fp8_to_bf16("", model, str(self.model_path))
        promoted = _promote_expert_bias_buffers_to_parameters(model)
        if promoted:
            get_logger().info(
                "Promoted MoE gate expert_bias from buffer to nn.Parameter on %d module(s) (requires_grad=False).",
                promoted,
            )
        return model

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        """生成模型访问序列 - 逐层遍历"""
        total_layers = self.config.num_hidden_layers + self.config.num_nextn_predict_layers
        for layer_idx in range(total_layers):
            name = f"model.layers.{layer_idx}"
            module = model.get_submodule(name)
            yield ProcessRequest(name, module, tuple(), {})

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """生成模型前向传播序列"""
        # 生成式前向调度需要：
        # 1) 通过 hook 抓到第一个 decoder layer 的入参（args/kwargs）
        # 2) 逐层 yield ProcessRequest，并用上一层 outputs 推导下一层的 hidden_states
        # 3) 在 decoder layers 结束后补齐 BailingMoeV2_5 的 norm，并继续 yield mtp layers
        from msmodelslim.model.common.layer_wise_forward import TransformersForwardBreak

        first_block_input: Optional[Tuple[Any, Dict[str, Any]]] = None

        def break_hook(module: nn.Module, hook_args: Tuple[Any, ...], hook_kwargs: Dict[str, Any]):
            nonlocal first_block_input
            first_block_input = (hook_args, hook_kwargs)
            raise TransformersForwardBreak()

        # BailingMoeV2_5ForCausalLM: base model is under `model.*`
        first_decoder_layer = model.get_submodule("model.layers.0")
        remove_handler = first_decoder_layer.register_forward_pre_hook(
            break_hook, with_kwargs=True, prepend=True
        )

        try:
            # 执行一次前向传播以获取第一个 decoder layer 的入参
            if isinstance(inputs, (list, tuple)):
                model(*inputs)
            elif isinstance(inputs, dict):
                model(**inputs)
            else:
                model(inputs)
        except TransformersForwardBreak:
            pass
        finally:
            remove_handler.remove()

        if first_block_input is None:
            raise InvalidModelError(
                "Can't get first block input.",
                action="Please check the model and input",
            )

        current_inputs: Tuple[Tuple[Any, ...], Dict[str, Any]] = first_block_input

        # shared kwargs for decoder layers (hidden_states will change)
        decoder_kwargs = current_inputs[1]

        if dist.is_initialized():
            dist.barrier()

        # 1) decoder layers
        for name, block in self.generate_decoder_layer(model):
            args, kwargs = current_inputs
            outputs = yield ProcessRequest(name, block, args, kwargs)
            hidden_states = outputs[0] if isinstance(outputs, tuple) else outputs
            current_inputs = ((hidden_states,), decoder_kwargs)

        # 2) norm before MTP layers
        if self.config.num_nextn_predict_layers > 0:
            hidden_states = current_inputs[0][0]
            hidden_states = model.get_submodule("model.norm")(hidden_states)
        else:
            return

        # 3) prepare MTP layers kwargs (remove args only decoder layers support)
        mtp_kwargs: Dict[str, Any] = dict(decoder_kwargs)
        mtp_kwargs.pop("cache_position", None)
        mtp_kwargs.pop("position_embeddings_mla", None)

        # 4) roll input_ids and compute word_embeddings for mtp layers
        if isinstance(inputs, dict):
            if "input_ids" not in inputs:
                raise InvalidModelError(
                    "input_ids is required for mtp layer forward generation.",
                    action="Please ensure dataset provides `input_ids`.",
                )
            input_ids = inputs["input_ids"]
        else:
            input_ids = inputs[0]

        # Replicate modeling_bailing_moe_v2_5.roll_tensor behavior (shift + fill last with 0)
        def roll_tensor(tensor: torch.Tensor, shifts: int = -1, dims: int = -1, fill_value: int = 0):
            rolled_tensor = torch.roll(tensor, shifts=shifts, dims=dims)
            # For shifts=-1, select(-1) corresponds to the last element and should be filled with 0
            rolled_tensor.select(dims, shifts).fill_(fill_value)
            return rolled_tensor

        word_embeddings = model.get_submodule("model.word_embeddings")
        hidden_states_mtp = hidden_states
        input_ids_current = input_ids

        for mtp_layer_offset in range(self.config.num_nextn_predict_layers):
            # BailingMoeV2_5Model.forward: input_ids = roll_tensor(input_ids, shifts=-1) each mtp layer
            input_ids_current = roll_tensor(input_ids_current, shifts=-1, dims=-1, fill_value=0)
            inputs_embeds_mtp = word_embeddings(input_ids_current)

            layer_idx = self.config.num_hidden_layers + mtp_layer_offset
            name = f"model.layers.{layer_idx}"
            block = model.get_submodule(name)

            args = (inputs_embeds_mtp, hidden_states_mtp)
            outputs = yield ProcessRequest(name, block, args, mtp_kwargs)
            hidden_states_mtp = outputs[0] if isinstance(outputs, tuple) else outputs

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        """启用/禁用 KV Cache"""
        pass

    def generate_decoder_layer(self, model: nn.Module):
        """生成 decoder layer 的迭代器"""
        for idx in range(self.config.num_hidden_layers):
            name = f"model.layers.{idx}"
            try:
                decoder = model.get_submodule(name)
            except AttributeError:
                get_logger().info(f'Creating decoder layer {idx}')
                decoder = self.load_decoder_layer(model, name, idx)
            yield name, decoder

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """获取子图适配配置"""
        adapter_config = []

        # 获取专家数量
        expert_num = getattr(self.config, 'num_experts', 256)

        for layer_idx in range(self.config.num_hidden_layers):
            # 判断当前层的 attention 类型
            is_mla_layer = (
                    (layer_idx + 1) % self.config.layer_group_size == 0
                    or layer_idx >= self.config.num_hidden_layers // self.config.layer_group_size * self.config.layer_group_size
            )

            # 判断当前层是否使用 MoE
            is_moe_layer = (
                    self.config.num_experts is not None
                    and layer_idx >= self.config.first_k_dense_replace
            )

            # MLA 层的-norm linear 融合配置
            if is_mla_layer:
                # input_layernorm -> q_a_proj, kv_a_proj_with_mqa
                input_norm_mapping = MappingConfig(
                    source=f"model.layers.{layer_idx}.input_layernorm",
                    targets=[
                        f"model.layers.{layer_idx}.attention.q_a_proj",
                        f"model.layers.{layer_idx}.attention.kv_a_proj_with_mqa",
                    ]
                )
                adapter_config.append(AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=input_norm_mapping
                ))

                # q_a_layernorm -> q_b_proj
                qa_norm_mapping = MappingConfig(
                    source=f"model.layers.{layer_idx}.attention.q_a_layernorm",
                    targets=[f"model.layers.{layer_idx}.attention.q_b_proj"]
                )
                adapter_config.append(AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=qa_norm_mapping
                ))

            else:
                # input_layernorm -> query_key_value, g_proj
                g_norm_proj_mapping = MappingConfig(
                    source=f"model.layers.{layer_idx}.attention.input_layernorm",
                    targets=[f"model.layers.{layer_idx}.attention.query_key_value",
                             f"model.layers.{layer_idx}.attention.g_proj"]
                )
                adapter_config.append(AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=g_norm_proj_mapping
                ))

            if is_moe_layer:
                # Shared Experts 的 up-down 融合
                shared_up = f"model.layers.{layer_idx}.mlp.shared_experts.up_proj"
                shared_down = f"model.layers.{layer_idx}.mlp.shared_experts.down_proj"
                shared_mapping = MappingConfig(source=shared_up, targets=[shared_down])
                adapter_config.append(AdapterConfig(
                    subgraph_type="up-down",
                    mapping=shared_mapping
                ))

                # 每个专家的 up-down 融合
                for expert_idx in range(expert_num):
                    up_proj = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.up_proj"
                    down_proj = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.down_proj"
                    expert_mapping = MappingConfig(source=up_proj, targets=[down_proj])
                    adapter_config.append(AdapterConfig(
                        subgraph_type="up-down",
                        mapping=expert_mapping
                    ))
            else:
                # Dense FFN 层
                up_proj = f"model.layers.{layer_idx}.mlp.up_proj"
                down_proj = f"model.layers.{layer_idx}.mlp.down_proj"
                dense_mapping = MappingConfig(source=up_proj, targets=[down_proj])
                adapter_config.append(AdapterConfig(
                    subgraph_type="up-down",
                    mapping=dense_mapping
                ))

        return adapter_config

    @lru_cache(maxsize=1)
    def get_weight_map(self):
        """获取权重文件映射"""
        model_index_path = os.path.join(self.model_path, "model.safetensors.index.json")
        model_index = json_safe_load(model_index_path)
        weight_map = model_index['weight_map']
        return weight_map

    def get_state_dict(self, module: nn.Module, prefix: str = "") -> dict:
        """按需加载模型权重"""
        weight_map = self.get_weight_map()
        names = [name for name, _ in module.named_parameters()]
        names.extend(name for name, _ in module.named_buffers())

        groups = defaultdict(list)
        for name in names:
            full_name = f'{prefix}.{name}' if prefix else name
            if full_name in weight_map:
                file_name = weight_map[full_name]
                groups[file_name].append(full_name)

        state_dict = {}
        for file_name in tqdm(groups, desc=f'Loading {prefix}'):
            file_path = os.path.join(self.model_path, file_name)
            file_path = get_valid_read_path(file_path, extensions='safetensors', size_max=MAX_READ_FILE_SIZE_32G)
            with safe_open(file_path, framework='pt', device='cpu') as f:
                for ckpt_key in tqdm(groups[file_name], desc=f'Loading {file_path}'):
                    state_dict[ckpt_key] = f.get_tensor(ckpt_key)
        return state_dict

    def load_decoder_layer(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        """延迟加载单个 decoder layer"""
        try:
            decoder = model.get_submodule(name)
        except AttributeError:
            # 禁用 reset_parameters 以避免初始化
            with patch.object(nn.Linear, 'reset_parameters', lambda _self: None):
                get_logger().info(f'Creating decoder layer {idx}')

                # 获取模板层
                template_module = model.model.layers[0]

                # 创建新的 decoder layer
                module_list: nn.ModuleList = model.model.language_model.layers
                template_module = module_list[0]
                decoder = template_module.__class__(self.config, layer_idx=idx)

                # 加载权重
                state_dict = self.get_state_dict(decoder, prefix=name)
                decoder.load_state_dict(state_dict)
                _promote_expert_bias_buffers_to_parameters(decoder)
                decoder.eval()

                # 添加到模型
                model.model.layers.append(decoder)
                get_logger().info(f'Create decoder layer {idx} successfully')

        return decoder

    def get_ln_fuse_map(self):
        """获取 LayerNorm 融合映射 - 用于 FlexSmoothQuant"""
        ln_linear_map = {}

        for layer_idx in range(self.config.num_hidden_layers + self.config.num_nextn_predict_layers):
            is_mla_layer = (
                    (layer_idx + 1) % self.config.layer_group_size == 0
                    or layer_idx >= self.config.num_hidden_layers // self.config.layer_group_size * self.config.layer_group_size
            )
            is_mtp_layer = layer_idx >= self.config.num_hidden_layers
            if is_mla_layer or is_mtp_layer:
                # MLA 层
                ln_linear_map[f"model.layers.{layer_idx}.input_layernorm"] = [
                    f"model.layers.{layer_idx}.attention.q_a_proj",
                    f"model.layers.{layer_idx}.attention.kv_a_proj_with_mqa",
                ]
                ln_linear_map[f"model.layers.{layer_idx}.attention.q_a_layernorm"] = [
                    f"model.layers.{layer_idx}.attention.q_b_proj"
                ]
                ln_linear_map[f"model.layers.{layer_idx}.attention.kv_a_layernorm"] = [
                    f"model.layers.{layer_idx}.attention.kv_b_proj"
                ]
            else:
                # Linear Attention 层 - 只有 qkv 融合
                ln_linear_map[f"model.layers.{layer_idx}.input_layernorm"] = [
                    f"model.layers.{layer_idx}.attention.query_key_value",
                    f"model.layers.{layer_idx}.attention.g_proj",
                ]
            if layer_idx < self.config.first_k_dense_replace:
                ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm"] = [
                    f"model.layers.{layer_idx}.mlp.gate_proj",
                    f"model.layers.{layer_idx}.mlp.up_proj"
                ]
            else:
                # routed experts
                ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm"] = [
                    f"model.layers.{layer_idx}.mlp.experts.{i}.{proj}"
                    for proj in ["gate_proj", "up_proj"]
                    for i in range(self.config.num_experts)
                ]
                # shared experts
                ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm"] += [
                    f"model.layers.{layer_idx}.mlp.shared_experts.{proj}"
                    for proj in ["gate_proj", "up_proj"]
                ]
                # expert gate
                ln_linear_map[f"model.layers.{layer_idx}.post_attention_layernorm"] += [
                    f"model.layers.{layer_idx}.mlp.gate"
                ]

            # MTP: (enorm, hnorm) -> eh_proj
            # BailingMoeV2_5MTPLayer.forward 中会先对两个分支做 RMSNorm，
            # 再在 feature 维拼接后输入 eh_proj，因此离线 QuaRot 需要对这两个 norm 做联合融合。
            if is_mtp_layer:
                ln_linear_map[
                    (f"model.layers.{layer_idx}.enorm", f"model.layers.{layer_idx}.hnorm")
                ] = [f"model.layers.{layer_idx}.eh_proj"]

        ln_linear_map["model.norm"] = ['lm_head']

        return {}, ln_linear_map

    def get_bake_names(self):
        """获取需要 baking 的层名称"""
        return [], []

    def get_rotate_map(self, block_size):
        """获取旋转映射 - 用于 QuaRot"""
        config = self.config
        rot = QuaRotInterface.get_rotate_command(
            size=config.hidden_size,
            mode=QuaRotInterface.QuaRotMode.HADAMARD,
            block_size=block_size,
        )
        rot_b_proj = QuaRotInterface.get_rotate_command(
            size=config.q_lora_rank,
            mode=QuaRotInterface.QuaRotMode.BLOCK_HADAMARD_SHIFTED,
            block_size=block_size,
        )
        rot_uv = QuaRotInterface.get_rotate_command(
            size=config.v_head_dim,
            mode=QuaRotInterface.QuaRotMode.HADAMARD,
            block_size=block_size,
        )
        rot_kv_b_proj = QuaRotInterface.get_rotate_command(
            size=config.kv_lora_rank,
            mode=QuaRotInterface.QuaRotMode.HADAMARD,
            block_size=block_size,
        )
        # pre run
        left_rot = {}
        right_rot = {}
        right_rot[f"model.word_embeddings"] = rot
        pre_run = QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)
        rot_pairs = {}
        # rot
        left_rot = {}
        right_rot = {}
        right_rot[f"lm_head"] = rot
        total_layers = config.num_hidden_layers + config.num_nextn_predict_layers
        for layer_idx in range(total_layers):
            is_mtp_layer = layer_idx >= config.num_hidden_layers
            is_mla_layer = (
                    (layer_idx + 1) % self.config.layer_group_size == 0
                    or layer_idx >= self.config.num_hidden_layers // self.config.layer_group_size * self.config.layer_group_size
            )
            # MTP layer always uses MultiLatentAttention (MLA).
            if is_mla_layer or is_mtp_layer:
                right_rot[f"model.layers.{layer_idx}.attention.q_a_proj"] = rot
                right_rot[f"model.layers.{layer_idx}.attention.kv_a_proj_with_mqa"] = rot
                left_rot[f"model.layers.{layer_idx}.attention.dense"] = rot
            else:
                right_rot[f"model.layers.{layer_idx}.attention.query_key_value"] = rot
                right_rot[f"model.layers.{layer_idx}.attention.g_proj"] = rot
                left_rot[f"model.layers.{layer_idx}.attention.dense"] = rot
            # FFN: MTP always uses routed experts (SparseMoeBlock).
            if layer_idx < self.config.first_k_dense_replace and layer_idx < config.num_hidden_layers:
                right_rot[f"model.layers.{layer_idx}.mlp.gate_proj"] = rot
                right_rot[f"model.layers.{layer_idx}.mlp.up_proj"] = rot
                left_rot[f"model.layers.{layer_idx}.mlp.down_proj"] = rot
            else:
                for i in range(self.config.num_experts):
                    right_rot[f"model.layers.{layer_idx}.mlp.experts.{i}.gate_proj"] = rot
                    right_rot[f"model.layers.{layer_idx}.mlp.experts.{i}.up_proj"] = rot
                    left_rot[f"model.layers.{layer_idx}.mlp.experts.{i}.down_proj"] = rot
                right_rot[f"model.layers.{layer_idx}.mlp.shared_experts.gate_proj"] = rot
                right_rot[f"model.layers.{layer_idx}.mlp.shared_experts.up_proj"] = rot
                left_rot[f"model.layers.{layer_idx}.mlp.shared_experts.down_proj"] = rot
                right_rot[f"model.layers.{layer_idx}.mlp.gate"] = rot

        # concat output of (enorm, hnorm) in MTP -> eh_proj
        for layer_idx in range(config.num_hidden_layers, total_layers):
            right_rot[f"model.layers.{layer_idx}.eh_proj"] = rot
            left_rot[f"model.layers.{layer_idx}.eh_proj"] = rot

        rot_pairs['rot'] = QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)
        # rot_b_proj
        left_rot_b_proj = {}
        right_rot_b_proj = {}
        for layer_idx in range(total_layers):
            is_mtp_layer = layer_idx >= config.num_hidden_layers
            is_mla_layer = (
                    (layer_idx + 1) % self.config.layer_group_size == 0
                    or layer_idx >= self.config.num_hidden_layers // self.config.layer_group_size * self.config.layer_group_size
            )
            if is_mla_layer or is_mtp_layer:
                left_rot_b_proj[f"model.layers.{layer_idx}.attention.q_a_proj"] = rot_b_proj
                right_rot_b_proj[f"model.layers.{layer_idx}.attention.q_b_proj"] = rot_b_proj
        rot_pairs["rot_b_proj"] = QuaRotInterface.RotatePair(left_rot=left_rot_b_proj, right_rot=right_rot_b_proj)
        # rot_uv
        left_rot_uv = {}
        right_rot_uv = {}
        for layer_idx in range(total_layers):
            is_mtp_layer = layer_idx >= config.num_hidden_layers
            is_mla_layer = (
                    (layer_idx + 1) % self.config.layer_group_size == 0
                    or layer_idx >= self.config.num_hidden_layers // self.config.layer_group_size * self.config.layer_group_size
            )
            if is_mla_layer or is_mtp_layer:
                # split output of kv_b_proj
                left_rot_uv[f"model.layers.{layer_idx}.attention.kv_b_proj"] = [torch.eye(self.config.qk_nope_head_dim,
                                                                                          dtype=rot_uv.dtype,
                                                                                          device=rot_uv.device),
                                                                                rot_uv]
                right_rot_uv[f"model.layers.{layer_idx}.attention.dense"] = rot_uv
        rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(left_rot=left_rot_uv, right_rot=right_rot_uv)
        # rot_kv_b_proj
        left_rot_kv_b_proj = {}
        right_rot_kv_b_proj = {}
        for layer_idx in range(total_layers):
            is_mtp_layer = layer_idx >= config.num_hidden_layers
            is_mla_layer = (
                    (layer_idx + 1) % self.config.layer_group_size == 0
                    or layer_idx >= self.config.num_hidden_layers // self.config.layer_group_size * self.config.layer_group_size
            )
            if is_mla_layer or is_mtp_layer:
                # split output of kv_a_proj_with_mqa
                left_rot_kv_b_proj[f"model.layers.{layer_idx}.attention.kv_a_proj_with_mqa"] = [
                    rot_kv_b_proj,
                    torch.eye(
                        self.config.qk_rope_head_dim,
                        dtype=rot_kv_b_proj.dtype,
                        device=rot_kv_b_proj.device
                    )
                ]
                right_rot_kv_b_proj[f"model.layers.{layer_idx}.attention.kv_b_proj"] = rot_kv_b_proj
        rot_pairs["rot_kv_b_proj"] = QuaRotInterface.RotatePair(left_rot=left_rot_kv_b_proj,
                                                                right_rot=right_rot_kv_b_proj)

        return [pre_run], [pair for pair in rot_pairs.values()]

