适配器

~~~python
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
"""

import os.path
from typing import List, Any, Optional, Generator, Tuple

from torch import nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextRMSNorm

from msmodelslim import ir as qir
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.utils.logging import logger_setter
from msmodelslim.utils.security import json_safe_load, json_safe_dump
from ..common.layer_wise_forward import generated_decoder_layer_visit_func, transformers_generated_forward_func
from ..default.model_adapter import DefaultModelAdapter
from ..interface_hub import (
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV0,
    ModelSlimPipelineInterfaceV1,
    IterSmoothInterface,
    FlexSmoothQuantInterface,
    AscendV1SaveInterface,
)


@logger_setter()
class Qwen3NextModelAdapter(DefaultModelAdapter,
                            ModelInfoInterface,
                            ModelSlimPipelineInterfaceV0,
                            ModelSlimPipelineInterfaceV1,
                            IterSmoothInterface,
                            FlexSmoothQuantInterface,
                            AscendV1SaveInterface
                            ):
    def get_model_type(self) -> str:
        return self.model_type

    def get_model_pedigree(self) -> str:
        return 'qwen3_next'

    def load_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        return self._load_model(device)

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_tokenized_data(dataset, device)

    def handle_dataset_by_batch(self,
                                dataset: Any,
                                batch_size: int,
                                device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_batch_tokenized_data(calib_list=dataset,
                                              batch_size=batch_size,
                                              device=device)

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        loaded_model = self._load_model(device)

        for name, module in loaded_model.named_modules():
            if 'input_layernorm' in name and module.__class__.__name__ == 'Qwen3NextRMSNorm':
                new_module = Qwen3RMSNorm(module.weight.shape[0], module.eps)
                new_module.weight.data = module.weight.data + 1
                loaded_model.set_submodule(name, new_module)

        return loaded_model

    def generate_model_visit(self, model: nn.Module, transformer_blocks: Optional[List[Tuple[str, nn.Module]]] = None,
                             ) -> Generator[ProcessRequest, Any, None]:
        yield from generated_decoder_layer_visit_func(model, transformer_blocks)

    def generate_model_forward(self, model: nn.Module, inputs: Any,
                               ) -> Generator[ProcessRequest, Any, None]:
        yield from transformers_generated_forward_func(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        return self._enable_kv_cache(model, need_kv_cache)

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        adapter_config = []
        for layer_idx in range(self.config.num_hidden_layers):
            norm_linear_mapping_config1 = MappingConfig(
                source=f"model.layers.{layer_idx}.input_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.self_attn.k_proj",
                    f"model.layers.{layer_idx}.self_attn.q_proj",
                    f"model.layers.{layer_idx}.self_attn.v_proj"
                ]
            )

            norm_linear_mapping_config2 = MappingConfig(
                source=f"model.layers.{layer_idx}.post_attention_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.mlp.gate_proj",
                    f"model.layers.{layer_idx}.mlp.up_proj"
                ]
            )

            ov_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.self_attn.v_proj",
                targets=[f"model.layers.{layer_idx}.self_attn.o_proj"]
            )

            up_down_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.mlp.up_proj",
                targets=[f"model.layers.{layer_idx}.mlp.down_proj"]
            )

            adapter_config.extend([
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=norm_linear_mapping_config1
                ),
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=norm_linear_mapping_config2
                ),
                AdapterConfig(
                    subgraph_type="ov",
                    mapping=ov_mapping_config,
                    extra_config={
                        'group_method': 'max'
                    }
                ),
                AdapterConfig(
                    subgraph_type="up-down",
                    mapping=up_down_mapping_config
                )
            ])
        return adapter_config

    def ascendv1_save_module_preprocess(self, prefix: str, module: nn.Module, model: nn.Module) -> Tuple[
        str, nn.Module]:
        if 'input_layernorm' in prefix and module.__class__.__name__ == 'Qwen3RMSNorm':
            new_module = Qwen3NextRMSNorm(module.weight.shape[0], module.variance_epsilon)
            new_module.weight.data = module.weight.data - 1
            model.set_submodule(prefix, new_module)
            return prefix, new_module
        return prefix, module

    def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
        use_w4a8 = False
        for _, module in model.named_modules():
            if isinstance(module, qir.W4A8DynamicFakeQuantLinear):
                use_w4a8 = True
                break

        if not use_w4a8:
            return

        config_file = os.path.join(save_directory, "config.json")
        config_data = json_safe_load(config_file, check_user_stat=False)
        config_data["quantize"] = "w8a8_dynamic"
        config_data["moe_quantize"] = "w4a8_dynamic"
        if "mla_quantize" in config_data:
            config_data["mla_quantize"] = "w8a8_dynamic"
        json_safe_dump(config_data, config_file, indent=2, check_user_stat=False)

        description_file = os.path.join(save_directory, "quant_model_description.json")
        if os.path.exists(description_file):
            description_data = json_safe_load(description_file, check_user_stat=False)
            description_data["model_quant_type"] = "W8A8_DYNAMIC"
            json_safe_dump(description_data, description_file, indent=4, check_user_stat=False)

~~~



量化yaml

~~~yaml
apiversion: modelslim_v1
metadata:
  config_id: qwen3-next-80b-a3b-w4a8-v1
  score: 90
  verified_model_types:
    - Qwen3-Next-80B-A3B-Instruct
  label:
    w_bit: 4
    a_bit: 8
    is_sparse: False
    kv_cache: False

default_w8a8_dynamic: &default_w8a8_dynamic
  act:
    scope: "per_token"
    dtype: "int8"
    symmetric: True
    method: "minmax"
  weight:
    scope: "per_channel"
    dtype: "int8"
    symmetric: True
    method: "ssz"

default_w4a8_dynamic: &default_w4a8_dynamic
  act:
    scope: "per_token"
    dtype: "int8"
    symmetric: True
    method: "minmax"
  weight:
    scope: "per_channel"
    dtype: "int4"
    symmetric: True
    method: "ssz"

spec:
  process:
    - type: "flex_smooth_quant"
      enable_subgraph_type:
        - "norm-linear"
        - "ov"
      include:
        - "*"
    - type: "group"
      configs:
        - type: "linear_quant"
          qconfig: *default_w8a8_dynamic
          include: ["*self_attn*"]
          exclude: ["*self_attn.o_proj*"]
        - type: "linear_quant"
          qconfig: *default_w8a8_dynamic
          include: ["*mlp*"]
          exclude: ["*gate*", "*mlp.experts.*", "*mlp.shared_expert.*"]
        - type: "linear_quant"
          qconfig: *default_w8a8_dynamic
          include: ["model.layers.[0-3].mlp.experts*"]
        - type: "linear_quant"
          qconfig: *default_w8a8_dynamic
          include: ["*linear_attn.in_proj_qkvz*"]
        - type: "linear_quant"
          qconfig: *default_w8a8_dynamic
          include: ["*mlp.shared_expert_gate*"]
        - type: "linear_quant"
          qconfig: *default_w4a8_dynamic
          include: ["*mlp.experts*"]
          exclude: ["*mlp.shared_expert_gate*", "model.layers.[0-3].*"]

  save:
    - type: "ascendv1_saver"
      part_file_size: 4

~~~

vllm-ascend补丁

vim /home/openmind/bash/envs/ais_bench/lib/python3.11/site-packages/vllm/model_executor/layers/fused_moe/layer.py
在_load_per_channel_weight_scale函数加入if判断

~~~python
def _load_per_channel_weight_scale(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        tp_rank: int,
    ):
        if loaded_weight.ndim == 2 and loaded_weight.shape[1] != expert_data.shape[1]:
            if loaded_weight.shape[1] % expert_data.shape[1] == 0:
                start = tp_rank * expert_data.shape[1]
                end = start + expert_data.shape[1]
                loaded_weight = loaded_weight[:, start:end].contiguous()

        if shard_id == "w2":
            expert_data.copy_(loaded_weight)
        elif shard_id in ("w1", "w3"):
            self._load_w13(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=tp_rank,
            )
~~~


拉起：

~~~shell
python -m vllm.entrypoints.openai.api_server   --model /home/openmind/Qwen3-Next-80B-A3B-Instruct-W4A8   --tokenizer /home/openmind/Qwen3-Next-80B-A3B-Instruct   --served-model-name qwen3   --trust-remote-code   -tp 2 -dp 1   --quantization ascend   --port 9000   --max-model-len 2048   --max-num-batched-tokens 256   --gpu-memory-utilization 0.65   --additional_config='{"ascend_scheduler_config":{"enable": true}}'
~~~

