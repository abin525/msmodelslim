from typing import Any, Generator, List
from torch import nn
from transformers import AutoTokenizer  # 导入Tokenizer手动加载
from msmodelslim.core.const import DeviceType
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.model.common.transformers import TransformersModel
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
    transformers_generated_forward_func,
)
# 补充导入 ModelInfoInterface
from msmodelslim.model.interface_hub import ModelSlimPipelineInterfaceV1, IterSmoothInterface, ModelInfoInterface
from msmodelslim.utils.logging import logger_setter
from msmodelslim.core.graph.adapter_types import AdapterConfig, MappingConfig

@logger_setter()
class GLM45ModelAdapter(TransformersModel, ModelSlimPipelineInterfaceV1, IterSmoothInterface, ModelInfoInterface):
    """
    GLM4.5 模型量化适配层（修复MoE架构MLP路径）
    """
    # 1) 校准数据 -> 模型输入：提前初始化模型/Tokenizer
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        self.init_model(device)  # 强制提前初始化，确保tokenizer可用
        return self._get_tokenized_data(dataset, device)

    # 2) 初始化加载模型：手动加载Tokenizer
    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        # 手动加载Tokenizer（覆盖父类的bool赋值）
        if not isinstance(self.tokenizer, AutoTokenizer):
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=self.trust_remote_code,
                padding_side="left",
                truncation_side="left"
            )
        # 复用父类加载模型逻辑
        model = self._load_model(device)
        return model

    # 3) 模型按层切段（复用Qwen3逻辑）
    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        yield from generated_decoder_layer_visit_func(model)

    # 4) 前向按层切段（复用Qwen3逻辑）
    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        yield from transformers_generated_forward_func(model, inputs)

    # 5) KV cache 开关（复用Qwen3逻辑）
    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        return self._enable_kv_cache(model, need_kv_cache)

    # 6) 【补充】ModelInfoInterface 接口实现：提供量化框架所需的元数据
    def get_model_info(self) -> dict:
        if self.config is None:
            raise ValueError("Model config is not initialized.")
        
        return {
            "num_layers": self.config.num_hidden_layers,
            "hidden_size": self.config.hidden_size,
            "num_attention_heads": self.config.num_attention_heads,
            "num_key_value_heads": getattr(self.config, "num_key_value_heads", 8),
            "kv_channels": getattr(self.config, "head_dim", 128),
            "ffn_hidden_size": getattr(self.config, "moe_intermediate_size", self.config.intermediate_size),
            "norm_epsilon": getattr(self.config, "rms_norm_eps", 1e-5),
            "vocab_size": self.config.vocab_size
        }

    # 7) IterSmooth：适配GLM4.5 MoE模块命名
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        adapter_config: List[AdapterConfig] = []
        for layer_idx in range(self.config.num_hidden_layers):
            # 修正1：Self-Attention层的归一化->投影映射
            norm_linear_mapping_config1 = MappingConfig(
                source=f"model.layers.{layer_idx}.input_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.self_attn.q_proj",
                    f"model.layers.{layer_idx}.self_attn.k_proj",
                    f"model.layers.{layer_idx}.self_attn.v_proj",
                ],
            )
            
            # 修正2：MLP前归一化->MoE专家投影映射（改为shared_experts路径）
            norm_linear_mapping_config2 = MappingConfig(
                source=f"model.layers.{layer_idx}.post_attention_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.mlp.shared_experts.gate_proj",
                    f"model.layers.{layer_idx}.mlp.shared_experts.up_proj",
                ],
            )
            
            # 修正3：OV映射
            ov_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.self_attn.v_proj",
                targets=[f"model.layers.{layer_idx}.self_attn.o_proj"]
            )
            
            # 修正4：MLP的up_proj->down_proj映射
            up_down_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.mlp.shared_experts.up_proj",
                targets=[f"model.layers.{layer_idx}.mlp.shared_experts.down_proj"],
            )

            adapter_config.extend([
                AdapterConfig(subgraph_type="norm-linear", mapping=norm_linear_mapping_config1),
                AdapterConfig(subgraph_type="norm-linear", mapping=norm_linear_mapping_config2),
                AdapterConfig(subgraph_type="ov", mapping=ov_mapping_config),
                AdapterConfig(subgraph_type="up-down", mapping=up_down_mapping_config),
            ])
        return adapter_config