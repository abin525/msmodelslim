from typing import Any, Generator, List
from torch import nn
from transformers import AutoTokenizer
from msmodelslim.core.const import DeviceType
from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.model.common.transformers import TransformersModel
from msmodelslim.model.common.layer_wise_forward import (
    generated_decoder_layer_visit_func,
    transformers_generated_forward_func,
)
from msmodelslim.model.interface_hub import (
    ModelSlimPipelineInterfaceV1, 
    IterSmoothInterface, 
    ModelInfoInterface
)
from msmodelslim.utils.logging import logger_setter
from msmodelslim.core.graph.adapter_types import AdapterConfig, MappingConfig

@logger_setter()
class GLM45ModelAdapter(TransformersModel, ModelSlimPipelineInterfaceV1, IterSmoothInterface, ModelInfoInterface):
    """
    GLM4.5 模型量化适配层
    已实现接口：TransformersModel (基础加载), ModelSlimPipelineInterfaceV1 (量化流水线), 
    IterSmoothInterface (平滑处理), ModelInfoInterface (框架配置识别)
    """

    # 1) 数据预处理：确保 Tokenizer 提前加载
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        self.init_model(device)  # 强制初始化以加载配置和 tokenizer
        return self._get_tokenized_data(dataset, device)

    # 2) 模型初始化：修复父类可能将 self.tokenizer 设为布尔值的 Bug
    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        if not isinstance(self.tokenizer, AutoTokenizer):
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=self.trust_remote_code,
                padding_side="left",
                truncation_side="left"
            )
        return self._load_model(device)

    # 3) & 4) 层遍历与前向逻辑：复用标准 Transformer 切分逻辑
    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        yield from generated_decoder_layer_visit_func(model)

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        yield from transformers_generated_forward_func(model, inputs)

    # 5) KV cache 管理
    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        return self._enable_kv_cache(model, need_kv_cache)

    # 6) ModelInfoInterface 实现：为量化引擎提供元数据
    def get_model_info(self) -> dict:
        """
        基于 GLM-4.5-Base/Air 的 config.json 结构进行的参数映射
        """
        if self.config is None:
            raise ValueError("Model config is missing. Ensure init_model is called.")
            
        return {
            "num_layers": self.config.num_hidden_layers,
            "hidden_size": self.config.hidden_size,
            "num_attention_heads": self.config.num_attention_heads,
            "num_key_value_heads": getattr(self.config, "num_key_value_heads", 8),
            "kv_channels": getattr(self.config, "head_dim", 128),
            "ffn_hidden_size": self.config.intermediate_size,
            "norm_epsilon": getattr(self.config, "rms_norm_eps", 1e-5),
            "vocab_size": self.config.vocab_size,
            # 特别针对 MoE 架构的额外信息
            "is_moe": "moe" in getattr(self.config, "model_type", "").lower(),
            "n_routed_experts": getattr(self.config, "n_routed_experts", 0),
        }

    # 7) IterSmooth：适配 GLM4.5 的 MoE 专家路径映射
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        adapter_config: List[AdapterConfig] = []
        for layer_idx in range(self.config.num_hidden_layers):
            # Attention 映射
            norm_attn_mapping = MappingConfig(
                source=f"model.layers.{layer_idx}.input_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.self_attn.q_proj",
                    f"model.layers.{layer_idx}.self_attn.k_proj",
                    f"model.layers.{layer_idx}.self_attn.v_proj",
                ],
            )
            
            # MLP/MoE 映射：GLM4.5 专家权重通常在 mlp.shared_experts 或 mlp.experts 下
            # 此处以 shared_experts 为例，实际应根据 model.named_modules() 确认
            norm_moe_mapping = MappingConfig(
                source=f"model.layers.{layer_idx}.post_attention_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.mlp.shared_experts.gate_proj",
                    f"model.layers.{layer_idx}.mlp.shared_experts.up_proj",
                ],
            )
            
            # OV 与 Up-Down 映射
            ov_mapping = MappingConfig(
                source=f"model.layers.{layer_idx}.self_attn.v_proj",
                targets=[f"model.layers.{layer_idx}.self_attn.o_proj"]
            )
            
            up_down_mapping = MappingConfig(
                source=f"model.layers.{layer_idx}.mlp.shared_experts.up_proj",
                targets=[f"model.layers.{layer_idx}.mlp.shared_experts.down_proj"],
            )

            adapter_config.extend([
                AdapterConfig(subgraph_type="norm-linear", mapping=norm_attn_mapping),
                AdapterConfig(subgraph_type="norm-linear", mapping=norm_moe_mapping),
                AdapterConfig(subgraph_type="ov", mapping=ov_mapping),
                AdapterConfig(subgraph_type="up-down", mapping=up_down_mapping),
            ])
        return adapter_config