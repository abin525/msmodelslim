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
    GLM4.5 模型量化适配层 - 完整修正版
    """

    # --- 核心修正：实现基类要求的抽象方法 ---
    def get_model_type(self) -> str:
        """对应命令行参数 --model_type，必须与输入一致"""
        return "GLM-4.5"

    def get_model_pedigree(self) -> str:
        """定义模型血缘系列，框架内部逻辑使用"""
        return "glm"
    # ------------------------------------

    # 1) 数据预处理：校准前确保 Tokenizer 加载
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        self.init_model(device)
        return self._get_tokenized_data(dataset, device)

    # 2) 模型初始化：加载模型与 Tokenizer
    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        if not isinstance(self.tokenizer, AutoTokenizer):
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=self.trust_remote_code,
                padding_side="left",
                truncation_side="left"
            )
        return self._load_model(device)

    # 3) 模型切段遍历
    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        yield from generated_decoder_layer_visit_func(model)

    # 4) 前向推理切段
    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        yield from transformers_generated_forward_func(model, inputs)

    # 5) KV cache 开关
    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        return self._enable_kv_cache(model, need_kv_cache)

    # 6) ModelInfoInterface：提供元数据（根据你的 config.json 定制）
    def get_model_info(self) -> dict:
        if self.config is None:
            raise ValueError("Model config is missing. Ensure init_model is called.")
            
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

    # 7) IterSmooth：平滑量化映射（针对 GLM-4.5 MoE 结构）
    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        adapter_config: List[AdapterConfig] = []
        for layer_idx in range(self.config.num_hidden_layers):
            # Attention 映射：Norm -> Q/K/V
            norm_attn_mapping = MappingConfig(
                source=f"model.layers.{layer_idx}.input_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.self_attn.q_proj",
                    f"model.layers.{layer_idx}.self_attn.k_proj",
                    f"model.layers.{layer_idx}.self_attn.v_proj",
                ],
            )
            
            # MLP 映射：Norm -> Shared Experts (MoE 路径)
            norm_moe_mapping = MappingConfig(
                source=f"model.layers.{layer_idx}.post_attention_layernorm",
                targets=[
                    f"model.layers.{layer_idx}.mlp.shared_experts.gate_proj",
                    f"model.layers.{layer_idx}.mlp.shared_experts.up_proj",
                ],
            )
            
            # OV 映射：V -> O
            ov_mapping = MappingConfig(
                source=f"model.layers.{layer_idx}.self_attn.v_proj",
                targets=[f"model.layers.{layer_idx}.self_attn.o_proj"]
            )
            
            # Up-Down 映射：Up -> Down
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
        