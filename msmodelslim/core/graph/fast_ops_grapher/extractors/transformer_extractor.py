"""transformer_extractor.py 定义了 TransformerExtractor 类，用于从 transformers 库的模型中提取计算图。"""
from typing import Any, Tuple, Dict
import torch
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph.fast_ops_grapher.extractors.base_extractor import BaseExtractor


class TransformerExtractor(BaseExtractor):
    """TransformerExtractor 用于从 transformers 库的模型中提取计算图。"""

    def __init__(self, model, tokenizer):
        self._model = model
        self._tokenizer = tokenizer

    @staticmethod
    def create(model, tokenizer) -> 'TransformerExtractor':
        return TransformerExtractor(model, tokenizer)

    @property
    def target_module(self):
        return self._model

    @property
    def dummy_inputs(self) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        inputs = self._tokenizer(".", return_tensors="pt")
        target_device = next(self._model.parameters()).device
        inputs = {k: v.to(target_device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        kwargs = {
            'use_cache': False
        }
        return ((), inputs | kwargs)


class TransformerAutoExtractor(TransformerExtractor):
    """TransformerAutoExtractor 用于从模型路径加载AutoModel并提取计算图。"""
    @staticmethod
    def create(model_path, trust_remote_code=False, device=DeviceType.CPU) -> 'TransformerExtractor':
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        with torch.device(device):
            model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        return TransformerExtractor(model, tokenizer)
