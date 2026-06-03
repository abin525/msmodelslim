from abc import ABC, abstractmethod
from typing import Tuple, Any
import torch
from torch import nn
from msmodelslim.utils.exception import UnsupportedError


class PValuesQuantInterface(ABC):

    @abstractmethod
    def is_attention_output_supported(self) -> bool:
        raise UnsupportedError(
            "This model does not support attention outputs.",
            action="Please implement is_attention_output_supported in PValuesQuantInterface"
        )

    @abstractmethod
    def get_attention(self, decoder_module: nn.Module) -> nn.Module:
        del decoder_module
        raise UnsupportedError(
            "This model does not support obtaining attention name by decoder block.",
            action="Please implement get_attention in PValuesQuantInterface."
        )

    @abstractmethod
    def get_attention_weights_from_output(self, attn_output: Tuple[Any, ...]) -> torch.Tensor:
        del attn_output
        raise UnsupportedError(
            "This model does not support extraction of attention weights from its outputs.",
            action="Please implement get_attention_weights_from_output in PValuesQuantInterface."
        )