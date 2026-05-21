from msmodelslim.ir.qal import QABCRegistry, QDType, QParam, QStorage
from msmodelslim.utils.logging import logger_setter
from .auto import AutoPValuesQuant
from .const import int8_per_head_sym, int8_per_tensor_sym, int8_per_tensor_asym
import torch
from torch import nn


@QABCRegistry.multi_register(
    dispatch_key=[
        int8_per_head_sym,
        int8_per_tensor_sym,
        int8_per_tensor_asym
    ],
    abc_type=AutoPValuesQuant
)
@logger_setter()
class PValuesQuant(AutoPValuesQuant):

    def __init__(self, x_q_param: QParam):
        super(PValuesQuant, self).__init__()
        self.x_q_scheme = x_q_param.scheme
        self.scale = nn.Parameter(x_q_param.ext.get('scale'), requires_grad=False)
        self.offset = nn.Parameter(x_q_param.ext.get('offset'), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
