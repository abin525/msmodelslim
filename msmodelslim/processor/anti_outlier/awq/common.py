from dataclasses import dataclass

import torch

from msmodelslim.processor.anti_outlier.awq.best_scales_search import AWQSearcher
from msmodelslim.processor.anti_outlier.awq.intermediate_cache import IntermediateCache

@dataclass
class AWQConfig:
    """AWQ algorithm configuration.

    Attributes:
        version: Config version for dispatch.
        awq_searcher: The AWQSearcher instance to use for scale searching.
    """
    version: int
    awq_searcher: AWQSearcher


@dataclass
class AWQContext:
    """Runtime context carrying pre-collected statistics for AWQ.

    Attributes:
        act_mean: Per-channel activation mean tensor (absolute values).
        block_kwargs: Cached intermediate block kwargs for scale search.
    """
    act_mean: torch.Tensor
    block_kwargs: IntermediateCache