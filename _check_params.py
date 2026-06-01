import sys

sys.path.insert(0, r"d:\project\spec_code\msmodelslim_sy")
from msmodelslim.model.qwen3_5_moe.moe_utils import Qwen3_5MoeSparseMoeBlockWithMLP


class C:
    hidden_size = 64
    num_experts = 2
    moe_intermediate_size = 16
    shared_expert_intermediate_size = 16
    hidden_act = "silu"
    num_experts_per_tok = 2


m = Qwen3_5MoeSparseMoeBlockWithMLP(C())
for n, _ in m.named_parameters():
    if "experts" in n:
        print(n)
