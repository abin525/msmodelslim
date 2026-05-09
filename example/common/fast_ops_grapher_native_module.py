"""NativeModuleExtractor usage example."""
import pickle
import torch
import torch_npu
from torch import nn
from msmodelslim.core.graph.fast_ops_grapher import NativeModuleExtractor


class SimpleModel(nn.Module):
    """A simple two-layer linear model for demonstration."""

    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(10, 20)
        self.linear2 = nn.Linear(20, 5)

    def forward(self, x):
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.linear2(x)
        return x


model = SimpleModel().npu()
input_tensor = torch.randn(1, 10).npu()

extractor = NativeModuleExtractor.create(model, args=(input_tensor,), kwargs={})
graph = extractor.extract_dag()

dot_str = graph.format("dot")
with open("native_module.dot", "w", encoding="utf-8") as f:
    f.write(dot_str)

with open("native_module.pkl", "wb") as f:
    pickle.dump(graph, f)

print("Graph saved to native_module.dot and native_module.pkl")
