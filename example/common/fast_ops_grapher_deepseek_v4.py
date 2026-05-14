"""DeepSeek V4 fast_ops_grapher example."""
import pickle
import torch
import torch_npu
from msmodelslim.core.graph.fast_ops_grapher import NativeModuleExtractor
from msmodelslim.model.deepseek_v4.model import ModelArgs, Transformer

torch.set_default_device('npu')
model_args = ModelArgs(
    num_hidden_layers=5,  # Reduce to first 5 layers to cover various intra-layer and inter-layer patterns
    dim=512,              # Reduce model size to lower device memory usage and speed up extraction
    moe_inter_dim=256,    # Reduce model size to lower device memory usage and speed up extraction
)

model = Transformer(model_args).eval()
print(f'{model=}')

x = torch.randint(0, model_args.vocab_size, (1, 1)).npu()
extractor = NativeModuleExtractor.create(model, args=(x,), kwargs={})

graph = extractor.extract_dag()

with open("deepseek_v4.dot", "w", encoding="utf-8") as f:
    dot_str = graph.format("dot")
    f.write(dot_str)
with open("deepseek_v4.pkl", "wb") as f:
    pickle.dump(graph, f)

print("Graph saved to deepseek_v4.dot and deepseek_v4.pkl")
