"""TransformerExtractor usage example."""
import pickle
import torch
import torch_npu
from transformers import AutoTokenizer, AutoModelForCausalLM
from msmodelslim.core.graph.fast_ops_grapher import TransformerExtractor

MODEL_PATH = "Qwen/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH).npu()

extractor = TransformerExtractor.create(model=model, tokenizer=tokenizer)
graph = extractor.extract_dag()

dot_str = graph.format("dot")
with open("transformer.dot", "w", encoding="utf-8") as f:
    f.write(dot_str)

with open("transformer.pkl", "wb") as f:
    pickle.dump(graph, f)

print("Graph saved to transformer.dot and transformer.pkl")
