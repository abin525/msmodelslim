"""TransformerAutoExtractor usage example."""
import pickle
from msmodelslim.core.graph.fast_ops_grapher import TransformerAutoExtractor

MODEL_PATH = "Qwen/Qwen3-0.6B"

extractor = TransformerAutoExtractor.create(model_path=MODEL_PATH)
graph = extractor.extract_dag()

dot_str = graph.format("dot")
with open("transformer_auto.dot", "w", encoding="utf-8") as f:
    f.write(dot_str)

with open("transformer_auto.pkl", "wb") as f:
    pickle.dump(graph, f)

print("Graph saved to transformer_auto.dot and transformer_auto.pkl")
