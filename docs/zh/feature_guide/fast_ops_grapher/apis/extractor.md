# Extractor API

Extractor 负责从 PyTorch 模型中提取计算图，返回 `ComputationGraph` 对象。提供三种实现，适用于不同的模型类型和使用场景。

## 核心接口

### create（工厂方法）

每个 Extractor 都提供 `create` 静态方法来创建实例。不同 Extractor 的 `create` 参数不同，取决于模型类型。

### extract_dag

```python
graph: ComputationGraph = extractor.extract_dag()
```

提取计算图的主方法，会执行模型并捕获算子调用，构建原始计算图并进行简化。

返回的 `ComputationGraph` 可直接用于遍历和分析。

## NativeModuleExtractor

从任意 PyTorch `nn.Module` 中提取计算图。适用于任意用户自己编写的模型或非 Transformers 库的模型。

### 使用方式

```python
from msmodelslim.core.graph.fast_ops_grapher import NativeModuleExtractor

extractor = NativeModuleExtractor.create(
    module=my_model,
    args=(input_tensor,),
    kwargs={},
)
graph = extractor.extract_dag()
```

用户需要手动提供模型的输入数据（`args` 和 `kwargs`），Extractor 会用这些输入执行一次 forward 来捕获计算图。

## TransformerExtractor

从 HuggingFace Transformers 模型中提取计算图。需要用户提前加载好模型和 Tokenizer。

### 使用方式

```python
from msmodelslim.core.graph.fast_ops_grapher import TransformerExtractor

extractor = TransformerExtractor.create(
    model=model,
    tokenizer=tokenizer,
)
graph = extractor.extract_dag()
```

## TransformerAutoExtractor

从模型路径自动加载 HuggingFace Transformers 模型并提取计算图。是 `TransformerExtractor` 的便捷封装。

### 使用方式

```python
from msmodelslim.core.graph.fast_ops_grapher import TransformerAutoExtractor

extractor = TransformerAutoExtractor.create(
    model_path="meta-llama/Llama-2-7b-hf",
    trust_remote_code=False,
)
graph = extractor.extract_dag()
```
