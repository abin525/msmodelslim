# 新增 Extractor 开发指南

新增 Extractor 需要继承 `BaseExtractor`，并实现必须的抽象方法。

## 必须重写的方法

### create（静态方法 + 工厂方法）

```python
@staticmethod
def create(*args, **kwargs) -> 'MyExtractor':
```

工厂方法，创建 Extractor 实例。

### target_module（属性）

```python
@property
def target_module(self) -> torch.nn.Module:
```

返回要提取计算图的 PyTorch 模型。

### dummy_inputs（属性）

```python
@property
def dummy_inputs(self) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
```

返回用于执行模型的虚拟输入数据，格式为 `(args, kwargs)`。

## 可选重写的方法

### _extract_raw_dag

执行模型并提取原始计算图。

### _post_process_dag

对原始计算图做后处理。默认实现会移除装饰性算子节点。
