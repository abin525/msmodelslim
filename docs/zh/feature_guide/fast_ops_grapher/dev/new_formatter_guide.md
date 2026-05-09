# 新增 Formatter 开发指南

Formatter 负责将 `ComputationGraph` 格式化为特定输出格式（如 DOT、JSON 等）。

## 注册机制

格式化器管理器维护一个全局注册表 `_formatters`。

### register_formatter（装饰器）

```python
@register_formatter("my_format")
def my_formatter(graph: ComputationGraph) -> str:
```

用 `@register_formatter(format_preset)` 装饰格式化函数，将其注册到管理器。

### format_graph（调用入口）

```python
format_graph(format_preset: str, graph: ComputationGraph) -> str
```

根据 `format_preset` 查找已注册的格式化函数并执行。

## 格式化函数规范

### 函数签名

```python
def my_formatter(graph: ComputationGraph) -> str:
```

### 可用数据

通过 `ComputationGraph` 的接口访问图内容：`iter_nodes()`、`iter_edges()`、`get_node()` 等。
