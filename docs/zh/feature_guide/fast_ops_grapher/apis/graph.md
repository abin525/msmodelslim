# 计算图结构 API

计算图由三个核心类组成：`ComputationGraph`、`GraphNode`、`GraphEdge`，它们分别对应图、节点和边。节点代表算子，边代表 Tensor 数据流。

## 导入方式

```python
from msmodelslim.core.graph.fast_ops_grapher import ComputationGraph, TensorInfo, OperatorRecord
from msmodelslim.core.graph.fast_ops_grapher.exec_observer.exec_dag import GraphNode, GraphEdge
```

## 数据类

### TensorInfo

记录 Tensor 的元信息，可通过 `GraphEdge.tensor` 或 `OperatorRecord.inputs/outputs` 获取。

| 属性 | 类型 | 说明 |
|------|------|------|
| `id` | `int` | Tensor 的唯一标识 |
| `varname` | `str` | Tensor 的变量名 |
| `dtype` | `torch.dtype` | 数据类型 |
| `shape` | `torch.Size` | 形状 |

### OperatorRecord

记录一次算子执行的完整信息，通过 `GraphNode.operator` 获取。

| 属性 | 类型 | 说明 |
|------|------|------|
| `op_name` | `str` | 算子名称 |
| `inputs` | `List[TensorInfo]` | 输入 Tensor 列表 |
| `outputs` | `List[TensorInfo]` | 输出 Tensor 列表 |
| `traceback` | `List[Dict]` | 调用栈信息 |

## ComputationGraph

计算图，继承自 `networkx.DiGraph`。管理所有 `GraphNode` 和 `GraphEdge`。

### 遍历节点和边

```python
graph: ComputationGraph = extractor.extract_dag()

for node in graph.iter_nodes():
    print(node.operator.op_name)

for edge in graph.iter_edges():
    print(edge.tensor.varname, edge.tensor.shape)
```

### 导出格式化输出

```python
dot_str = graph.format("dot")
```

## GraphNode

图节点，代表一个算子。

### 节点导航

```python
successors = node.get_successors()
predecessors = node.get_predecessors()
out_edges = node.get_outgoing_edges()
in_edges = node.get_incoming_edges()
```

## GraphEdge

图边，代表节点间的 Tensor 数据流。

### 边的端点

```python
source_node = edge.get_source_node()
target_node = edge.get_target_node()
```
