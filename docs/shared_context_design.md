# 共享上下文机制详细设计

本文基于当前上下文机制与 UT 用例，描述单/多进程共享上下文的设计与测试方案，并提供图示与接口说明。

## 1. Story 上下文（模块与服务交互）

目标：在单进程与多进程场景中提供统一的上下文访问方式，并支持跨进程共享命名空间数据。

### 1.1 内部模块交互

- `msmodelslim.core.context.base`
  - `Context` / `SharedContext` / `Namespace` / `SharedNamespace` 的实现与共享逻辑
- `msmodelslim.core.context.interface`
  - 抽象接口 `IContext` / `IContextFactory` / `INamespace` 与 `ContextManager`
- `msmodelslim.core.runner.dp_layer_wise_runner`
  - 多进程场景入口，传递共享容器给 worker
- `test/cases/core/context/test_context_factory.py`
  - 单/多进程场景的 UT 验证

### 1.2 外部服务与 SDK 交互

- `torch.multiprocessing.Manager().dict()`
  - 跨进程共享字典代理
- `torch.multiprocessing.spawn`
  - 多进程 worker 启动
- `torch.distributed`
  - 设备级分布式通信

### 1.3 模块关系图

```mermaid
flowchart LR
    A[ContextFactory] --> B[Context]
    A --> C[SharedContext]
    B --> D[Namespace]
    C --> E[SharedNamespace]
    C --> F[shared_namespaces]
    G[DPLayerWiseRunner] --> A
    G --> H[mp.spawn]
    H --> I[distributed_worker]
    I --> J[ContextManager]
```

## 2. 类图与依赖关系（base / interface）

### 2.1 类图

```mermaid
classDiagram
    class INamespace {
    }
    class Namespace {
        +state
        +debug
    }
    class SharedNamespace {
        +state
        +debug
    }
    class IContext {
    }
    class Context {
    }

    class SharedContext {
    }

    class ContextFactory {
    }
    class ContextManager {
    }

    Context ..|> IContext : 实现
    SharedContext --|> Context : 继承
    SharedContext --> SharedNamespace : 依赖
    Namespace ..|> INamespace : 实现
    SharedNamespace --|> Namespace : 继承
    Context --> Namespace : 依赖
    ContextFactory --> Context : 创建
    ContextFactory --> SharedContext : 创建
    ContextManager --> IContext : 管理
```

### 2.2 依赖说明

- `Context` 与 `SharedContext` 都依赖 `Namespace` / `SharedNamespace`
- `SharedContext` 依赖 `torch.multiprocessing.Manager` 生成共享容器
- `ContextManager` 依赖 `IContext`，用于生命周期管理
- `ContextFactory` 负责选择 `Context` 或 `SharedContext`
- `SharedNamespace` 继承自 `Namespace`，但使用 `manager.dict()` 作为底层存储

## 3. 功能点分解

### 3.1 单进程

- 创建 `Context`
- 创建命名空间 `create_namespace`
- 命名空间内进行 `state/debug` 数据读写

### 3.2 多进程

- 主进程创建共享容器 `manager.dict()`
- worker 通过 `ContextFactory.create(is_distributed=True, namespaces=shared)` 恢复上下文
- 两轮 worker：写入与读取检查
- 支持 `dict` 与 CPU tensor 的写入与校验

## 4. 实现设计

### 4.1 功能实现思路

- 单进程：直接使用本地 `dict`
- 多进程：
  1) 主进程创建共享 `namespaces`
  2) 共享容器通过 spawn 参数传递给 worker
  3) worker 使用 `ContextFactory` 恢复上下文并访问同一份共享数据

关键设计点：

- 共享容器必须来自同一 `Manager`
- 子命名空间的字典必须是 `manager.dict()` 或采用整体替换策略
- `Context` 仅负责容器访问，数据创建由工厂或调用方控制

### 4.2 对现有系统的影响

- 单进程逻辑不变
- 多进程场景新增共享容器传递逻辑
- 不改变外部调用接口，仅增强多进程一致性能力

## 5. 功能实现设计（时序）

### 5.1 单进程时序图（外部服务 -> Processor）

```mermaid
sequenceDiagram
    participant S as ExternalService
    participant CM as ContextManager
    participant Q as Processor
    participant F as ContextFactory
    participant C as Context
    participant N as Namespace

    S->>F: create(is_distributed=false)
    F-->>S: Context
    S->>CM: enter(ctx)
    Q->>CM: get_current_context()
    CM-->>Q: Context
    Q->>C: create_namespace("QuarotProcessor")
    C-->>Q: Namespace(QuarotProcessor)
    Q->>N: namespace["debug"]["key"]=value
    Q-->>N: 读取 ["debug"]["key"]
    S->>CM: exit()
```

### 5.2 多进程时序图（外部服务 -> Processor）

```mermaid
sequenceDiagram
    participant S as ExternalService
    participant CM as ContextManager
    participant F as ContextFactory
    participant C as Context
    participant M as SharedNamespace
    participant W as Worker

    S->>F: create(is_distributed=true)
    F-->>S: ctx
    S->>CM: enter(ctx)
    S->>M: get_namespaces()
    S->>W: spawn(namespaces)
    W->>F: create(is_distributed=true, namespaces)
    F-->>W: ctx
    W->>CM: enter(ctx)
    W->>CM: get_current_context()
    CM-->>W: Context
    W->>C: create_namespace("QuarotProcessor")
    W->>M: namespace["debug"]["key_a"]=value_a
    W->>CM: exit()
    S->>M: 读取 namespace["debug"]
    S->>CM: exit()
```

## 6. 接口描述

### 6.1 内部接口（base/interface）

#### `INamespace`（interface）

命名空间抽象接口，定义了命名空间的基本操作。

**方法说明：**
- `get(key: str, default: Any = None) -> Any`：获取指定 key 的值，不存在时返回 default
- `set(key: str, value: Any) -> None`：设置指定 key 的值
- `keys() -> Iterable[str]`：返回所有 key 的迭代器
- `delete(key: str) -> None`：删除指定 key
- `__getitem__(key: str) -> Any`：支持 `namespace[key]` 方式访问
- `__setitem__(key: str, value: Any) -> None`：支持 `namespace[key] = value` 方式设置
- `__delitem__(key: str) -> None`：支持 `del namespace[key]` 方式删除
- `__contains__(key: str) -> bool`：支持 `key in namespace` 检查
- `__iter__()`：支持迭代遍历所有 key
- `__len__() -> int`：返回命名空间中的 key 数量

#### `Namespace`（base）

单进程命名空间实现，使用普通字典存储数据。

**数据结构：**
- `_data: Dict[str, Any]`：内部数据字典，初始化时自动创建 `state` 和 `debug` 两个子字典

**方法说明：**
- `__init__(data: Optional[Dict[str, Any]] = None)`：初始化命名空间，创建 `state` 和 `debug` 子字典
- 所有方法继承自 `INamespace`，底层使用 `_data` 字典操作
- 所有读写操作都包含异常处理，捕获序列化错误并提示需要将 device tensor 转为 CPU

**使用示例：**
```python
namespace = Namespace()
namespace["state"]["model_path"] = "/path/to/model"
namespace["debug"]["step"] = 1
value = namespace.get("state", {}).get("model_path")
```

#### `SharedNamespace`（base）

多进程共享命名空间实现，继承自 `Namespace`，使用 `manager.dict()` 作为底层存储。

**数据结构：**
- `_data: manager.dict()`：共享字典代理，由 `torch.multiprocessing.Manager` 创建
- 初始化时 `state` 和 `debug` 也是 `manager.dict()` 类型

**方法说明：**
- `__init__(manager)`：接收 `Manager` 实例，创建共享字典
- 重写了 `get`、`set`、`__getitem__` 方法，保持与 `Namespace` 相同的接口
- 所有操作都会通过共享字典代理，实现跨进程数据同步

**注意事项：**
- 只能存储可序列化的对象（dict、CPU tensor、基本类型）
- 不能存储 device tensor，需要先转为 CPU
- 性能相比普通字典有开销，仅在多进程场景使用

#### `IContext`（interface）

上下文抽象接口，定义了上下文管理命名空间的基本操作。

**方法说明：**
- `get(key: str, default: Any = None) -> Any`：获取指定名称的 namespace，不存在时返回 default
- `create_namespace(key: str) -> Any`：创建并返回指定名称的 namespace
- `delete(key: str) -> None`：删除指定名称的 namespace
- `keys() -> Iterable[str]`：列出所有 namespace 名称
- `__getitem__(key: str) -> Any`：支持 `context[key]` 方式访问 namespace
- `__delitem__(key: str) -> None`：支持 `del context[key]` 方式删除 namespace
- `__contains__(key: str) -> bool`：支持 `key in context` 检查
- `__iter__()`：支持迭代遍历所有 namespace 名称
- `__len__() -> int`：返回 namespace 数量

#### `Context`（base）

单进程上下文实现，使用普通字典管理多个 `Namespace`。

**数据结构：**
- `_namespaces: Dict[str, Namespace]`：存储所有命名空间的字典

**方法说明：**
- `__init__()`：初始化空的命名空间字典
- `create_namespace(key: str) -> Namespace`：创建新的 `Namespace` 实例并存储
- `get(key: str, default: Any = None) -> Any`：从 `_namespaces` 获取 namespace
- `delete(key: str) -> None`：从 `_namespaces` 删除 namespace
- `keys() -> Iterable[str]`：返回所有 namespace 名称
- 支持字典式访问：`context["namespace_name"]`

**使用示例：**
```python
ctx = Context()
ns = ctx.create_namespace("processor")
ns["state"]["data"] = "value"
assert ctx["processor"]["state"]["data"] == "value"
```

#### `SharedContext`（base）

多进程共享上下文实现，继承自 `Context`，使用 `manager.dict()` 管理共享命名空间。

**数据结构：**
- `_namespaces: manager.dict()`：共享命名空间字典代理
- `_manager: mp.Manager`：多进程管理器实例

**方法说明：**
- `__init__(namespaces: Optional[Dict[str, SharedNamespace]] = None)`：
  - 如果 `namespaces` 为 `None`，创建新的 `Manager` 和共享字典
  - 如果 `namespaces` 不为 `None`，复用传入的共享字典（用于 worker 进程）
- `create_namespace(key: str) -> SharedNamespace`：创建新的 `SharedNamespace` 实例
- `get_namespaces() -> manager.dict()`：返回共享命名空间字典代理（用于传递给子进程）
- 其他方法继承自 `Context`，但操作的是共享字典

**使用示例：**
```python
# 主进程
factory = ContextFactory()
ctx = factory.create(is_distributed=True)
ns = ctx.create_namespace("processor")
shared_dict = ctx.get_namespaces()

# 子进程
ctx = factory.create(is_distributed=True, namespaces=shared_dict)
ns = ctx["processor"]  # 访问主进程创建的命名空间
```

#### `IContextFactory`（interface）

上下文工厂接口，定义了创建上下文的标准方法。

**方法说明：**
- `create(is_distributed: bool = False, shared_namespaces: Optional[Dict[str, SharedNamespace]] = None) -> IContext`：
  - `is_distributed=False`：创建单进程 `Context`
  - `is_distributed=True`：创建多进程 `SharedContext`
  - `shared_namespaces`：仅在多进程场景使用，传入共享字典代理

#### `ContextFactory`（base）

上下文工厂实现，根据参数创建不同类型的上下文。

**方法说明：**
- `create(is_distributed: bool = False, namespaces: Optional[Dict[str, SharedNamespace]] = None) -> IContext`：
  - 单进程：返回 `Context()` 实例
  - 多进程：返回 `SharedContext(namespaces=namespaces)` 实例

**使用示例：**
```python
factory = ContextFactory()
# 单进程
ctx = factory.create()
# 多进程主进程
ctx = factory.create(is_distributed=True)
# 多进程子进程
ctx = factory.create(is_distributed=True, namespaces=shared_dict)
```

#### `ContextManager`（interface）

上下文生命周期管理器，使用线程局部存储管理当前上下文。

**数据结构：**
- `_current: Optional[IContext]`：类变量，存储当前活跃的上下文（线程安全）

**方法说明：**
- `__init__(ctx: Optional[IContext] = None)`：初始化管理器，保存上下文引用
- `__enter__() -> IContext`：进入上下文，将上下文设置为当前上下文，返回上下文实例
- `__exit__(exc_type, exc_val, exc_tb) -> None`：退出上下文，恢复之前的上下文
- `get_current() -> Optional[IContext]`：类方法，获取当前活跃的上下文

**使用示例：**
```python
ctx = ContextFactory().create()
with ContextManager(ctx=ctx):
    current = get_current_context()  # 获取当前上下文
    current.create_namespace("test")
# 退出后，当前上下文被清除
```

**注意事项：**
- 支持嵌套上下文，退出时会恢复之前的上下文
- 使用类变量存储当前上下文，在多线程环境下需要注意线程安全

### 6.2 对外接口（调用方视角）

#### 单进程调用

- `ctx = ContextFactory().create()`
- `ctx.create_namespace("quarot")`
- `with ContextManager(ctx=ctx): ...`

#### 多进程调用

**主进程：**
```python
factory = ContextFactory()
parent_ctx = factory.create(is_distributed=True)
with ContextManager(ctx=parent_ctx):
    parent_ctx.create_namespace("quarot")
    shared_namespaces = parent_ctx.get_namespaces()
    # 传递给子进程
    spawn_worker(shared_namespaces)
```

**Worker 进程：**
```python
def worker_func(shared_namespaces):
    factory = ContextFactory()
    worker_ctx = factory.create(is_distributed=True, namespaces=shared_namespaces)
    with ContextManager(ctx=worker_ctx):
        # 访问主进程创建的命名空间
        ns = worker_ctx["quarot"]
        ns["debug"]["key"] = "value"
```

#### 对外接口边界

- 外部业务不直接接触 `manager`，只在多进程入口层传递 `namespaces` proxy

## 7. 代码设计

### 7.1 文件结构

```mermaid
flowchart LR
    A[msmodelslim/core/context] --> B[base.py]
    A --> C[interface.py]
    D[msmodelslim/core/runner] --> E[dp_layer_wise_runner.py]
    F[test/cases/core/context] --> G[test_context_factory.py]
```

### 7.2 核心类实现细节

#### `Namespace` 实现细节

- **初始化**：自动创建 `state` 和 `debug` 两个子字典，用于区分状态数据和调试数据
- **异常处理**：所有读写操作都包装了 try-except，捕获序列化错误并给出明确提示
- **字典接口**：实现了完整的字典接口（`__getitem__`、`__setitem__`、`__delitem__` 等），使用方式与普通字典一致

#### `SharedNamespace` 实现细节

- **继承关系**：继承自 `Namespace`，复用大部分逻辑，仅替换底层存储
- **共享字典**：`_data`、`_data["state"]`、`_data["debug"]` 都是 `manager.dict()` 类型
- **序列化限制**：只能存储可序列化的对象，device tensor 需要先转为 CPU

#### `Context` 实现细节

- **命名空间管理**：使用普通字典 `_namespaces` 存储命名空间实例
- **懒加载**：命名空间在调用 `create_namespace` 时创建
- **字典接口**：实现了完整的字典接口，可以直接通过 `context[key]` 访问命名空间

#### `SharedContext` 实现细节

- **继承关系**：继承自 `Context`，复用命名空间管理逻辑
- **共享机制**：
  - 主进程：创建新的 `Manager` 和共享字典
  - Worker 进程：复用主进程传递的共享字典，不创建新的 `Manager`
- **命名空间创建**：`create_namespace` 创建的是 `SharedNamespace` 实例
- **容器传递**：通过 `get_namespaces()` 返回共享字典代理，传递给子进程

#### `ContextFactory` 实现细节

- **工厂模式**：根据 `is_distributed` 参数选择创建不同的上下文类型
- **参数传递**：多进程场景下，`namespaces` 参数用于传递共享字典代理
- **统一接口**：无论单进程还是多进程，都返回 `IContext` 接口，调用方式一致

#### `ContextManager` 实现细节

- **线程局部存储**：使用类变量 `_current` 存储当前上下文
- **嵌套支持**：通过 `_previous` 保存之前的上下文，支持嵌套使用
- **上下文切换**：`__enter__` 时设置当前上下文，`__exit__` 时恢复之前的上下文

## 8. 测试设计（计划）

### 8.1 测试范围

- 单进程：命名空间创建与读写
- 多进程：写入/读取一致性、同字段与不同字段写入
- `dict` 与 CPU tensor 写入与校验

### 8.2 测试用例

- `test_context_factory_single_process`
- `test_context_factory_multi_process_full_context`

## 9. 单元设计（覆盖点）

- `create_namespace` 行为
- 共享容器复用机制
- 子进程恢复上下文
- 多进程写入/读取一致性
- 复杂对象（`dict`、CPU tensor）读写

## 10. 接口测试设计

### 10.1 必选字段

- 分布式 `namespaces` 必须为 `manager.dict()` 代理

### 10.2 可选字段

- 命名空间内部可接受 `dict`、CPU tensor、普通标量

## 11. 业务场景设计

- 分布式量化：worker 写入统计与调试信息，主进程汇总
- 多卡模型处理：多进程共享中间状态与调试信息

## 12. 异常测试

- 共享容器使用普通 `dict`：跨进程不可见
- 非 CPU tensor 写入：序列化失败
- 传递 `ctx` 实例给子进程：pickle 失败

## 13. 单进程/多进程上下文调用设计

### 13.1 单进程

```mermaid
sequenceDiagram
    participant App
    participant Factory
    participant Context
    participant Namespace

    App->>Factory: create(is_distributed=False)
    Factory-->>App: Context
    App->>Context: create_namespace("quarot")
    Context-->>App: Namespace
    App->>Namespace: state/debug 读写
```

### 13.2 多进程

```mermaid
sequenceDiagram
    participant Parent
    participant Factory
    participant Manager
    participant Worker

    Parent->>Factory: create(is_distributed=True)
    Factory->>Manager: manager.dict()
    Parent->>Worker: spawn(namespaces)
    Worker->>Factory: create(is_distributed=True, namespaces)
    Factory-->>Worker: SharedContext
    Worker->>Manager: 写入/读取 namespace
    Parent->>Manager: 读取最终结果
```
