# 共享上下文机制设计文档

本文档基于当前上下文机制的实现与测试用例，描述单进程和多进程场景下的上下文设计与实现方案。

## 1. 业务上下文（模块与服务交互）

**目标**：在单进程和多进程场景中提供统一的上下文访问模式，支持跨进程命名空间数据共享。

### 1.1 内部模块交互

- `msmodelslim.core.context.base`
  - `Context` / `SharedContext` / `Namespace` / `SharedNamespace` 的实现与共享逻辑
- `msmodelslim.core.context.interface`
  - 抽象接口 `IContext` / `IContextFactory` / `INamespace` 和 `ContextManager`
- `msmodelslim.core.runner.dp_layer_wise_runner`
  - 多进程场景入口，传递共享容器给 worker
- `test/cases/core/context/test_context_factory.py`
  - 单/多进程场景的单元测试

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
    A[LocalContextFactory] --> B[Context]
    C[SharedContextFactory] --> D[SharedContext]
    B --> E[Namespace]
    D --> F[SharedNamespace]
    D --> G[shared_namespaces]
    H[DPLayerWiseRunner] --> C
    H --> I[mp.spawn]
    I --> J[distributed_worker]
    J --> K[ContextManager]
```

## 2. 类图与依赖关系（base / interface）

### 2.1 类图

```mermaid
classDiagram
    class INamespace {
        <<interface>>
        +get(key, default)
        +set(key, value)
        +keys()
        +delete(key)
    }
    class Namespace {
        -_data: Dict
        +state: Dict
        +debug: Dict
    }
    class SharedNamespace {
        -_data: manager.dict()
        +state: manager.dict()
        +debug: manager.dict()
    }
    class IContext {
        <<interface>>
        +create_namespace(key)
        +get(key, default)
        +delete(key)
    }
    class Context {
        -_namespaces: Dict[str, Namespace]
    }
    class SharedContext {
        -_manager: SyncManager
        -_config: SharedContextConfig
        -_namespaces: Dict[str, SharedNamespace]
        +get_connection_info()
    }
    class IContextFactory {
        <<interface>>
        +create() IContext
    }
    class LocalContextFactory {
        +create() Context
    }
    class SharedContextFactory {
        +create() SharedContext
        +create_from_config(config)$ SharedContext
    }
    class ContextManager {
        +_current: IContext
        +__enter__()
        +__exit__()
    }

    Namespace ..|> INamespace : 实现
    SharedNamespace --|> Namespace : 继承
    Context ..|> IContext : 实现
    SharedContext --|> Context : 继承
    SharedContext --> SharedNamespace : 使用
    Context --> Namespace : 使用
    LocalContextFactory ..|> IContextFactory : 实现
    SharedContextFactory ..|> IContextFactory : 实现
    ContextManager --> IContext : 管理
```

### 2.2 依赖说明

- `Context` 和 `SharedContext` 都依赖 `Namespace` / `SharedNamespace`
- `SharedContext` 依赖 `torch.multiprocessing.Manager` 创建共享容器
- `ContextManager` 依赖 `IContext` 进行生命周期管理
- `LocalContextFactory` 创建 `Context` 实例
- `SharedContextFactory` 创建 `SharedContext` 实例
- `SharedNamespace` 继承自 `Namespace`，但使用 `manager.dict()` 作为底层存储

## 3. 功能点分解

### 3.1 单进程

- 使用 `LocalContextFactory` 创建 `Context`
- 通过 `create_namespace` 创建命名空间
- 在命名空间内进行 `state/debug` 数据读写

### 3.2 多进程

- 主进程使用 `SharedContextFactory().create()` 创建共享上下文
- 主进程通过 `get_connection_info()` 获取连接信息
- 子进程使用 `SharedContextFactory.create_from_config(config)` 重连
- 两轮 worker：写入与读取验证
- 支持 `dict` 和 CPU tensor 的写入与读取操作

## 4. 实现设计

### 4.1 功能实现思路

- **单进程**：直接使用本地 `dict`
- **多进程**：
  1) 主进程使用 `SharedContextFactory().create()` 创建共享上下文
  2) 主进程通过 `get_connection_info()` 获取 `SharedContextConfig`
  3) 配置通过 spawn 参数传递给子进程
  4) 子进程使用 `SharedContextFactory.create_from_config(config)` 重连
  5) 所有进程通过 `manager.dict()` 代理访问同一份共享数据

**关键设计点：**

- 共享容器必须来自同一个 `Manager`
- 子命名空间的字典必须是 `manager.dict()` 或采用整体替换策略
- `Context` 仅负责容器访问；数据创建由工厂或调用方控制
- 工厂是**无状态的** - 所有必要信息在方法调用时提供

#### 4.1.1 Manager 通信机制流程图

当前实现基于 `torch.multiprocessing.Manager()` 机制，核心通信流程如下：

```mermaid
flowchart LR
    subgraph Process1["进程 1"]
        A1[DictProxy]
        B1[序列化<br/>pickle.dumps]
        A1 -->|1. 写入数据| B1
    end
    
    subgraph ManagerServer["Manager Server 进程"]
        C[共享字典<br/>实际存储]
        D[序列化/反序列化<br/>处理]
    end
    
    subgraph Process2["进程 2"]
        A2[DictProxy]
        B2[反序列化<br/>pickle.loads]
        A2 -->|4. 读取数据| B2
    end
    
    B1 -->|2. 通过 Socket/Pipe<br/>发送序列化数据| D
    D -->|3. 存储到共享字典| C
    C -->|5. 通过 Socket/Pipe<br/>返回序列化数据| D
    D -->|6. 返回数据| B2
    
    style ManagerServer fill:#e1f5ff
    style C fill:#fff4e1
    style D fill:#fff4e1
```

**通信机制说明：**

1. **架构**：
   - `mp.Manager()` 启动独立的 Manager Server 进程，维护共享字典的实际存储
   - 各进程通过 `DictProxy` 代理对象访问共享数据
   - 所有操作通过 Socket/Pipe 与 Manager Server 通信

2. **数据写入流程**：
   - 进程调用 `DictProxy[key] = value`
   - `DictProxy` 将数据序列化（pickle）后通过 Socket 发送给 Manager Server
   - Manager Server 反序列化数据并存储到共享字典

3. **数据读取流程**：
   - 进程调用 `value = DictProxy[key]`
   - `DictProxy` 通过 Socket 向 Manager Server 请求数据
   - Manager Server 从共享字典读取数据，序列化后返回
   - 进程端反序列化得到数据

4. **连接方式**：
   - Manager Server 监听地址（Unix Socket/TCP Socket）
   - 主进程创建 Manager 时获得 `address` 和 `authkey`
   - 子进程通过 `address` + `authkey` 连接到同一个 Manager Server

#### 4.1.2 当前方案优缺点分析

**优点：**
- ✅ **通用性强**：支持任意可序列化的 Python 对象，无需预定义数据结构
- ✅ **实现简单**：Python 标准库原生支持，API 与普通字典一致
- ✅ **跨平台**：支持 Unix/Linux、Windows、macOS，自动选择 IPC 机制
- ✅ **安全性**：通过 `authkey` 身份验证，进程间隔离
- ✅ **动态性**：支持运行时动态创建命名空间和添加数据

**缺点：**
- ❌ **性能开销大**：每次读写都需要序列化/反序列化和进程间通信（ms 级延迟）
- ❌ **内存占用高**：Manager Server 进程额外开销，大对象内存可能翻倍
- ❌ **类型限制**：只能存储可序列化对象，不能存储 device tensor（需先转 CPU）
- ❌ **扩展性差**：Manager Server 是单点瓶颈，不适合高频读写和跨机器场景

**适用场景：**
- ✅ 适合：共享配置/元数据等小数据、低频读写、复杂异构数据结构
- ❌ 不适合：大规模张量频繁读写、高性能要求、零拷贝需求

### 4.2 对现有系统的影响

- 单进程逻辑保持不变
- 多进程场景新增共享容器传递逻辑
- 外部调用接口保持不变，仅增强多进程一致性能力

## 5. 功能实现设计（时序）

### 5.1 单进程时序图

```mermaid
sequenceDiagram
    participant S as ExternalService
    participant CM as ContextManager
    participant Q as Processor
    participant F as LocalContextFactory
    participant C as Context
    participant N as Namespace

    S->>F: create()
    F-->>S: Context
    S->>CM: enter(ctx)
    Q->>CM: get_current_context()
    CM-->>Q: Context
    Q->>C: create_namespace("QuarotProcessor")
    C-->>Q: Namespace(QuarotProcessor)
    Q->>N: namespace["debug"]["key"]=value
    Q->>N: read ["debug"]["key"]
    S->>CM: exit()
```

### 5.2 多进程时序图

```mermaid
sequenceDiagram
    participant S as ExternalService
    participant CM as ContextManager
    participant F as SharedContextFactory
    participant C as SharedContext
    participant M as Manager
    participant W as Worker

    Note over S,F: 【差异1】使用 SharedContextFactory 而非 LocalContextFactory
    S->>F: create()
    Note over F,M: 【差异2】需要创建 Manager 实例
    F->>M: Manager()
    F-->>S: SharedContext
    S->>CM: enter(ctx)
    S->>C: create_namespace("quarot")
    Note over S,C: 【差异3】需要获取连接信息用于子进程重连
    S->>C: get_connection_info()
    C-->>S: SharedContextConfig
    Note over S,W: 【差异4】通过 spawn 启动子进程并传递配置
    S->>W: spawn(config)
    Note over W,F: 【差异5】子进程使用静态方法 create_from_config 重连
    W->>F: create_from_config(config)
    Note over F,M: 【差异6】子进程连接到主进程的 Manager
    F->>M: SyncManager.connect()
    F-->>W: SharedContext
    W->>CM: enter(ctx)
    W->>CM: get_current_context()
    CM-->>W: SharedContext
    W->>C: create_namespace("worker_ns")
    Note over W,C: 【差异7】子进程写入的数据通过 Manager 共享
    W->>C: namespace["debug"]["key_a"]=value_a
    W->>CM: exit()
    Note over S,C: 【差异8】主进程可以读取子进程写入的共享数据
    S->>C: read namespace["debug"]
    S->>CM: exit()
```

**多进程与单进程的主要差异说明：**

1. **【差异1】工厂类型不同**
   - 单进程：使用 `LocalContextFactory`
   - 多进程：使用 `SharedContextFactory`

2. **【差异2】需要创建 Manager**
   - 多进程场景必须创建 `torch.multiprocessing.Manager()` 实例
   - Manager 负责创建和管理跨进程共享的字典代理

3. **【差异3】需要获取连接信息**
   - 主进程调用 `get_connection_info()` 获取 `SharedContextConfig`
   - 配置包含 `address` 和 `authkey`，用于子进程重连

4. **【差异4】需要 spawn 子进程**
   - 通过 `torch.multiprocessing.spawn()` 启动子进程
   - 将 `SharedContextConfig` 作为参数传递给子进程

5. **【差异5】子进程重连机制**
   - 子进程使用静态方法 `SharedContextFactory.create_from_config(config)` 重连
   - 不需要创建新的 Manager，而是连接到主进程的 Manager

6. **【差异6】Manager 连接**
   - 子进程通过 `SyncManager.connect()` 连接到主进程的 Manager
   - 所有进程共享同一个 Manager 管理的共享字典

7. **【差异7】数据共享机制**
   - 子进程写入的数据存储在 `manager.dict()` 代理中
   - 数据自动同步到主进程和其他子进程

8. **【差异8】跨进程数据读取**
   - 主进程可以直接读取子进程写入的共享数据
   - 所有进程看到的是同一份数据，实现真正的数据共享

## 6. 接口描述

### 6.1 内部接口（base/interface）

#### `INamespace`（interface）

命名空间抽象接口（类似字典的容器）。

**方法说明：**
- `get(key: str, default: Any = None) -> Any`：根据 key 获取值，不存在时返回 default
- `set(key: str, value: Any) -> None`：根据 key 设置值
- `keys() -> Iterable[str]`：返回所有 key 的迭代器
- `delete(key: str) -> None`：删除 key
- `__getitem__(key: str) -> Any`：支持 `namespace[key]` 方式访问
- `__setitem__(key: str, value: Any) -> None`：支持 `namespace[key] = value` 方式设置
- `__delitem__(key: str) -> None`：支持 `del namespace[key]` 方式删除
- `__contains__(key: str) -> bool`：支持 `key in namespace` 检查
- `__iter__()`：支持迭代遍历所有 key
- `__len__() -> int`：返回 key 数量
- `__repr__() -> str`：返回字符串表示

#### `Namespace`（base）

单进程命名空间实现，使用普通字典。

**数据结构：**
- `_data: Dict[str, Any]`：内部数据字典，初始化时自动创建 `state` 和 `debug` 两个子字典

**方法说明：**
- `__init__()`：初始化命名空间，创建 `state` 和 `debug` 子字典
- 所有方法继承自 `INamespace`，底层操作使用 `_data` 字典
- `__getitem__` 在 key 不存在时抛出 `KeyError` 并附带描述性消息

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
- `_data: manager.dict()`：由 `torch.multiprocessing.Manager` 创建的共享字典代理
- `state` 和 `debug` 在初始化时也是 `manager.dict()` 类型

**方法说明：**
- `__init__(manager: SyncManager)`：接收 `Manager` 实例，创建共享字典
- 重写了 `get`、`set`、`__getitem__` 方法以处理序列化异常
- 所有操作都通过共享字典代理，实现跨进程数据同步

**注意事项：**
- 只能存储可序列化的对象（dict、CPU tensor、基本类型）
- 不能存储 device tensor，必须先转为 CPU
- 相比普通字典有性能开销，仅在多进程场景使用
- 序列化失败时抛出 `RuntimeError` 并附带描述性消息

#### `IContext`（interface）

上下文抽象接口（管理多个命名空间）。

**方法说明：**
- `get(key: str, default: Any = None) -> Any`：根据 key 获取命名空间，不存在时返回 default
- `create_namespace(key: str) -> INamespace`：创建并返回指定 key 的命名空间
- `delete(key: str) -> None`：根据 key 删除命名空间
- `keys() -> Iterable[str]`：列出所有命名空间 key
- `__getitem__(key: str) -> INamespace`：支持 `context[key]` 方式访问
- `__delitem__(key: str) -> None`：支持 `del context[key]` 方式删除
- `__contains__(key: str) -> bool`：支持 `key in context` 检查
- `__iter__()`：支持迭代遍历所有命名空间 key
- `__len__() -> int`：返回命名空间数量

#### `Context`（base）

单进程上下文实现，使用普通字典管理多个 `Namespace` 实例。

**数据结构：**
- `_namespaces: Dict[str, Namespace]`：存储所有命名空间实例的字典

**方法说明：**
- `__init__()`：初始化空的命名空间字典
- `create_namespace(key: str) -> Namespace`：创建新的 `Namespace` 实例并存储
- `get(key: str, default: Any = None) -> Any`：从 `_namespaces` 获取命名空间
- `delete(key: str) -> None`：从 `_namespaces` 删除命名空间
- `keys() -> Iterable[str]`：返回所有命名空间名称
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
- `_namespaces: Dict[str, SharedNamespace]`：共享命名空间字典（来自 config）
- `_manager: Optional[SyncManager]`：多进程管理器实例
- `_config: SharedContextConfig`：包含连接信息的配置

**方法说明：**
- `__init__(config: SharedContextConfig, manager: Optional[SyncManager] = None)`：
  - 主进程：提供 `manager`，`config.namespaces` 是 `manager.dict()`
  - 子进程：`manager` 为 None，通过 `config.address` 和 `config.authkey` 连接
- `create_namespace(key: str) -> SharedNamespace`：创建新的 `SharedNamespace` 实例
- `get_namespaces() -> Dict[str, SharedNamespace]`：返回共享命名空间字典
- `get_connection_info() -> SharedContextConfig`：返回用于子进程重连的配置
- 其他方法继承自 `Context`，但操作的是共享字典

**使用示例：**
```python
# 主进程
factory = SharedContextFactory()
ctx = factory.create()
ns = ctx.create_namespace("processor")
config = ctx.get_connection_info()

# 子进程
ctx = SharedContextFactory.create_from_config(config)
ns = ctx["processor"]  # 访问主进程创建的命名空间
```

#### `IContextFactory`（interface）

上下文工厂抽象接口。

**方法说明：**
- `create() -> IContext`：创建新的上下文实例

**设计原则：**
- 接口保持最小化，与实现细节解耦
- 不暴露多进程特定机制（如 Manager、config）
- 所有工厂实现此接口，提供统一的创建模式

#### `LocalContextFactory`（base）

无状态工厂，用于创建本地（单进程）上下文实例。

**方法说明：**
- `create() -> Context`：创建新的本地 `Context` 实例

**使用示例：**
```python
factory = LocalContextFactory()
ctx = factory.create()
```

#### `SharedContextFactory`（base）

无状态工厂，用于创建共享（多进程）上下文实例。

**方法说明：**
- `create() -> SharedContext`：创建新的 `SharedContext` 和新的 Manager（主进程）
- `create_from_config(config: SharedContextConfig) -> SharedContext`：静态方法，重连到已有的 SharedContext（子进程）

**设计说明：**
- 工厂是**无状态的** - 所有必要信息在方法调用时提供
- `create_from_config` 是实现特有的，不属于 `IContextFactory` 接口
- `create_from_config` 是静态方法，因为它不需要工厂状态

**使用示例：**
```python
# 主进程
factory = SharedContextFactory()
ctx = factory.create()
config = ctx.get_connection_info()

# 子进程（静态方法，无需创建工厂实例）
ctx = SharedContextFactory.create_from_config(config)
```

#### `SharedContextConfig`（base）

用于 SharedContext 的配置数据类，用于多进程重连。

**字段：**
- `namespaces: Optional[Dict[str, SharedNamespace]]`：共享命名空间字典
- `address: Optional[str]`：用于重连的 Manager 地址
- `authkey: Optional[bytes]`：用于重连的 Manager 认证密钥

#### `ContextManager`（interface）

上下文生命周期管理器，使用上下文管理器模式。

**数据结构：**
- `_current: Optional[IContext]`：类变量，存储当前活跃的上下文

**方法说明：**
- `__init__(ctx: Optional[IContext] = None)`：初始化管理器，保存上下文引用
- `__enter__() -> IContext`：进入上下文，将上下文设置为当前上下文，返回上下文实例
- `__exit__(exc_type, exc_val, exc_tb) -> None`：退出上下文，恢复之前的上下文
- `get_current() -> Optional[IContext]`：类方法，获取当前活跃的上下文

**使用示例：**
```python
ctx = LocalContextFactory().create()
with ContextManager(ctx=ctx):
    current = get_current_context()  # 获取当前上下文
    current.create_namespace("test")
# 退出后，当前上下文被清除
```

**注意事项：**
- 支持嵌套上下文，退出时恢复之前的上下文
- 使用类变量存储当前上下文，在多线程环境下需要注意线程安全

### 6.2 对外接口（调用方视角）

#### 单进程调用

```python
factory = LocalContextFactory()
ctx = factory.create()
ctx.create_namespace("quarot")
with ContextManager(ctx=ctx):
    current = get_current_context()
    current["quarot"]["state"]["key"] = "value"
```

#### 多进程调用

**主进程：**
```python
factory = SharedContextFactory()
parent_ctx = factory.create()
with ContextManager(ctx=parent_ctx):
    parent_ctx.create_namespace("quarot")
    config = parent_ctx.get_connection_info()
    # 将 config 传递给子进程
    spawn_worker(config)
```

**Worker 进程：**
```python
def worker_func(config):
    worker_ctx = SharedContextFactory.create_from_config(config)
    with ContextManager(ctx=worker_ctx):
        # 访问主进程创建的命名空间
        ns = worker_ctx["quarot"]
        ns["debug"]["key"] = "value"
```

#### 对外接口边界

- 外部业务逻辑不直接接触 `manager`，只在多进程入口层传递 `SharedContextConfig`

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
- **异常处理**：`__getitem__` 在 key 不存在时抛出 `KeyError` 并附带描述性消息
- **字典接口**：实现完整的字典接口（`__getitem__`、`__setitem__`、`__delitem__` 等），使用方式与普通字典一致

#### `SharedNamespace` 实现细节

- **继承关系**：继承自 `Namespace`，复用大部分逻辑，仅替换底层存储
- **共享字典**：`_data`、`_data["state"]`、`_data["debug"]` 都是 `manager.dict()` 类型
- **序列化限制**：只能存储可序列化的对象，device tensor 必须先转为 CPU
- **异常处理**：重写 `get`、`set`、`__getitem__` 以捕获序列化异常，抛出 `RuntimeError` 并附带描述性消息

#### `Context` 实现细节

- **命名空间管理**：使用普通字典 `_namespaces` 存储命名空间实例
- **懒加载**：命名空间在调用 `create_namespace` 时创建
- **字典接口**：实现完整的字典接口，可以直接通过 `context[key]` 访问命名空间

#### `SharedContext` 实现细节

- **继承关系**：继承自 `Context`，复用命名空间管理逻辑
- **共享机制**：
  - 主进程：创建新的 `Manager` 和共享字典
  - Worker 进程：从 config 复用共享字典，连接到已有的 Manager
- **命名空间创建**：`create_namespace` 创建的是 `SharedNamespace` 实例
- **容器传递**：通过 `get_connection_info()` 返回 `SharedContextConfig`，传递给子进程

#### 工厂实现细节

- **工厂模式**：为不同的上下文类型提供独立的工厂（`LocalContextFactory` 和 `SharedContextFactory`）
- **无状态设计**：工厂是无状态的 - 所有必要信息在方法调用时提供
- **统一接口**：两个工厂都实现 `IContextFactory`，调用模式一致
- **实现特有方法**：`SharedContextFactory.create_from_config()` 是静态方法，不属于接口

#### `ContextManager` 实现细节

- **类变量存储**：使用类变量 `_current` 存储当前上下文
- **嵌套支持**：通过 `_previous` 保存之前的上下文，支持嵌套使用
- **上下文切换**：在 `__enter__` 中设置当前上下文，在 `__exit__` 中恢复之前的上下文

## 8. 测试设计

### 8.1 测试范围

- 单进程：命名空间创建与读写
- 多进程：写入/读取一致性、同字段与不同字段写入
- `dict` 和 CPU tensor 写入与校验

### 8.2 测试用例

- `test_context_factory_single_process`：单进程命名空间操作
- `test_context_factory_multi_process_full_context`：多进程完整上下文共享
- `test_context_factory_multi_process_create_namespace`：子进程命名空间创建

## 9. 单元设计（覆盖点）

- `create_namespace` 行为
- 共享容器复用机制
- 子进程上下文恢复
- 多进程写入/读取一致性
- 复杂对象（`dict`、CPU tensor）读写

## 10. 接口测试设计

### 10.1 必选字段

- 分布式 `namespaces` 必须为 `manager.dict()` 代理
- `SharedContextConfig` 必须包含有效的 `address` 和 `authkey` 用于重连

### 10.2 可选字段

- 命名空间内部可接受 `dict`、CPU tensor、普通标量

## 11. 业务场景设计

- 分布式量化：Worker 写入统计与调试信息，主进程汇总
- 多卡模型处理：多进程共享中间状态与调试信息

## 12. 异常测试

- 使用普通 `dict` 作为共享容器：跨进程不可见
- 非 CPU tensor 写入：序列化失败
- 传递 `ctx` 实例给子进程：Pickle 失败

## 13. 单进程/多进程上下文调用设计

### 13.1 单进程

```mermaid
sequenceDiagram
    participant App
    participant Factory
    participant Context
    participant Namespace

    App->>Factory: LocalContextFactory().create()
    Factory-->>App: Context
    App->>Context: create_namespace("quarot")
    Context-->>App: Namespace
    App->>Namespace: state/debug read/write
```

### 13.2 多进程

```mermaid
sequenceDiagram
    participant Parent
    participant Factory
    participant Manager
    participant Worker

    Parent->>Factory: SharedContextFactory().create()
    Factory->>Manager: Manager()
    Factory-->>Parent: SharedContext
    Parent->>Parent: get_connection_info()
    Parent->>Worker: spawn(config)
    Worker->>Factory: create_from_config(config)
    Factory->>Manager: SyncManager.connect()
    Factory-->>Worker: SharedContext
    Worker->>Manager: write/read namespace
    Parent->>Manager: read final result
```

## 14. 设计原则

### 14.1 无状态工厂

- 工厂是无状态的 - 没有影响行为的实例变量
- 所有必要信息在方法调用时提供
- 工厂可以安全地复用和共享

### 14.2 接口隔离

- `IContextFactory` 接口保持最小化，与实现细节解耦
- 多进程特定方法（`create_from_config`）是实现特有的
- 接口不暴露多进程机制（Manager、config）

### 14.3 关注点分离

- `interface.py`：抽象接口和生命周期管理
- `base.py`：具体实现
- 单进程和多进程实现之间清晰分离

### 14.4 错误处理

- 为常见错误提供清晰的错误消息（如 device tensor 不在 CPU）
- 使用适当的异常类型（`KeyError` 用于缺失的 key，`RuntimeError` 用于序列化失败）
- 异常链式传递以保留原始错误上下文
