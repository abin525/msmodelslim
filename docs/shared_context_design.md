# 共享上下文机制详细设计

本文基于当前上下文机制与 UT 用例，描述单/多进程共享上下文的设计与测试方案，并提供图示与接口说明。

## 1. Story 上下文（模块与服务交互）

目标：在单进程与多进程场景中提供统一的上下文访问方式，并支持跨进程共享命名空间数据。

### 1.1 内部模块交互

- `msmodelslim.core.context.base`
  - `Context` / `TorchSharedContext` / `Namespace` 的实现与共享逻辑
- `msmodelslim.core.context.interface`
  - 抽象接口 `IContext` / `IContextFactory` 与 `ContextManager`
- `msmodelslim.core.runner.dp_layer_wise_runner`
  - 多进程场景入口，传递共享容器给 worker
- `test/cases/core/runner/test_context_factory.py`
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
    A --> C[TorchSharedContext]
    B --> D[Namespace]
    C --> E[SharedNamespace]
    C --> F[shared_namespaces (manager.dict)]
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
      +get(key, default)
      +set(key, value)
      +keys()
      +delete(key)
      +__getitem__(key)
      +__setitem__(key, value)
      +__delitem__(key)
      +__contains__(key)
      +__iter__()
      +__len__()
    }

    class IContext {
      +get(key, default)
      +create_namespace(key)
      +delete(key)
      +keys()
      +__getitem__(key)
      +__delitem__(key)
      +__contains__(key)
      +__iter__()
      +__len__()
    }

    class IContextFactory {
      +create(is_distributed, shared_namespaces)
    }

    class ContextManager {
      -_current
      +__enter__()
      +__exit__()
      +get_current()
    }

    class Namespace {
      -_data
      +get(key, default)
      +set(key, value)
      +keys()
      +delete(key)
      +__getitem__(key)
      +__setitem__(key, value)
      +__delitem__(key)
      +__contains__(key)
      +__iter__()
      +__len__()
    }

    class SharedNamespace {
      -_data (manager.dict)
      +get(key, default)
      +set(key, value)
      +__getitem__(key)
    }

    class Context {
      -_namespaces: dict
      +create_namespace(key)
      +get(key, default)
      +delete(key)
      +keys()
      +__getitem__(key)
      +__delitem__(key)
      +__contains__(key)
      +__iter__()
      +__len__()
    }

    class TorchSharedContext {
      -_manager
      -_namespaces (manager.dict)
      +create_namespace(key)
      +get_namespaces()
    }

    Context ..|> IContext
    TorchSharedContext --|> Context
    Namespace ..|> INamespace
    SharedNamespace --|> Namespace
    ContextFactory ..|> IContextFactory
    ContextManager --> IContext
    Context --> Namespace : uses
    TorchSharedContext --> SharedNamespace : uses
    TorchSharedContext --> "manager.dict" : depends
    ContextFactory --> Context : creates
    ContextFactory --> TorchSharedContext : creates
    ContextManager --> Context : manages
    ContextManager --> TorchSharedContext : manages
```

### 2.2 依赖说明

- `Context` 与 `TorchSharedContext` 都依赖 `Namespace` / `SharedNamespace`
- `TorchSharedContext` 依赖 `torch.multiprocessing.Manager` 生成共享容器
- `ContextManager` 依赖 `IContext`，用于生命周期管理
- `ContextFactory` 负责选择 `Context` 或 `TorchSharedContext`

## 3. 功能点分解

### 2.1 单进程

- 创建 `Context`
- 创建命名空间 `create_namespace`
- 命名空间内进行 `state/debug` 数据读写

### 2.2 多进程

- 主进程创建共享容器 `manager.dict()`
- worker 通过 `ContextFactory.create(is_distributed=True, namespaces=shared)` 恢复上下文
- 两轮 worker：写入与读取检查
- 支持 `dict` 与 CPU tensor 的写入与校验

## 4. 实现设计

### 3.1 功能实现思路

- 单进程：直接使用本地 `dict`
- 多进程：
  1) 主进程创建共享 `namespaces`
  2) 共享容器通过 spawn 参数传递给 worker
  3) worker 使用 `ContextFactory` 恢复上下文并访问同一份共享数据

关键设计点：

- 共享容器必须来自同一 `Manager`
- 子命名空间的字典必须是 `manager.dict()` 或采用整体替换策略
- `Context` 仅负责容器访问，数据创建由工厂或调用方控制

### 3.2 对现有系统的影响

- 单进程逻辑不变
- 多进程场景新增共享容器传递逻辑
- 不改变外部调用接口，仅增强多进程一致性能力

## 5. 功能实现设计（流程与时序）

### 4.1 单进程流程

```mermaid
flowchart TD
    A[ContextFactory.create(false)] --> B[Context]
    B --> C[create_namespace]
    C --> D[Namespace]
    D --> E[state/debug 读写]
```

### 4.2 多进程流程

```mermaid
flowchart TD
    A[主进程创建 TorchSharedContext] --> B[get_namespaces()]
    B --> C[mp.spawn(worker, namespaces)]
    C --> D[worker create(distributed=True, namespaces)]
    D --> E[ContextManager(ctx)]
    E --> F[namespace 读写共享]
```

### 4.3 多进程时序图

```mermaid
sequenceDiagram
    participant Parent
    participant Manager
    participant Worker1
    participant Worker2

    Parent->>Manager: create manager.dict()
    Parent->>Worker1: spawn(namespaces)
    Parent->>Worker2: spawn(namespaces)
    Worker1->>Manager: write debug namespace
    Worker2->>Manager: read debug namespace
    Parent->>Manager: read final state
```

## 6. 接口描述

### 6.1 内部接口（base/interface）

#### `IContext`（interface）

- `get(key, default)`：获取 namespace
- `create_namespace(key)`：创建并返回 namespace
- `delete(key)`：删除 namespace
- `keys()`：列出 namespace 名称
- `__getitem__(key)` / `__delitem__(key)`：下标式访问与删除

#### `IContextFactory`（interface）

- `create(is_distributed=False, shared_namespaces=None)`：创建 Context

#### `Context`（base）

- `create_namespace(key)`：创建本地 `Namespace`
- `get/keys/delete`：对 `_namespaces` 字典操作

#### `TorchSharedContext`（base）

- `create_namespace(key)`：创建 `SharedNamespace`（内部 `_data` 为 `manager.dict()`）
- `get_namespaces()`：返回共享 namespaces 容器（proxy）

#### `ContextManager`（interface）

- `__enter__/__exit__`：将 Context 设置为当前上下文
- `get_current()`：获取当前上下文

### 6.2 对外接口（调用方视角）

#### 单进程调用

- `ctx = ContextFactory().create()`
- `ctx.create_namespace("quarot")`
- `with ContextManager(ctx=ctx): ...`

#### 多进程调用

- 主进程：`shared = ContextFactory().create(is_distributed=True).get_namespaces()`
- worker：`ContextFactory().create(is_distributed=True, namespaces=shared)`

#### 对外接口边界

- 外部业务不直接接触 `manager`，只在多进程入口层传递 `namespaces` proxy

## 7. 代码设计

```mermaid
flowchart LR
    A[msmodelslim/core/context] --> B[base.py]
    A --> C[interface.py]
    D[msmodelslim/core/runner] --> E[dp_layer_wise_runner.py]
    F[test/cases/core/runner] --> G[test_context_factory.py]
```

## 8. 测试设计（计划）

### 7.1 测试范围

- 单进程：命名空间创建与读写
- 多进程：写入/读取一致性、同字段与不同字段写入
- `dict` 与 CPU tensor 写入与校验

### 7.2 测试用例

- `test_context_factory_single_process`
- `test_context_factory_multi_process_full_context`

## 9. 单元设计（覆盖点）

- `create_namespace` 行为
- 共享容器复用机制
- 子进程恢复上下文
- 多进程写入/读取一致性
- 复杂对象（`dict`、CPU tensor）读写

## 10. 接口测试设计

### 9.1 必选字段

- 分布式 `namespaces` 必须为 `manager.dict()` 代理

### 9.2 可选字段

- 命名空间内部可接受 `dict`、CPU tensor、普通标量

## 11. 业务场景设计

- 分布式量化：worker 写入统计与调试信息，主进程汇总
- 多卡模型处理：多进程共享中间状态与调试信息

## 12. 异常测试

- 共享容器使用普通 `dict`：跨进程不可见
- 非 CPU tensor 写入：序列化失败
- 传递 `ctx` 实例给子进程：pickle 失败

## 13. 单进程/多进程上下文调用设计

### 12.1 单进程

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

### 12.2 多进程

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
    Factory-->>Worker: TorchSharedContext
    Worker->>Manager: 写入/读取 namespace
    Parent->>Manager: 读取最终结果
```
