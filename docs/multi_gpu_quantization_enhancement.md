# 多卡量化增强：完备性与效率双维度提升

## 一、概述与目标

### 1.1 分析目的

本文档旨在系统分析如何增强 msModelSlim 的多卡量化能力，从**支持的完备性**和**多卡量化的效率优化**两个维度，提出针对性的增强方案。

### 1.2 核心洞察

当前多卡量化（DP并行）面临的双重挑战：

| 挑战层级 | 现状问题 | 目标 |
|---------|---------|------|
| **完备性** | 部分主流算法不支持多卡；部分算法表面支持但实际结果不一致 | 核心算法全覆盖且结果可靠 |
| **效率** | DP仅解决前向推理效率，算法内部计算任务串行执行 | 任务级并行，榨干多卡算力 |

### 1.3 关键认知

量化算法可拆解为两个阶段：
- **前向推理阶段**：收集激活统计（数据量大，DP并行已解决）
- **计算任务阶段**：基于统计数据执行算法逻辑（MM旋转、alpha/beta搜索等）

**核心痛点**：当前DP并行仅优化了第一阶段，第二阶段在单卡内串行执行，未利用多卡算力。

---

## 二、支持的完备性分析

### 2.1 完备性定义

一个Processor/Quantizer对多卡量化的"完备支持"包含：

| 层级 | 要求 | 验证标准 |
|-----|------|---------|
| **功能支持** | `support_distributed() = True` | DPLayerWiseRunner不拦截 |
| **结果一致** | 多卡与单卡结果等价 | 统计量同步、样本聚合正确 |
| **效率合理** | 无冗余通信、无单卡瓶颈 | 负载均衡、通信与计算重叠 |

### 2.2 完备性评估矩阵

| Processor/Quantizer | 算法类型 | 是否常用 | 功能支持 | 结果一致性 | 当前效率 | 完备性评级 | 优先级 |
|---------------------|---------|---------|---------|-----------|---------|-----------|--------|
| **QuaRot (offline)** | 异常值抑制 | **极高** | ✅ | ✅ 确定性操作天然一致 | ⚠️ 串行MM旋转 | **基本完备** | **P0（效率优化）** |
| **OnlineQuaRot** | 异常值抑制 | 中 | ✅ | ✅ Hook方式天然一致 | ✅ 高效 | **完备** | 无需改造 |
| **IterSmooth** | 异常值抑制 | **极高** | ✅ | ⚠️ **统计量同步但样本未聚合** | ✅ **轻量串行，效率可接受** | **不完备** | **P0（正确性修复）** |
| **FlexSmoothQuant** | 异常值抑制 | **极高** | ✅ | ⚠️ 样本聚合但通信量大 | ⚠️ **任务重，串行效率低** | **不完备** | **P0（效率优化）** |
| **SmoothQuant** | 异常值抑制 | 高 | ✅ | ⚠️ 同IterSmooth | ✅ 轻量串行 | **不完备** | P1（正确性修复） |
| **LinearQuant+MinMax** | 量化 | **极高** | ✅ | ✅ all_reduce同步 | ✅ 高效 | **完备** | 无需改造 |
| **LinearQuant+SSZ** | 量化 | 中 | ⚠️ sync未透传 | ❌ 多rank结果不一致 | ❌ | **不完备** | P1（非核心算法） |
| **LinearQuant+Histogram** | 量化 | **低** | ⚠️ sync未透传 | ❌ 多rank结果不一致 | ❌ | **不完备** | P2（不常用） |
| **LinearQuant+GPTQ** | 量化 | 高 | ❌ | N/A | N/A | **不支持** | P2（算法复杂） |
| **AWQ** | 异常值抑制 | **低** | ❌ | N/A | N/A | **不支持** | P2（不常用） |
| **AdaptRotationStage1** | 旋转优化 | 中 | ❌ | N/A | N/A | **不支持** | P1 |
| **DynamicCacheQuant** | KV量化 | 中 | ❌ | N/A | N/A | **不支持** | P1 |
| **KVSmooth** | KV平滑 | 低 | ❌ | N/A | N/A | **不支持** | P2 |
| **FA3Quant** | Attention量化 | 低 | ❌ | N/A | N/A | **不支持** | P2 |
| **AutoroundQuant** | 量化 | 低 | ❌ | N/A | N/A | **不支持** | P3（训练式） |
| **FlatQuant** | 量化 | 低 | ❌ | N/A | N/A | **不支持** | P3（训练式） |

> **注**：常用性评估基于社区使用频率和官方推荐策略
> 
> **关键更新**：IterSmooth/SmoothQuant 的搜索任务为**轻量级**，串行执行效率可接受，优先级从"效率优化"调整为"正确性修复"

### 2.3 优先级调整说明

根据反馈调整后的优先级：

| 原优先级 | 调整后 | 调整原因 |
|---------|-------|---------|
| Histogram/SSZ sync修复 | **P2/P1** → **P2** | 非MinMax类quantizer使用频率低 |
| AWQ多卡支持 | **P0** → **P2** | 非Smooth/QuaRot主流算法，使用频率低 |
| QuaRot效率优化 | P1 → **P0** | 极高频使用，任务并行收益明确 |
| FlexSmooth | **P0** | 保持最高优先级，任务重+串行效率低 |
| **IterSmooth** | P0（效率） → **P0（正确性）** | **搜索任务轻量，串行效率可接受；但样本未聚合导致结果不一致，必须修复** |

---

## 三、多卡量化效率优化深度分析

### 3.1 效率瓶颈的本质

```
当前DP并行模式：
┌─────────────────────────────────────────────────────┐
│  DPLayerWiseRunner (多进程)                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  │
│  │  Rank 0     │  │  Rank 1     │  │  Rank 2     │  │
│  │  ┌───────┐  │  │  ┌───────┐  │  │  ┌───────┐  │  │
│  │  │Layer 0│  │  │  │Layer 1│  │  │  │Layer 2│  │  │ ← 前向推理并行 ✅
│  │  └───┬───┘  │  │  └───┬───┘  │  │  └───┬───┘  │  │
│  │      ↓      │  │      ↓      │  │      ↓      │  │
│  │  ┌───────┐  │  │  ┌───────┐  │  │  ┌───────┐  │  │
│  │  │QuaRot │  │  │  │QuaRot │  │  │  │QuaRot │  │  │ ← 算法内部串行 ❌
│  │  │ MM1→  │  │  │  │ MM1→  │  │  │  │ MM1→  │  │  │    MM1→MM2→MM3
│  │  │ MM2→  │  │  │  │ MM2→  │  │  │  │ MM2→  │  │  │    各卡独立重复
│  │  │ MM3   │  │  │  │ MM3   │  │  │  │ MM3   │  │  │
│  │  └───────┘  │  │  └───────┘  │  │  └───────┘  │  │
│  └─────────────┘  └─────────────┘  └─────────────┘  │
└─────────────────────────────────────────────────────┘

理想并行模式（任务级并行）：
┌─────────────────────────────────────────────────────┐
│  DPLayerWiseRunner + Task Parallel Scheduler         │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  │
│  │  Rank 0     │  │  Rank 1     │  │  Rank 2     │  │
│  │  ┌───────┐  │  │  ┌───────┐  │  │  ┌───────┐  │  │
│  │  │Layer 0│  │  │  │Layer 0│  │  │  │Layer 0│  │  │ ← 同层数据并行
│  │  └───┬───┘  │  │  └───┬───┘  │  │  └───┬───┘  │  │
│  │      ↓      │  │      ↓      │  │      ↓      │  │
│  │  ┌───────┐  │  │  ┌───────┐  │  │  ┌───────┐  │  │
│  │  │QuaRot │  │  │  │QuaRot │  │  │  │QuaRot │  │  │ ← 算法内部并行 ✅
│  │  │ MM1   │  │  │  │ MM2   │  │  │  │ MM3   │  │  │    MM1/MM2/MM3
│  │  │       │  │  │  │       │  │  │  │       │  │  │    分发到不同卡
│  │  └───────┘  │  │  └───────┘  │  │  └───────┘  │  │
│  └─────────────┘  └─────────────┘  └─────────────┘  │
└─────────────────────────────────────────────────────┘
```

### 3.2 核心效率优化方向

基于常用算法优先级，重点优化以下三个方向：

| 优化方向 | 目标算法 | 预期收益 | 实现复杂度 |
|---------|---------|---------|-----------|
| **任务级并行框架** | QuaRot/FlexSmooth | 2-8x加速 | 中 |
| **通信优化** | FlexSmooth（样本聚合） | 通信量↓10x | 低-中 |
| **结果一致性保障** | IterSmooth/SmoothQuant（样本聚合） | 消除多rank差异 | 中 |

---

## 四、重点算法优化详解

### 4.1 P0级：FlexSmoothQuant（极高频使用 + 任务重效率低）

#### 4.1.1 现状问题

| 问题 | 影响 | 严重程度 |
|-----|------|---------|
| alpha/beta搜索串行执行 | 多subgraph场景效率低下 | 严重（任务计算量大） |
| 样本聚合通信量大 | 大模型场景通信瓶颈 | 中 |

#### 4.1.2 优化方案

**方案A：Subgraph级搜索并行**

```python
# 当前：串行处理
for adapter_config in sorted_configs:
    self.apply_smooth_algorithm(subgraph_obj, linear_names)  # 单卡串行

# 优化后：任务并行调度
class SmoothTaskScheduler:
    def __init__(self, dist_helper):
        self.task_queue = PriorityQueue()  # 按priority排序
        self.dist_helper = dist_helper
    
    def submit_subgraphs(self, adapter_configs):
        """将subgraph包装为可分发任务"""
        for config in adapter_configs:
            task = SmoothTask(
                subgraph_type=config.subgraph_type,
                stats=self.collected_stats,
                search_fn=self.flex_smooth_quant  # 搜索函数
            )
            priority = self.SUBGRAPH_PRIORITY[config.subgraph_type]
            self.task_queue.put((priority, task))
    
    def execute_parallel(self):
        """多rank并行执行，同priority内无依赖可并行"""
        current_priority = None
        priority_tasks = []
        
        while not self.task_queue.empty():
            priority, task = self.task_queue.get()
            
            if priority != current_priority:
                # 新priority批次，先同步上一批
                if current_priority is not None:
                    self._sync_batch_results()
                current_priority = priority
                priority_tasks = []
            
            # 分发任务到各rank
            if self.dist_helper.should_execute(task.id):
                result = task.execute()
                self.local_results[task.id] = result
            
            priority_tasks.append(task)
        
        self._sync_batch_results()  # 最后一批同步
```

**方案B：通信优化**

```python
# 当前：全量样本gather
tensors = sync_gather_tensor_lists(local_tensors)  # 通信量大

# 优化：统计特征提取 + 轻量同步
if self.config.enable_approx_search:  # 新增配置选项
    # 提取统计特征（如直方图、分位数）
    features = extract_statistical_features(local_tensors)
    # 同步特征而非原始tensor（通信量↓100x）
    global_features = sync_gather_features(features)
    # 基于全局特征进行近似搜索
    scales = approximate_search(global_features)
else:
    # 保留全量gather的精确模式
    tensors = sync_gather_tensor_lists(local_tensors)
```

#### 4.1.3 预期收益

| 优化项 | 场景 | 加速比/收益 |
|-------|------|-----------|
| Subgraph并行 | 多subgraph模型（如LLaMA） | 2-8x（取决于subgraph数和GPU数） |
| 通信优化 | 大hidden_size模型 | 通信量↓10-100x，精度损失<0.1% |

---

### 4.2 P0级：QuaRot（极高频使用 + MM旋转可并行）

#### 4.2.1 现状问题

| 问题 | 影响 | 严重程度 |
|-----|------|---------|
| MM旋转串行执行 | pre_run和preprocess中循环串行 | 中（高频使用） |
| 各rank重复相同计算 | 无通信但也无并行收益 | 效率浪费 |

#### 4.2.2 优化方案

**方案：Layer级MM旋转并行**

```python
# processor/quarot/offline_quarot/quarot.py

class QuaRotProcessor(AutoSessionProcessor):
    def __init__(self, ...):
        # ...
        self.task_scheduler: Optional[TaskScheduler] = None
    
    def pre_run(self) -> None:
        # 获取旋转命令
        pre_run_commands = get_rotate_command(pre_run_pairs)
        
        # 分布式模式下启用任务并行
        if dist.is_initialized():
            self._parallel_rotate(pre_run_commands)
        else:
            self._rotate(pre_run_commands)  # 单卡串行
    
    def _parallel_rotate(self, commands: List[RotateCommand]):
        """任务并行执行MM旋转"""
        
        # 初始化调度器
        scheduler = TaskScheduler(self.dist_helper)
        
        # 将旋转命令包装为独立任务
        rotate_tasks = [
            RotateTask(
                id=f"rotate_{cmd.target}",
                target_module=cmd.target,
                rotation_matrix=cmd.rot,
                side=cmd.side
            )
            for cmd in commands
        ]
        
        # 注册任务（按module name哈希分发，确保同module只在单rank处理）
        scheduler.register_tasks(rotate_tasks, strategy="hash_based")
        
        # 并行执行
        def execute_task(task: RotateTask):
            module = self.model.get_submodule(task.target_module)
            rotate_linear(module, task.rotation_matrix, task.side == RotSide.RIGHT)
            return {"target": task.target_module, "status": "done"}
        
        results = scheduler.execute_parallel(execute_task)
        
        # 同步验证所有旋转完成
        self._verify_rotations_complete(results, commands)
```

#### 4.2.3 预期收益

| 场景 | 当前耗时 | 优化后（4卡） | 加速比 |
|------|---------|-------------|--------|
| 32层模型MM旋转 | T | T/4 | **4x** |
| 64层模型MM旋转 | 2T | 2T/4 = T/2 | **4x** |

---

### 4.3 P0级：IterSmooth/SmoothQuant（正确性修复，非效率优化）

#### 4.3.1 澄清：效率 vs 正确性

| 维度 | 评估 | 说明 |
|-----|------|------|
| **效率** | ✅ **可接受** | alpha/beta搜索任务轻量，串行执行耗时短，无需并行优化 |
| **正确性** | ❌ **有问题** | 仅同步统计量(min/max)，未聚合样本，导致多rank平滑参数不一致 |

> **关键更新**：基于反馈调整，IterSmooth/SmoothQuant **不需要效率优化**，但需要**正确性修复**。

#### 4.3.2 问题根因

```python
# processor/anti_outlier/iter_smooth/processor.py

class IterSmoothProcessor(BaseSmoothProcessor):
    def _build_smooth_context(self, linear_names):
        # 当前：仅使用本地样本
        if linear_name in self.stats_collector.act_stats:
            stats = self.stats_collector.act_stats[linear_name]
            a_smooth_scale = stats[StatKey.STAT_KEY_SMOOTH_SCALE]  # 仅本地min/max
            # ❌ 问题：没有聚合其他rank的样本
            
        # 创建上下文（仅基于本地统计）
        smooth_context = IterSmoothContext(
            a_smooth_scale=a_smooth_scale,  # 可能与其他rank不一致
            shift=shift
        )
        return smooth_context
```

#### 4.3.3 修复方案（正确性保障）

```python
# processor/anti_outlier/iter_smooth/processor.py

class IterSmoothProcessor(BaseSmoothProcessor):
    def _build_smooth_context(self, linear_names):
        linear_name = linear_names[0]
        
        if linear_name in self.stats_collector.act_stats:
            stats = self.stats_collector.act_stats[linear_name]
            
            # 获取本地统计
            a_smooth_scale = stats[StatKey.STAT_KEY_SMOOTH_SCALE]
            local_tensors = stats.get(StatKey.TENSOR, None)
            
            # 🔧 修复：对共享模块聚合样本（正确性保障，非效率优化）
            if (self.dist_helper is not None and 
                self.dist_helper.is_shared(linear_name) and
                local_tensors is not None):
                
                # all_gather所有rank的样本tensor
                all_tensors = sync_gather_tensor_lists(local_tensors)
                
                # 使用全局样本重新计算smooth_scale（确保一致性）
                global_smooth_scale = self._compute_smooth_scale_from_tensors(all_tensors)
                a_smooth_scale = global_smooth_scale
        
        return IterSmoothContext(a_smooth_scale=a_smooth_scale, shift=shift)
```

#### 4.3.4 修复后效果

| 修复项 | 修复前 | 修复后 |
|-------|-------|-------|
| 多rank平滑参数 | 可能不一致 | **完全一致** |
| 量化结果等价性 | 多卡 vs 单卡有差异 | **多卡 = 单卡** |
| 性能开销 | N/A | 仅增加一次样本聚合通信（一次性） |

---

## 五、增强路线图（调整后）

### 5.1 P0级：核心算法效率优化 + 正确性保障（1-2月）

```mermaid
graph LR
    A[FlexSmooth搜索并行] --> B[核心算法效率提升]
    C[QuaRot MM并行] --> B
    D[IterSmooth/SmoothQuant样本聚合] --> E[结果一致性保障]
    B --> F[多卡量化增强完成]
    E --> F
```

| 任务 | 目标算法 | 优化类型 | 交付物 | 验收标准 |
|-----|---------|---------|-------|---------|
| **Subgraph搜索并行** | FlexSmooth | 效率优化 | PR合并 | 多subgraph场景2-8x加速 |
| **MM旋转并行** | QuaRot | 效率优化 | PR合并 | MM旋转阶段2-4x加速 |
| **样本聚合修复** | IterSmooth/SmoothQuant | **正确性保障** | PR合并 | 共享模块alpha/beta多rank一致 |
| **通信优化** | FlexSmooth | 效率优化 | PR合并 | 大模型通信量↓10x |

### 5.2 P1级：次要算法支持（2-3月）

| 任务 | 目标算法 | 优先级说明 |
|-----|---------|-----------|
| AdaptRotationStage1支持 | AdaptRotation | 中等使用频率，但Stage2依赖 |
| DynamicCacheQuant支持 | KV Cache量化 | 特定场景需求 |
| SSZ sync修复 | SSZ Quantizer | 非MinMax类，使用频率中等 |

### 5.3 P2级：低优先级算法（按需）

| 任务 | 目标算法 | 优先级说明 |
|-----|---------|-----------|
| Histogram sync修复 | Histogram Quantizer | **不常用算法**，按需修复 |
| AWQ多卡支持 | AWQ | **不常用算法**，社区需求低则暂缓 |
| FA3Quant支持 | Attention量化 | 特定场景 |
| GPTQ支持 | GPTQ | 算法复杂度高，投入产出比低 |

### 5.4 P3级：训练式算法（长期）

| 任务 | 目标算法 | 说明 |
|-----|---------|------|
| Autoround多卡 | AutoroundQuant | 需完整DDP训练框架，架构复杂 |
| FlatQuant多卡 | FlatQuant | 同理，训练式算法改造成本高 |

---

## 六、关键技术方案

### 6.1 通用任务并行调度框架

```python
# msmodelslim/utils/distributed/task_scheduler.py

from typing import List, Callable, Dict, Any, Optional
import torch.distributed as dist
from dataclasses import dataclass
from queue import PriorityQueue

@dataclass
class Task:
    id: str
    priority: int = 0
    payload: Any = None
    
    def execute(self) -> Any:
        """子类重写执行逻辑"""
        raise NotImplementedError

class TaskScheduler:
    """
    多卡量化任务并行调度器
    
    设计原则：
    1. 轻量：不引入复杂依赖
    2. 通用：适用于多种Processor
    3. 高效：最小化通信开销
    """
    
    def __init__(self, dist_helper, strategy: str = "hash_based"):
        self.dist_helper = dist_helper
        self.strategy = strategy
        self.local_tasks: List[Task] = []
        self.results: Dict[str, Any] = {}
        
    def register_tasks(self, tasks: List[Task]):
        """根据策略分配任务到各rank"""
        if self.strategy == "hash_based":
            self.local_tasks = self._hash_assign(tasks)
        elif self.strategy == "round_robin":
            self.local_tasks = self._round_robin_assign(tasks)
        elif self.strategy == "priority_aware":
            self.local_tasks = self._priority_assign(tasks)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
    
    def _hash_assign(self, tasks: List[Task]) -> List[Task]:
        """基于task id哈希，确保同一task始终分配到同一rank"""
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        return [t for t in tasks if hash(t.id) % world_size == rank]
    
    def execute_parallel(self, exec_fn: Optional[Callable[[Task], Any]] = None) -> Dict[str, Any]:
        """
        执行本地任务并收集全局结果
        
        Args:
            exec_fn: 自定义执行函数，默认调用task.execute()
        """
        exec_fn = exec_fn or (lambda t: t.execute())
        
        # 执行本地分配的任务
        for task in self.local_tasks:
            try:
                result = exec_fn(task)
                self.results[task.id] = {"status": "success", "data": result}
            except Exception as e:
                self.results[task.id] = {"status": "failed", "error": str(e)}
        
        # 同步：收集所有rank的结果
        all_results = self._gather_results()
        return all_results
    
    def _gather_results(self) -> Dict[str, Any]:
        """使用all_gather_object收集所有rank的结果"""
        world_size = dist.get_world_size()
        all_results = [None] * world_size
        dist.all_gather_object(all_results, self.results)
        
        # 合并结果
        merged = {}
        for rank_results in all_results:
            merged.update(rank_results)
        return merged
```

### 6.2 Processor集成示例

```python
# 以FlexSmooth为例

class FlexSmoothQuantProcessor(FlexSmoothBaseProcessor):
    def __init__(self, model, config, adapter, **kwargs):
        super().__init__(model, config, adapter, **kwargs)
        self.task_scheduler: Optional[TaskScheduler] = None
    
    def preprocess(self, request: BatchProcessRequest) -> None:
        super().preprocess(request)
        
        # 分布式模式下初始化调度器
        if dist.is_initialized():
            self.dist_helper = DistHelper(request.module, prefix=request.name)
            self.task_scheduler = TaskScheduler(self.dist_helper, strategy="priority_aware")
    
    def postprocess(self, request: BatchProcessRequest) -> None:
        if self.task_scheduler and self.config.enable_parallel_search:
            # 使用并行调度执行subgraph平滑
            self._process_subgraphs_parallel()
        else:
            # 回退到串行处理
            super().postprocess(request)
    
    def _process_subgraphs_parallel(self):
        """并行处理subgraph搜索"""
        # 准备任务
        tasks = []
        for adapter_config in self.adapter_config:
            task = SmoothSearchTask(
                id=f"smooth_{adapter_config.subgraph_type}_{adapter_config.mapping.source}",
                priority=self.SUBGRAPH_PRIORITY.get(adapter_config.subgraph_type, 999),
                adapter_config=adapter_config,
                stats_collector=self.stats_collector,
                smooth_fn=self.apply_smooth_algorithm
            )
            tasks.append(task)
        
        # 注册并执行
        self.task_scheduler.register_tasks(tasks)
        results = self.task_scheduler.execute_parallel()
        
        # 验证所有任务完成
        self._verify_all_completed(results)
```

---

## 七、风险评估与测试策略

### 7.1 风险评估

| 风险点 | 影响 | 缓解措施 |
|-------|------|---------|
| 任务并行引入竞态条件 | 模型参数修改冲突 | 按module哈希分发，确保同module只在单rank处理 |
| 通信开销抵消并行收益 | 效率提升不达预期 | 设置并行阈值（如subgraph数<4保持串行） |
| 不同rank样本差异 | 平滑参数不一致 | **严格样本聚合修复**（IterSmooth/SmoothQuant） |
| 异常值抑制效果退化 | 通信优化导致精度损失 | 提供精确/近似双模式，用户可选 |

### 7.2 测试策略

| 测试类型 | 测试内容 | 通过标准 |
|---------|---------|---------|
| **一致性测试** | 单卡 vs 多卡结果对比 | 旋转矩阵、平滑scale、量化参数完全一致 |
| **性能测试** | 多GPU加速比 | 2卡≥1.8x, 4卡≥3.5x, 8卡≥7x（FlexSmooth/QuaRot） |
| **精度测试** | 通信优化后模型精度 | 困惑度(PPL)差异<0.5% |
| **正确性测试** | IterSmooth/SmoothQuant多rank一致性 | 所有rank的alpha/beta参数完全一致 |
| **压力测试** | 大规模模型（70B+） | 通信无OOM，任务调度无死锁 |
| **回退测试** | 单卡/非分布式环境 | 功能正常，无额外开销 |

---

## 八、附录

### 8.1 代码修改清单（调整后优先级）

| 优先级 | 文件路径 | 修改类型 | 修改内容 |
|-------|---------|---------|---------|
| **P0** | `processor/anti_outlier/flex_smooth/processor.py` | 架构升级 | 引入TaskScheduler实现subgraph搜索并行 |
| **P0** | `processor/quarot/offline_quarot/quarot.py` | 架构升级 | 引入TaskScheduler实现MM旋转并行 |
| **P0** | `processor/anti_outlier/flex_smooth/processor.py` | 通信优化 | 统计特征提取 + 轻量同步选项 |
| **P0** | `processor/anti_outlier/iter_smooth/processor.py` | **正确性修复** | 共享模块样本tensor的`all_gather`（非效率优化） |
| **P0** | `processor/anti_outlier/smooth_quant/processor.py` | **正确性修复** | 复用IterSmooth样本聚合方案 |
| P1 | `processor/adapt_rotation/adapt_rotation_stage1.py` | 功能支持 | 跨layer样本聚合设计 |
| P1 | `processor/quant/attention.py` | 功能支持 | DynamicCacheQuant多卡方案 |
| P2 | `core/quantizer/impl/ssz.py:241` | Bug修复 | 添加`sync=self.sync`（非核心算法） |
| P2 | `core/quantizer/impl/histogram.py:97` | Bug修复 | 添加`sync=self.sync`（不常用算法） |
| P2 | `processor/anti_outlier/awq/processor.py` | 功能支持 | 设计文档（社区需求评估后实施） |

### 8.2 关键概念区分：效率优化 vs 正确性修复

| 算法 | 问题类型 | 问题描述 | 解决方案 | 优先级 |
|-----|---------|---------|---------|--------|
| **FlexSmooth** | 效率优化 | subgraph搜索任务重，串行效率低 | 任务并行化 | P0 |
| **QuaRot** | 效率优化 | MM旋转量大，各rank重复执行 | 任务分发并行 | P0 |
| **IterSmooth** | **正确性修复** | 样本未聚合，多rank结果不一致 | 样本all_gather | **P0** |
| **SmoothQuant** | **正确性修复** | 同IterSmooth | 复用修复方案 | P1 |

> **重要更新**：基于反馈，IterSmooth/SmoothQuant 的 alpha/beta 搜索任务为**轻量级**，串行执行效率可接受，**无需并行优化**。但**样本未聚合导致的结果不一致问题**是正确性缺陷，必须修复。

### 8.3 优先级评估依据

| 算法 | 常用性评估 | 数据来源 |
|------|-----------|---------|
| FlexSmooth | **极高** | 官方W8A8/W4A8推荐策略 |
| QuaRot | **极高** | LLM量化社区主流方案 |
| SmoothQuant | 高 | 早期算法，仍广泛使用 |
| IterSmooth | **极高** | 官方W8A8/W4A8推荐策略 |
| MinMax | **极高** | 最基础的量化方法 |
| SSZ | 中 | 特定精度要求场景 |
| Histogram | **低** | 大模型场景计算开销大，使用少 |
| AWQ | **低** | 社区使用率低，官方策略未主推 |

---

*文档版本：v3.0（根据反馈调整：IterSmooth从效率优化调整为正确性修复）*  
*分析范围：msmodelslim core + processor*  
*核心原则：聚焦常用算法（FlexSmooth/QuaRot/IterSmooth），区分效率优化与正确性修复*
