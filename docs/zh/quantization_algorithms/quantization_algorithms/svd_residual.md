## SVDResidual：线性层低秩残差重构算法说明

## 简介

- **概述**：SVDResidual（SVD 低秩残差）是一种针对 `nn.Linear` 层进行低秩分解并以“残差 + 低秩分支”方式恢复原始输出的算法。该算法通过对权重矩阵做低秩近似，将主要信息压缩到两个低秩矩阵中，并将剩余部分以残差形式保留，从而在保持精度的前提下，为后续压缩与部署提供更灵活的表示方式。
- **核心思想**：对线性层权重 $W \in \mathbb{R}^{\text{out} \times \text{in}}$ 做低秩分解：
  - $W \approx U S V^\top$，其中 $U \in \mathbb{R}^{\text{out} \times r}$、$S \in \mathbb{R}^{r}$、$V \in \mathbb{R}^{\text{in} \times r}$，$r$ 为秩。
  - `svd_lowrank_l1 = V^T`，形状 `[rank, in_dim]`
  - `svd_lowrank_l2 = U * S`，形状 `[out_dim, rank]`
  - 低秩重构矩阵：`reconstructed = svd_lowrank_l2 @ svd_lowrank_l1`
  - 将线性层原始权重替换为残差 $R = W - USV^\top$，前向时主通路残差的运算结果再加上低秩旁路的运算结果，从而等价于使用原始权重。

## 使用前准备

- **安装要求**：已安装 `msModelSlim` 工具，详情参见[《msModelSlim工具安装指南》](../install_guide.md)。
- **模型要求**：目标层为标准 `torch.nn.Linear`，且可通过 `model.named_modules()` 获取模块名。
- **运行模式**：该 Processor 为 **data-free** 算法，不依赖校准数据。

## 原理和实现

### 原理

对线性层权重 \(W\) 进行低秩分解：

1. 将权重转换为 `float32`，以保证 SVD 计算的数值稳定性：
   - `weight_float = weight.float()`
2. 设定秩：`rank = config.rank`
3. 执行分解：
   - `U, S, V = torch.svd_lowrank(weight_float, q=rank)`
   - `U [out_dim, rank]`，`S [rank]`，`V [in_dim, rank]`
4. 构建低秩参数：
   - `svd_lowrank_l1 = V[:, :rank].t()`          （`[rank, in_dim]`）
   - `svd_lowrank_l2 = U[:, :rank] * S[:rank]`   （`[out_dim, rank]`）
5. 重构低秩近似：
   - `reconstructed = svd_lowrank_l2 @ svd_lowrank_l1`
6. 计算残差权重：
   - `residual = original_weight - reconstructed`

处理后：

- 将 `weight` 替换为 `residual`；
- 将 `svd_lowrank_l1`、`svd_lowrank_l2` 以参数形式保存在对应的 `Linear` 模块中；
- 通过 Hook IR 将层包装为 `SVDResidualWrapper`，前向时执行“残差主通路 + 低秩旁路”并相加

### 前向等价关系

以单个线性层为例：

- 原始权重：$W$
- 低秩近似：$W_\text{low} = USV^\top$
- 残差权重：$R = W - W_\text{low}$

则：

1. 主通路（残差）：
   - `residual_out = wrapped_module(x)`  （内部权重已是 `R`）
2. 旁路（低秩两段线性）：
   - `lowrank_hidden = F.linear(x, svd_lowrank_l1)`  （即先过 `V^T`）
   - `lowrank_out = F.linear(lowrank_hidden, svd_lowrank_l2)`  （再过 `U*S`）
3. 汇总：
   - `out = residual_out + lowrank_out`
   - 等价于使用原始权重 $W$ 的线性变换（在不改变 bias 的前提下）。

### 处理范围

满足以下条件的 `nn.Linear` 会被处理：

- `isinstance(submodule, nn.Linear)`
- 模块名命中 `include`
- 模块名不命中 `exclude`

`post_run` 阶段会对未命中（且非 `"*"`）的模式给出告警。

### 实现结构

- **Processor**：`msmodelslim/processor/svd_residual/processor.py`
  - `decompose()`：遍历并筛选模块
  - `_decompose_linear_layer()`：分解、残差替换、参数注册
  - `_perform_svd_decomposition()`：执行 `svd_lowrank`
  - `_reconstruct_weight_from_svd_params()`：按约定重构 `USV^T`
  - `_register_or_update_svd_params()`：注册/更新低秩参数
  - `set_hook_ir()` / `_register_hook_for_linear()`：注册 Hook IR
- **IR**：`msmodelslim/ir/svd_residual.py`
  - `SVDResidualWrapper`：执行双通路前向
  - `SVDResidualHookIR`：在转换阶段包装模块

## 功能与流程

### 1. Processor 生命周期

1. 初始化：读取 `rank/include/exclude`
2. `process`：`decompose(prefix, module)`，遍历并分解目标 `Linear`
3. `postprocess`：`set_hook_ir(request.module)` 注册 Hook IR
4. `post_run`：打印未命中 pattern 告警

### 2. 参数注册与权重替换

对每个目标 `Linear`：

- 执行 SVD 得到 `svd_lowrank_l1/l2`
- `reconstructed = svd_lowrank_l2 @ svd_lowrank_l1`
- `linear.weight = original_weight - reconstructed`
- 将 `svd_lowrank_l1/l2` 转回原 `dtype/device` 后注册为 `requires_grad=False` 参数

### 3. Hook 与 Wrapper

- `SVDResidualHookIR.__call__` 不改输入，仅用于承载包装信息
- `wrapper_module()` 返回 `SVDResidualWrapper` 并移除 hook
- `SVDResidualWrapper.forward()`：
  - `residual_out = wrapped_module(x)`
  - `lowrank_hidden = F.linear(x, svd_lowrank_l1)`
  - `lowrank_out = F.linear(lowrank_hidden, svd_lowrank_l2)`
  - `return residual_out + lowrank_out`

## 配置与使用说明



### YAML 配置示例

以下为在 `spec.process` 中使用 SVDResidual 的完整示例：

```yaml
spec:
  process:
    - type: "svd_res"                 # 处理器类型标识
      rank: 32                        # 低秩分解的秩，越小压缩越强，近似误差越大
      include: ["*"]                  # 包含的层，支持通配符
      exclude: ["*lm_head*"]          # 排除的层，例如输出头等敏感模块
```

### YAML 字段详解

| 字段名  | 作用           | 说明 |
|---------|----------------|------|
| type    | 处理器类型标识 | 固定值 `"svd_res"`，用于标识这是一个 SVD 残差处理器。 |
| rank    | 低秩分解的秩   | 大于 0 的整数，控制近似的秩，默认为 32。 |
| include | 包含的层       | 字符串列表，支持通配符匹配，匹配的是 `model.named_modules()` 返回的完整模块路径。 |
| exclude | 排除的层       | 字符串列表，支持通配符匹配，用于显式排除不希望进行 SVD 分解的模块。 |

## 模型适配与命名要求

### 模块命名约定

- Processor 通过 `module.named_modules()` 获取模块名称。
- `include` / `exclude` 中的模式需要与 `named_modules()` 返回的完整路径严格一致（支持通配符），例如：
  - `"model.layers.0.self_attn.o_proj"`
  - `"model.layers.*.mlp.up_proj"`

### 适用模型类型

- 典型的 Transformer / 大语言模型结构，只要线性层使用 `nn.Linear` 实现，且模块名称可通过 `named_modules()` 获取即可。
- 可以与其他 Processor（如量化、离群值抑制等）组合使用，具体顺序根据任务配置而定。

### 与 IR 系统的交互

- SVDResidual 的 Hook IR（`SVDResidualHookIR`）遵循通用的 IR Hook 接口：
  - 可与导出/转换流水线对接，在构建 IR 图时自动将线性层转换为 `SVDResidualWrapper`。
  - 对上层调用者而言，仅需配置 Processor，不需要关心底层 Hook 与 Wrapper 的具体细节。

## FAQ

### 1. 为什么采用“残差 + 低秩分支”？

- **现象**：直接用低秩近似 $USV^\top$ 代替原始权重可能导致精度下降。
- **方案**：将原始权重拆分为残差部分与低秩部分：
  - 残差部分存储那些无法通过低秩近似表达的细节；
  - 低秩部分集中表达权重的主体结构；
  - 推理时两者相加，输出与原始线性层等价，为后续压缩提供更精细的控制粒度。

### 2. rank 怎么选？

- 较大的 `rank` 能更好地拟合原始权重，但低秩压缩效果较弱；
- 较小的 `rank` 能够获得更强的压缩效果，但可能引入更大的近似误差；
- 可以根据模型规模与精度要求进行网格搜索或经验选取（如 8、16、32、64 等）。

### 3. 为什么先转 float32 再 SVD？

- 对于 `float16` / `bfloat16` 等低精度权重，直接执行 SVD 易产生数值不稳定；
- 转换为 `float32` 能使 SVD 计算在数值上更加稳定；
- 分解完成后，再将得到的低秩矩阵转换回原始 `dtype` 与 `device`，保证兼容训练/推理环境。

### 4. 如何确认哪些层被分解？

- 查看日志中关于未匹配模式的告警信息；
- 在代码中枚举模型的 `named_modules()`，确认名称是否与 `include` / `exclude` 模式一致；
- 运行 Processor 后检查目标 `Linear` 层是否多出了 `svd_lowrank_l1` / `svd_lowrank_l2` 参数。
