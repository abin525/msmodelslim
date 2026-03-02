## SVDResidual：线性层低秩残差重构算法说明

## 简介

- **概述**：SVDResidual（SVD 低秩残差）是一种针对 `nn.Linear` 层进行低秩分解并以“残差 + 低秩重构”方式还原原始权重的算法。该算法通过对权重矩阵做低秩近似，将主要信息压缩到两个低秩矩阵中，并将剩余部分以残差形式保留，从而在保持精度的前提下，为后续压缩与部署提供更灵活的表示方式。
- **核心思想**：对线性层权重 $W \in \mathbb{R}^{\text{out} \times \text{in}}$ 做低秩分解：
  - $W \approx U S V^\top$，其中 $U \in \mathbb{R}^{\text{out} \times r}$、$S \in \mathbb{R}^{r}$、$V \in \mathbb{R}^{\text{in} \times r}$，$r$ 为秩。
  - 将 $US$ 记作左低秩矩阵 `svd_lowrank_left`，$V^\top$ 记作右低秩矩阵 `svd_lowrank_right`。
  - 将线性层原始权重替换为残差 $R = W - USV^\top$，前向时再显式加上 $USV^\top$，从而等价于使用原始权重。

## 使用前准备

- **安装要求**：已安装 `msModelSlim` 工具，详情请参见[《msModelSlim工具安装指南》](../install_guide.md)。
- **模型要求**：模型使用标准的 `torch.nn.Linear` 作为全连接层，且在 `model.named_modules()` 中能正确获取模块名称路径。
- **运行模式**：该 Processor 为 **data-free** 算法，不依赖校准数据集。

## 原理和实现

### 原理

对线性层权重 $W$ 进行低秩分解：

1. 将权重转换为 `float32`，以保证 SVD 计算的数值稳定性：
   - `weight_float = weight.float()`
2. 设定秩 $r = \text{rank}$（由配置指定）：
3. 使用 `torch.svd_lowrank` 进行低秩分解（适合大矩阵）：
   - `U, S, V = torch.svd_lowrank(weight_float, q=rank)`
   - 这里 `U [out_dim, rank]`，`S [rank]`，`V [in_dim, rank]`
4. 构造低秩矩阵：
   - `svd_lowrank_left = U[:, :rank] * S[:rank]`
   - `svd_lowrank_right = V[:, :rank].t()`  （$V^\top$）
5. 重构近似权重：
   - `reconstructed = svd_lowrank_left @ svd_lowrank_right`
6. 计算残差权重：
   - `residual = original_weight - reconstructed`

在线性层中：

- 将 `weight` 替换为 `residual`；
- 将 `svd_lowrank_left`、`svd_lowrank_right` 以参数形式保存在对应的 `Linear` 模块中；
- 在推理图中，通过 IR Hook 将 `Linear` 包装成 `SVDResidualWrapper`，前向时显式加上低秩部分的输出，从而恢复等价的原始输出。

### 前向等价关系

以单个线性层为例：

- 原始权重：$W$
- 低秩近似：$W_\text{low} = USV^\top$
- 残差权重：$R = W - W_\text{low}$

则前向输出：

1. 残差部分输出：
   - `residual_out = Linear(x; R, b)`  （内部使用残差权重）
2. 低秩部分输出：
   - `lowrank_weight = svd_lowrank_left @ svd_lowrank_right`
   - `lowrank_out = F.linear(x, lowrank_weight, bias=None)`
3. 总输出：
   - `out = residual_out + lowrank_out`
   - 等价于使用原始权重 $W$ 的线性变换（在不改变 bias 的前提下）。

### 处理范围

Processor 通过 `include` / `exclude` 配置与模块名匹配：

- **处理对象**：满足以下条件的 `nn.Linear` 模块：
  - `isinstance(submodule, nn.Linear)` 为真；
  - 模块完整路径名称在 `include` 模式集中；
  - 模块完整路径名称不在 `exclude` 模式集中。
- **未命中模式告警**：对于 `include` / `exclude` 中未实际匹配到任何模块的模式（除 `"*"` 通配符外），会在 `post_run` 阶段打印告警日志，帮助快速发现配置问题。

### 实现结构

- **Processor 实现位置**：`msmodelslim/processor/svd_residual/processor.py`
  - `SVDResidualProcessorConfig`：配置项定义。
  - `SVDResidualProcessor`：核心处理器逻辑，包括：
    - `decompose()`：遍历模块并执行 SVD 分解；
    - `_decompose_linear_layer()`：对单个 `Linear` 层进行分解与残差替换；
    - `_perform_svd_decomposition()`：封装 SVD 低秩分解逻辑；
    - `set_hook_ir()` / `_register_hook_for_linear()`：为已分解的线性层注册前向 Hook IR。
- **IR 实现位置**：`msmodelslim/ir/svd_residual.py`
  - `SVDResidualWrapper`：包装 `Linear` 层，在前向中将残差输出与低秩输出相加；
  - `SVDResidualHookIR`：Hook 层 IR，用于将原始模块包装为 `SVDResidualWrapper`。

## 功能与流程

### 1. Processor 生命周期

以 `SVDResidualProcessor` 为例，其运行流程大致如下：

1. **初始化**：
   - 读取配置 `rank`、`include`、`exclude` 等；
   - 构造 `ConfigSet` 以支持通配符匹配模块名。
2. **process 阶段**：
   - 调用 `decompose(prefix, module)`：
     - 为保证可复现性，先调用 `seed_all(seed=DEFAULT_SEED, mode=True)`；
     - 遍历 `module.named_modules(prefix=prefix)`；
     - 对每个子模块，若满足 `_should_process_module()` 判定条件，则调用 `_decompose_linear_layer()`。
3. **postprocess 阶段**：
   - 调用 `set_hook_ir(request.module)`，为目标模块下的 `Linear` 子模块注册 `SVDResidualHookIR` 前向 hook；
   - Hook 在第一次触发包装后会移除自身，以避免重复包装。
4. **post_run 阶段**：
   - 调用 `_warning_unmatched_pattern()` 打印未命中 `include` / `exclude` 模式的告警信息。

### 2. SVD 分解与参数注册

对于每个被选中的 `nn.Linear` 层：

- 读取原始权重张量 `original_weight`，记录其 `dtype` 与 `device`；
- 在 `float32` 精度下执行 `torch.svd_lowrank`；
- 将得到的 `svd_lowrank_left`、`svd_lowrank_right`：
  - 转回原始 `dtype` 和 `device`；
  - 以不参与梯度更新（`requires_grad=False`）的 `nn.Parameter` 形式挂载到该 `Linear` 模块上：
    - `svd_lowrank_left` 参数名：`"svd_lowrank_left"`
    - `svd_lowrank_right` 参数名：`"svd_lowrank_right"`
- 将 `linear_layer.weight` 替换为残差权重 `residual`。

### 3. Hook 与 Wrapper 行为

- `SVDResidualHookIR`：
  - 在前向前 hook 中被调用，但本身不修改输入，只负责在图构建/导出阶段将模块替换为 `SVDResidualWrapper`；
  - `wrapper_module()` 返回一个 `SVDResidualWrapper` 实例，并移除 hook 句柄。
- `SVDResidualWrapper`：
  - 内部持有：
    - `wrapped_module`：原始的 `Linear` 层（其权重已经是残差）；
    - `svd_lowrank_left`、`svd_lowrank_right`：低秩参数；
  - 前向逻辑：
    - `residual_out = wrapped_module(x)`；
    - `lowrank_weight = svd_lowrank_left @ svd_lowrank_right`；
    - `lowrank_out = F.linear(x, lowrank_weight, bias=None)`；
    - `return residual_out + lowrank_out`。

## 配置与使用说明

### 作为 Processor 使用

在任务配置中，可以将 SVDResidual 作为一个 Processor 使用，例如：

```yaml
- type: "svd_res"                     # 固定为 `svd_res`，用于指定 Processor 类型
  rank: 32                            # 整数, > 0, 默认 32，SVD 低秩分解的秩
  include:                            # 包含的线性层，支持通配符
    - "*"
  exclude:                            # 排除的层，支持通配符
    - "*lm_head*"
```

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

### 1. 为什么要使用“残差 + 低秩”的形式？

- **现象**：直接用低秩近似 $USV^\top$ 代替原始权重可能导致精度下降。
- **方案**：将原始权重拆分为残差部分与低秩部分：
  - 残差部分存储那些无法通过低秩近似表达的细节；
  - 低秩部分集中表达权重的主体结构；
  - 推理时两者相加，输出与原始线性层等价，为后续压缩/裁剪/蒸馏等提供更精细的控制粒度。

### 2. rank 如何选择？

- **经验建议**：
  - 较大的 `rank` 能更好地拟合原始权重，但低秩压缩效果较弱；
  - 较小的 `rank` 能够获得更强的压缩效果，但可能引入更大的近似误差；
  - 可以根据模型规模与精度要求进行网格搜索或经验选取（如 8、16、32、64 等）。

### 3. 为什么在 SVD 前要转换为 float32？

- **原因**：
  - 对于 `float16` / `bfloat16` 等低精度权重，直接执行 SVD 易产生数值不稳定；
  - 转换为 `float32` 能使 SVD 计算在数值上更加稳定；
  - 分解完成后，再将得到的低秩矩阵转换回原始 `dtype` 与 `device`，保证兼容训练/推理环境。

### 4. 如何确认哪些模块实际被分解了？

- **方法**：
  - 查看日志中关于未匹配模式的告警信息；
  - 在代码中枚举模型的 `named_modules()`，确认名称是否与 `include` / `exclude` 模式一致；
  - 运行 Processor 后检查目标 `Linear` 层是否多出了 `svd_lowrank_left` / `svd_lowrank_right` 参数。

### 5. 是否会影响训练或微调？

- 当前实现将低秩矩阵注册为 `requires_grad=False` 的参数，残差权重同样默认不参与更新：
  - 适用于 **推理前静态处理 / 导出前处理** 场景；
  - 若要用于带梯度的训练/微调场景，需要结合上层训练逻辑进行额外适配（例如显式解冻残差或低秩参数）。

