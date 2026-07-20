# QuaRot：基于旋转的离群值抑制算法说明

## 简介

- **来源**：学术研究/业界 proposed 方法。
- **概述**：QuaRot (Quantization with Rotation)
  是一种用于大语言模型量化的创新算法，通过数学变换有效抑制激活张量中的离群值。该算法通过对权重和激活值进行特定的旋转变换，将离群值“分散”到多个通道中，从而在量化前显著平滑数据的分布，有效降低量化误差。
- **核心思想**：QuaRot 的核心思想是应用一个精心构造的正交变换（旋转矩阵），使得变换后的激活张量在每个通道上的最大值尽可能均衡，从而避免单个通道因存在极端离群值而需要过大的缩放因子，进而提升整体量化精度。

## 使用前准备

安装 msModelSlim 工具，详情请参见[《msModelSlim工具安装指南》](../../../install_guide/install_guide.md)。

## 原理和实现

### 原理

1. **核心概念**：
   QuaRot 采用正交旋转矩阵**（如 Hadamard 矩阵）对模型权重和激活值进行变换。正交矩阵满足 Q × Qᵀ = I 的关键性质，确保变换前后模型数学等价。
2. **旋转变换操作：**
   对权重矩阵 W 应用变换：`W' = Qᵀ × W`。
   对激活值 X 应用变换：`X' = X × Q`。
   变换保持计算等价：`X' × W' = (X × Q) × (Qᵀ × W) = X × W`。
3. **计算不变性**：
   旋转变换保持 Transformer 各层的输入-输出映射关系不变。即使层间包含 RMSNorm 操作，因 `RMSNorm(X) = RMSNorm(X × Qᵀ) × Q`
   ，计算不变性依然成立。
4. **优化效果**：
   通过旋转重新分布参数，有效抑制激活值中的离群值，使数值分布更平滑，显著降低后续量化操作的误差，为低比特量化奠定基础。

### 实现

#### 代码实现

算法在 [msmodelslim/processor/quarot/offline_quarot/quarot.py](../../../../../msmodelslim/processor/quarot/offline_quarot/quarot.py) 中实现。

#### 处理流程时序图

以下时序图展示了QuaRot算法的完整处理流程，包括Runner、QuaRotProcessor、ModelAdapter和LAOSOnlineRotationProcessor之间的交互：

![QuaRot处理流程时序图](../figures/quarot_processing_sequence_diagram.png)

#### pre_run阶段

pre_run阶段在Runner开始逐层调度前执行，主要完成以下操作：

**从模型适配器获取配置信息：**

- 调用`adapter.get_ln_fuse_map()`获取LayerNorm与Linear层的融合映射，返回`(pre_run_fused_ln, fused_map)`，其中
  `pre_run_fused_ln`用于pre_run阶段，`fused_map`保存用于后续preprocess阶段。
- 调用`adapter.get_bake_names()`获取需要mean融合的Linear层名称列表，返回`(pre_run_bake_names, bake_names)`。
- 调用`adapter.get_rotate_map(block_size)`获取旋转映射对，返回`(pre_run_pairs, rotate_pairs)`，其中`pre_run_pairs`
  用于pre_run阶段（通常包含embedding层的旋转），`rotate_pairs`保存用于后续preprocess阶段。

**执行pre_run阶段的旋转操作：**

- 将`pre_run_pairs`转换为`RotateCommand`列表。
- 执行`_fuse_norm(pre_run_fused_ln)`：融合LayerNorm和Linear层，将LayerNorm的权重融合到Linear层，并将LayerNorm权重置为1。
- 执行`_bake_mean(pre_run_bake_names)`：将mean融合到Linear层权重中（通常为空列表）。
- 执行`_rotate(pre_run_commands)`：对指定层（如`model.embed_tokens`）执行旋转操作。

**准备后续循环中的旋转命令：**

- 将`rotate_pairs`转换为`RotateCommand`列表并保存到`self.rotate_commands`，供preprocess阶段使用。

**导出全局旋转信息（可选）：**

- 若配置项`export_extra_info`为 True，则向首个旋转目标模块注册`QuaRotExtraInfoHookIR`，在保存阶段额外导出 QuaRot 全局旋转矩阵信息。
- 导出后在量化保存目录中会新增：
  - `optional/quarot.safetensors`：包含 key 为 `global_rotation` 的 tensor，该 tensor 即 QuaRot 使用的全局旋转矩阵 `Q`。
  - `quant_model_description.json` 中新增 `optional.quarot` 域：用于描述上述额外导出件，便于推理侧按描述加载。
- `optional.quarot` 的结构如下：

```jsonc
{
  "optional": { // 可选导出件总入口
    "quarot": { // QuaRot 额外导出域
      "rotation_map": { // 旋转信息映射表
        "global_rotation": "optional/quarot.safetensors" // 全局旋转矩阵文件（相对路径）
      }
    }
  }
}
```

- 若 `export_extra_info` 为 False，则不注入该 Hook，也不会导出上述信息。

**在线旋转初始化（可选）：**

- 如果配置中`online: True`，调用`online_processor.pre_run()`：
    - 获取可用设备（npu/cuda/cpu）。
    - 从适配器获取`num_attn_heads`和`head_dim`。
    - 创建在线旋转矩阵（rot1, rot2, rot_online_o_proj）和identity矩阵。
    - 创建`QuarotOnlineRotationInfo`对象保存旋转信息。

#### preprocess阶段

preprocess阶段在Runner调度每个DecoderLayer时执行，逐层处理每个decoder层。

**根据prefix过滤该层相关的操作：**

- 从`request.name`提取prefix（如`"model.layers.0"`）。
- 调用`_filter_fused_map(prefix)`：从`self.fused_map`中过滤出该层相关的LayerNorm融合映射，并从`self.fused_map`中移除。
- 调用`_filter_bake_names(prefix)`：从`self.bake_names`中过滤出该层相关的bake名称，并从`self.bake_names`中移除。
- 调用`_filter_commands(prefix)`：从`self.rotate_commands`中过滤出该层相关的旋转命令，并从`self.rotate_commands`中移除。

**执行该层的旋转操作：**

- 执行`_fuse_norm(fused_map)`：融合该层的LayerNorm和Linear层（如`input_layernorm`与`q_a_proj`的融合）。
- 执行`_bake_mean(bake_names)`：将该层的mean融合到Linear层权重中。
- 执行`_rotate(rotate_commands)`：执行该层的旋转操作，旋转操作的具体内容来自模型适配器。

**在线旋转操作（可选）：**

- 如果配置中`online: True`，调用`online_processor.preprocess(request)`：
    - 从适配器获取该层的`ov_pairs`（o_proj和v_proj的映射对）和`up_down_pairs`（up_proj和down_proj的映射对）。
    - 提取`layer_idx`。
    - 如果满足条件，执行`online_rotate_o_proj_input()`对o_proj的输入进行在线旋转。
    - 如果`layer_idx`在`down_proj_online_layers`配置中，执行`online_rotate_down_proj()`
      对down_proj进行在线旋转（使用Kronecker积旋转矩阵）。
    - 为down_proj注册`QuarotKroneckerRotationHookIR`，为o_proj注册`QuarotHeadsRotationHookIR`，这些HookIR在前向传播时执行旋转操作。

#### post_run阶段

post_run阶段在Runner结束调度后执行，主要完成以下操作：

- 执行剩余的融合、bake和旋转操作（处理`self.fused_map`、`self.bake_names`和`self.rotate_commands`中剩余的内容）。
- 清理状态，清空所有保存的映射和命令列表。
- 如果启用了在线旋转，调用`online_processor.post_run()`，将HookIR转换为WrapperIR。

## 适用要求

- **模型结构限制**：当前的适配器已支持Qwen3 Dense模型系列、Qwen3 MOE模型系列、DeepSeek-V3/R1系列。
- **张量并行限制**：若在配置中启用了在线旋转，在使用推理引擎以TP并行的方式进行部署时，需要保证`tp_size`为2的幂，并且`tp_size`需要小于等于QuaRot的配置参数`max_tp_size`，否则必然导致精度异常。
- **在线旋转限制**：使用在线旋转通常可以获得更好的精度，但需要在部署时插入在线旋转的算子，这依赖于推理框架的支持，也会一定程度降低性能，在推理引擎都支持的背景下，用户需要自行权衡精度与性能。

## 功能介绍

### 模型支持

QuaRot算法目前支持以下模型系列：

| 模型系列                 | 具体模型                                                                                                     | 基础旋转 | 在线旋转 | 备注                        |
|----------------------|----------------------------------------------------------------------------------------------------------|------|------|---------------------------|
| **Qwen3 Dense系列**    | Qwen3-8B<br>Qwen3-14B<br>Qwen3-32B                                                                       | ✓    | ✓    | 支持完整的QuaRot功能，包括基础旋转和在线旋转 |
| **Qwen3 MOE系列**      | Qwen3-30B<br>Qwen3-235B                                                                                  | ✓    | ✗    | 支持基础旋转功能                  |
| **DeepSeek-V3/R1系列** | DeepSeek-V3<br>DeepSeek-V3-0324<br>DeepSeek-R1<br>DeepSeek-R1-0528<br>DeepSeek-V3.1<br>DeepSeek-V3.2-Exp | ✓    | ✗    | 支持基础旋转功能                  |
| **Qwen3-VL系列** | Qwen3-VL-32B | ✓    | ✗    | 支持基础旋转功能                  |
| **Qwen3-VL-MoE系列** | Qwen3-VL-235B-A22B<br>Qwen3-VL-30B-A3B | ✓    | ✗    | 支持基础旋转功能                  |

**说明**：

- **基础旋转**：所有支持的模型都实现了`QuaRotInterface`接口，支持基础旋转功能。
- **在线旋转**：目前仅Qwen3 Dense系列模型实现了`LAOSOnlineRotationInterface`接口，支持在线旋转功能。如需使用在线旋转，请配置
  `online: True`。
- 对于未实现在线旋转接口的模型，配置`online: True`会导致错误。

### YAML配置示例

作为Processor使用，YAML配置示例如下：

```yaml
spec:
  process:
    - type: "quarot"                     # 固定为 `quarot`，用于指定 Processor 类型。
      online: False                      # 控制是否启用在线旋转，默认为 False。
      block_size: -1                     # 旋转矩阵启用块对角矩阵时每个块的大小, 取值范围为-1或2的幂次方，如果大于0必须为2的幂，若为-1，表示不进行块对角矩阵处理
      max_tp_size: 4                     # 最大张量并行大小，默认为4，仅在启用在线旋转时生效，必须大于0且为2的幂，拉起模型时设置的tp值必须<=max_tp_size
      down_proj_online_layers: [ ]       # 用于指定哪些层的down_proj使用在线旋转，默认为空
      export_extra_info: True            # 是否导出全局旋转矩阵：使用 ascend_v1_saver 时在量化权重路径下生成 optional 目录及 quant_model_description.json 追加字段，默认为 True
```

### YAML配置字段详解

| 字段名                     | 作用             | 类型           | 说明                                          | 默认值        |
|-------------------------|----------------|--------------|---------------------------------------------|------------|
| type                    | 处理器类型标识        | `string`     | 固定值，用于标识这是一个QuaRot量化处理器                     | `"quarot"` |
| online                  | 在线旋转开关         | `bool`       | 是否启用在线旋转，True表示使用在线旋转，False表示不使用            | `False`    |
| block_size              | 旋转矩阵的对角块大小     | `int`        | 旋转矩阵的对角块大小，取值范围为-1或大于0的2的幂，若为-1表示不进行块对角矩阵处理 | `-1`       |
| max_tp_size             | 最大张量并行大小       | `int`        | 该配置项仅在启用在线旋转时生效，最大张量并行大小，必须大于0且为2的幂或等于1     | `4`        |
| down_proj_online_layers | 指定使用在线旋转的down层 | `array[int]` | 用于指定哪些层的down_proj使用在线旋转，类型为由层索引组成的列表        | `[]`       |
| export_extra_info       | 是否导出全局旋转信息     | `bool`       | 为 True 时注入相应 HookIR；若使用 ascend_v1_saver，会在量化权重路径下生成 optional 目录保存额外 safetensors（含 QuaRot 全局旋转矩阵），并在 quant_model_description.json 中追加描述字段；为 False 则不导出 | `True`     |

### 离线自检配置

QuaRot离线自检通过通用`lossless_check`容器运行。容器使用项目标准数据集和
模型Adapter已有的逐层请求，在同一请求内依次执行处理前前向、QuaRot处理、
处理后前向、语义对齐和比较。比较完成后立即释放激活与Hook，不累积整网hidden states。

自检不是data-free流程。输入必须经过数据集加载、Adapter的`handle_dataset`和
`generate_model_forward`，容器不会自行构造token、图像、音频或hidden states。
模型整网forward、MTP预处理、输出头和其他特殊前向边界均由Adapter负责，
自检容器不会修改模型Adapter，也不会合成额外的模型前向请求。Adapter未实现
`generate_model_forward`时，自检会告警并跳过输入输出比较，嵌套处理器仍按原流程执行。
因此，Adapter具备前向能力且自检实际启用时，容器固定按非data-free流程获取数据；
只有自检因Adapter能力不足而关闭时，容器才沿用全部嵌套处理器原本的data-free属性。

使用自检时，只配置一个`lossless_check`处理器，并将普通离线`quarot`作为其子配置。
不要在同一流程中再单独配置第二个`quarot`，否则模型权重会被重复处理。
QuaRot自检仅支持`online: False`。

YAML配置示例如下：

```yaml
spec:
  dataset: test.json                    # 使用项目标准数据集入口；可先用1至2条代表性样本快速自检。
  process:
    - type: "lossless_check"             # 通用无损自检容器。
      patterns:                           # 可选，仅检查匹配的结构；默认检查全部结构。
        - "model.layers.0.self_attn.*_proj"
      configs:                           # 按列表顺序处理，按逆序恢复到共同语义空间。
        - type: "quarot"                # QuaRot作为子处理器运行。
          online: False                  # 自检仅支持离线QuaRot。
          block_size: -1                 # 与普通QuaRot处理器含义一致。
          export_extra_info: True        # 控制是否导出全局旋转信息。
```

`dataset`沿用快速量化的标准数据集配置。上例中的`test.json`会从`lab_calib`目录解析；
也可以填写符合当前模型Adapter要求的JSON/JSONL相对路径或绝对路径。建议先使用1至2条
能正常触发目标结构的代表性样本完成快速自检；条件专家模型需要补充覆盖必验路由的样本。
文本、多模态字段及模型入参均由对应Adapter的`handle_dataset`构造，Processor不会猜测或生成输入。

字段说明如下：

| 字段名 | 作用 | 类型 | 说明 | 默认值 |
| --- | --- | --- | --- | --- |
| type | 容器类型标识 | `string` | 外层固定为`lossless_check` | `"lossless_check"` |
| configs | 子处理器列表 | `array[object]` | 至少包含一个支持无损自检协议的处理器；处理顺序与列表一致 | 无 |
| patterns | 检查结构范围 | `array[string]` | 大小写敏感通配符匹配完整结构名；仅过滤检查范围 | `["*"]` |
| configs[].type | 子处理器类型 | `string` | QuaRot自检固定为`quarot` | `"quarot"` |
| configs[].online | 在线旋转开关 | `bool` | 自检仅支持`False` | `False` |
| configs[].block_size | 旋转矩阵的对角块大小 | `int` | 与普通QuaRot处理器含义一致 | `-1` |
| configs[].export_extra_info | 是否导出全局旋转信息 | `bool` | 与普通QuaRot处理器一致 | `True` |

容器会同时捕获Adapter已有请求范围内目标线性层的input和output，并按真实调用顺序逐次比较。
同一结构被多次调用时，每次调用使用独立的`invocation`编号。QuaRot右旋会恢复
处理后input的坐标，左旋会恢复处理后output的坐标；同一目标存在多条命令时
按严格逆序恢复。Norm融合、bake mean和split旋转会进入相应的共同语义空间。
MTP、输出头等特殊边界仅在Adapter已有逐层请求暴露对应结构时进入检查。

`patterns`是自检容器唯一的结构范围配置。多个pattern取并集，同一结构只检查一次；
未命中的pattern会在本轮结束时统一告警。范围外结构仍按原流程完成QuaRot处理，
但不会进入input/output比较，也不会产生缺失或未执行错误。范围内理论结构不存在时报告
`structure_not_found`；模型中存在但Adapter逐层请求未暴露，或在处理前后两次前向中均未执行的结构，
写入`skipped_targets`并告警。若结构只在其中一次前向执行，则按调用次数不一致直接失败。部分范围下，
只有当前请求的全部理论目标都被选中时才比较请求整体输出，避免范围外结构变化污染范围内结论。

容器会在内部保证两次前向具有可比性：比较期间临时使用评估态，处理后前向前回放
Python、CPU及已初始化加速器的随机状态，并在退出时逐模块恢复原训练状态。内部前向使用
`no_grad`；成功后随机状态等价于只执行一次正式处理后前向，异常时恢复到请求开始前状态。
这些行为无需配置，也不会新增公开的eval、seed或deterministic参数。

误差阈值由容器根据处理前后Tensor的实际dtype和数值尺度自动推导，普通用户无需配置`atol`或`rtol`。空Tensor可正常比较；shape、dtype、device、非有限值和数值不一致会使用不同的`reason`。异常日志包含`processor`、`request`、`structure`、`side`、`invocation`、`path`、`metric_name`、`metric_value`、`threshold`、`max_relative_diff`和`normalized_rmse`，且在抛出异常前写入Context。

理论计划中的结构若不存在于模型，结果为`structure_not_found`。若Adapter未实现整网forward，
自检结果为`passed: null`、
`skipped: true`和`skip_reason: adapter_capability_missing`。若部分理论结构未在Adapter请求中被观察到，
已覆盖结构仍会生成检查明细，但整体结果为`passed: null`、
`skip_reason: target_not_observed`，且通过`skipped_targets`明确列出未覆盖项，
不会把不完整检查计为通过。条件专家模型应提供能覆盖必验路由的校准样本。

运行结果写入Context的`lossless_check.state.result`。结果只保留可序列化的检查摘要，
不保存Tensor、Module、Hook或Session。当前容器不支持分布式执行，也不支持需要
KV Cache的子处理器。

## 模型适配

### 接口与数据结构

该接口组用于使能模型自主适配QuaRot算法。QuaRot算法包含两个模型适配接口：`QuaRotInterface`（基础旋转接口）和
`LAOSOnlineRotationInterface`（在线旋转接口）。如果只需要基础旋转功能，只需实现`QuaRotInterface`；如果需要在线旋转功能，需要同时实现两个接口。

#### 数据结构

```python

class QuaRotMode(Enum):
    HADAMARD = "hadamard"
    BLOCK_HADAMARD = "block_hadamard"
    BLOCK_HADAMARD_SHIFTED = "block_hadamard_shifted"

class RotSide(Enum):
    """旋转方向枚举"""
    LEFT = "left"  # 左旋转
    RIGHT = "right"  # 右旋转

@dataclass
class RotateCommand:
    """旋转命令数据类"""
    target: str  # 目标模块名称
    rot: Any  # 旋转矩阵
    side: RotSide  # 旋转方向

@dataclass
class RotatePair:
    """旋转对数据类，包含左旋转和右旋转的映射"""
    left_rot: Dict[str, Any]  # 左旋转映射：{模块名: 旋转矩阵}
    right_rot: Dict[str, Any]  # 右旋转映射：{模块名: 旋转矩阵}
```

#### QuaRotInterface（基础旋转接口）

```python

class QuaRotInterface:
    """QuaRot基础旋转接口，用于模型适配基础旋转功能"""

    # 静态方法：创建旋转矩阵
    @staticmethod
    def get_rotate_command(mode: QuaRotMode,
                           size: int,
                           block_size: int = -1,
                           rot_step: int = 1,
                           eye_step: tuple = (-1,)) -> torch.Tensor:
        """
        创建旋转矩阵

        Args:
            mode: 旋转模式（如HADAMARD、BLOCK_HADAMARD等）
            size: 矩阵大小
            block_size: 块大小，-1表示不使用块对角矩阵
            rot_step: 旋转步长
            eye_step: 单位矩阵步长

        Returns:
            旋转矩阵
        """
        ...

    @abstractmethod
    def get_ln_fuse_map(self) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
        """
        获取LayerNorm与Linear层的融合映射

        Returns:
            包含两个字典的元组：
            - pre_run_fused_ln (Dict[str, List[str]]): pre_run阶段的融合映射
            - fused_map (Dict[str, List[str]]): preprocess阶段的融合映射
            字典的key为LayerNorm层名称，value为需要融合的Linear层名称列表
        """
        ...

    @abstractmethod
    def get_bake_names(self) -> Tuple[List[str], List[str]]:
        """
        获取需要mean融合的Linear层名称列表

        当模型使用nn.LayerNorm时，需要在LayerNorm之前的Linear层进行mean融合。
        通常不需要配置。

        Returns:
            包含两个列表的元组：
            - pre_run_bake_names (List[str]): pre_run阶段的bake名称列表
            - bake_names (List[str]): preprocess阶段的bake名称列表
        """
        ...

    @abstractmethod
    def get_rotate_map(self, block_size: int) -> Tuple[List[RotatePair], List[RotatePair]]:
        """
        获取旋转映射，包括左旋转和右旋转的配置

        Args:
            block_size: 旋转的块大小

        Returns:
            包含两个RotatePair列表的元组：
            - pre_run_pairs (List[RotatePair]): pre_run阶段的旋转映射对列表
              通常用于embedding层的旋转
            - rotate_pairs (List[RotatePair]): preprocess阶段的旋转映射对列表
              通常用于对于decoderlayer层的旋转
        """
        ...
```

#### LAOSOnlineRotationInterface（在线旋转接口）

```python

class LAOSOnlineRotationInterface:
    """QuaRot在线旋转接口，用于模型适配在线旋转功能"""

    @abstractmethod
    def get_head_dim(self) -> int:
        """
        获取注意力头的维度

        Returns:
            注意力头的维度大小
        """
        ...

    @abstractmethod
    def get_num_attention_heads(self) -> int:
        """
        获取注意力头的数量

        Returns:
            注意力头的数量
        """
        ...

    @abstractmethod
    def get_layer_wise_ov_pair(self, decoder_module: nn.Module) -> Dict[nn.Module, nn.Module]:
        """
        获取单个decoder层对应的o_proj和v_proj映射对

        Args:
            decoder_module: decoder层的模块对象

        Returns:
            字典，key为o_proj模块，value为v_proj模块
        """
        ...

    @abstractmethod
    def get_layer_wise_up_down_pair(self, decoder_module: nn.Module) -> Dict[nn.Module, nn.Module]:
        """
        获取单个decoder层对应的up_proj和down_proj映射对

        Args:
            decoder_module: decoder层的模块对象

        Returns:
            字典，key为up_proj模块，value为down_proj模块
        """
        ...
```

### 适配步骤

- **前置要求**：
    - 确保所有返回的模块引用都是实际模型中的模块对象。
    - 模块路径必须与`model.named_modules()`返回的路径完全一致。
    - 返回的字典中的key和value必须是模块的完整路径字符串（如`"model.layers.0.self_attn.q_proj"`）。

- **步骤**：
    1. **实现QuaRotInterface（必需）**：
        - 模型适配器继承`QuaRotInterface`接口，并实现所有抽象方法。
        - 实现`get_ln_fuse_map()`：返回LayerNorm与Linear层的融合映射。
        - 实现`get_bake_names()`：返回需要mean融合的Linear层名称列表（通常返回空列表）。
        - 实现`get_rotate_map(block_size)`：返回旋转映射对，包括pre_run和preprocess阶段的旋转配置。
        - 可参考 [msmodelslim/model/qwen3/model_adapter.py](../../../../../msmodelslim/model/qwen3/model_adapter.py) 或 [msmodelslim/model/deepseek_v3/model_adapter.py](../../../../../msmodelslim/model/deepseek_v3/model_adapter.py) 的实现。

    2. **实现LAOSOnlineRotationInterface（可选，仅当需要在线旋转时）**：
        - 如果配置中`online: True`，需要同时实现`LAOSOnlineRotationInterface`接口。
        - 实现`get_head_dim()`：返回注意力头的维度。
        - 实现`get_num_attention_heads()`：返回注意力头的数量。
        - 实现`get_layer_wise_ov_pair(decoder_module)`：返回o_proj和v_proj的映射对。
        - 实现`get_layer_wise_up_down_pair(decoder_module)`：返回up_proj和down_proj的映射对。

## FAQ

### 旋转矩阵创建失败

**现象**：输入模型的维度暂未被支持，导致旋转矩阵创建失败。

**解决方案**：请先确定指定维度的 Hadamard 矩阵存在，参考 [msmodelslim/processor/quarot/common/hadamard_txt](../../../../../msmodelslim/processor/quarot/common/hadamard_txt) 添加特定维度的矩阵，并在 [msmodelslim/processor/quarot/common/hadamard.py](../../../../../msmodelslim/processor/quarot/common/hadamard.py) 进行补充。

### 张量并行配置错误

**现象**：在使用推理引擎以TP并行的方式进行部署时出现精度异常。

**原因**：`tp_size`不是2的幂，或者`tp_size`大于QuaRot配置的`max_tp_size`。

**解决方案**：
    - 确保`tp_size`为2的幂（如1、2、4、8等）。
    - 确保`tp_size` ≤ `max_tp_size`。
    - 检查推理引擎是否支持在线旋转算子。

### 在线旋转性能问题

**现象**：启用在线旋转后推理性能下降明显。

**原因**：在线旋转需要插入额外的算子，会增加计算开销。

**解决方案**：

- 根据精度要求权衡是否启用在线旋转。
- 考虑仅使用离线旋转（`online: False`）来平衡精度和性能。
- 确保推理框架对在线旋转算子有良好支持。

### 模型适配失败

**现象**：模型适配器无法正确识别模型结构，导致旋转操作插入失败。

**原因**：模型结构不兼容或适配器实现不完整。

**解决方案**：

- 确保模型基于Transformer decoder架构。
- 检查适配器是否正确实现了所有`QuaRotInterface`接口方法（如果启用在线旋转，还需实现`LAOSOnlineRotationInterface`）。
- 参考 [msmodelslim/model/qwen3/model_adapter.py](../../../../../msmodelslim/model/qwen3/model_adapter.py) 或 [msmodelslim/model/deepseek_v3/model_adapter.py](../../../../../msmodelslim/model/deepseek_v3/model_adapter.py) 的实现示例。
