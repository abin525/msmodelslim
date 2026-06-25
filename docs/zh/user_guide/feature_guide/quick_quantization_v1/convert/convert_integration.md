# 权重转换扩展指南

> 面向**开发者**：在不修改 convert 编排骨架的前提下，通过「实现接口 + 注册」接入新的量化模式或 IR 转换路径。

---

## 目录

- [1. 架构概览](#1-架构概览)
- [2. 五个扩展点](#2-五个扩展点)
- [3. 接入前自检](#3-接入前自检)
- [4. 分场景指南](#4-分场景指南)

---

## 1. 架构概览

权重转换流水线：

```text
YAML 配置 → 虚拟模块树 → 源 IR 识别 → IR 路由 → processor 链执行 → 落盘
```

扩展者负责 **识别（QuantMode / SourceIRBinding）** 与 **转换（AutoRoute / ConvertProcessor）**；编排、虚拟树、路由框架保持稳定，通过注册扩展而非改核心代码。

```mermaid
graph LR
  subgraph 扩展者注册
    QM[QuantMode / E1]
    SB[SourceIRBinding / E2]
    AR[AutoRoute / E4]
    P[ConvertProcessor / E3]
  end
  subgraph 运行时
    SI[infer_source_ir]
    VT[VirtualModelTreeBuilder]
    RT[IRRouter 路由解析]
    EX[ConvertExecutor 逐跳 transform]
  end
  QM --> SI
  SB --> VT
  SI --> RT
  AR -.提供预设路径.-> RT
  P -.提供单跳边.-> RT
  RT --> EX
  P --> EX
```

---

## 2. 五个扩展点

| # | 名称 | 注册 API | 何时需要 |
|---|------|----------|----------|
| E1 | 量化模式 `QuantMode` | `register_quant_mode` | 新 `quant_method`、新后缀、dtype 不可判 |
| E2 | 源 IR 绑定 | `register_source_ir_binding` | 新源 IR 需绑定 tensor；可由 E1 自动生成 |
| E3 | 转换算子 | `register_convert_processor` | 新反量化/量化逻辑（IR 图单跳边） |
| E4 | 自动路由 | `register_auto_route` | 新 `(源 IR, 目标 IR)` 或多跳路径 |
| E5 | IR 枚举 | 在 `types.py` 增加 `IRKind` | 库内尚无的 IR 节点 |


---

## 3. 接入前自检

**先对号入座：**

| 你的需求 | 对应场景 |
|----------|----------|
| 仅后缀/字段与内置不一致 | [场景 C](#场景-c为已有模式补充-tensor-后缀别名) |
| 新 4bit 变体 → BF16（`FLOAT`） | [场景 A](#场景-a新增量化模式并反量化到-float) |
| 已有源 IR → 新目标 IR | [场景 B](#场景-b已有源-ir新增目标-ir) |
| 只加一条 IR 转换边 | [场景 D](#场景-d仅新增单跳转换边) |
| 模式、识别、算子、路由全新 | [场景 E](#场景-e全新-ir-节点端到端接入) |


---

## 4. 分场景指南

### 场景 A：新增量化模式并反量化到 FLOAT

**典型情况**：工具导出 `quant_method=my_4bit`，权重后缀 `.w_packed` / `.w_scale`，需反量化到 BF16。

**扩展点**：E1 + E2 + E3 + E4

#### Step 1 — 定义 `QuantMode`（E1）

内置模式（FLOAT / FP8_BLOCK / INT4_PACKED / GPTQ_INT4）在：

`msmodelslim/core/quant_service/modelslim_convert/detection/builtin.py`

由 `register_builtin_extensions()` 注册。下文为**自定义模式**示例；仅补别名可直接改 `builtin.py` 对应类。

```python
# my_convert/mode.py
from dataclasses import dataclass, field
from msmodelslim.core.convert.extend import CheckpointProfile
from msmodelslim.core.convert.types import IRKind, TensorRef

@dataclass(frozen=True)
class My4BitQuantMode:
    name: str = "my_4bit"
    quant_method: str = "my_4bit"
    source_ir: IRKind = IRKind.MY_4BIT_PACKED  # 新 IR 见场景 E
    layout: str = "my_4bit"
    tensor_aliases: dict[str, frozenset[str]] = field(default_factory=lambda: {
        "packed": frozenset({"w_packed", "weight_packed"}),
        "scale": frozenset({"w_scale", "weight_scale"}),
        "shape": frozenset({"w_shape", "weight_shape"}),
        "bias": frozenset({"bias"}),
    })
    quant_marker_logicals: frozenset[str] = field(
        default_factory=lambda: frozenset({"packed"}),
    )

    def validate_config(self, cfg: dict, qcfg: dict | None) -> None:
        if qcfg is None or qcfg.get("bits") != 4:
            raise ValueError("my_4bit requires quantization_config.bits=4")

    def build_profile(self, cfg: dict, qcfg: dict | None) -> CheckpointProfile:
        self.validate_config(cfg, qcfg)
        return CheckpointProfile(
            layout=self.layout,
            quant_method=self.quant_method,
            num_bits=4,
            evidence=("quant_method=my_4bit", "bits=4"),
        )
```

> 物理后缀勿与 INT4/GPTQ 等模式冲突（如勿复用 `qweight`）。

#### Step 2 — 实现 Processor（E3）

继承 `BaseConvertProcessor`，从 `ModelFreeLinear` 读 buffer，返回 `nn.Linear`（bf16）。内核逻辑可放在 `processor/convert/kernels/`。

参考：`dequant_to_float.py`（FP8）、`int4_to_float.py`（INT4）、`gptq_to_float.py`（GPTQ）。

#### Step 3 — 注册（E1~E4）

```python
# my_convert/__init__.py
from msmodelslim.core.convert.extend import register_convert_capability, SourceIRBinding
from msmodelslim.core.convert.types import IRKind

def register() -> None:
    register_convert_capability(
        quant_mode=My4BitQuantMode(),
        source_ir_binding=(
            IRKind.MY_4BIT_PACKED,
            SourceIRBinding(
                source_format="my_4bit_per_group",
                tensor_map={
                    "packed": "{module}.w_packed",
                    "scale": "{module}.w_scale",
                    "shape": "{module}.w_shape",
                    "bias": "{module}.bias",
                },
            ),
        ),
        processors=[My4BitToFloatProcessor()],
        auto_routes=[
            (IRKind.MY_4BIT_PACKED, IRKind.FLOAT, [IRKind.MY_4BIT_PACKED, IRKind.FLOAT]),
        ],
    )
```

用户 YAML 仍用 `target: FLOAT`、`route: auto`；checkpoint 的 `quant_method` 与后缀命中即可。

---

### 场景 B：已有源 IR，新增目标 IR

**典型情况**：已有 `FP8_BLOCK` 识别，新增 `FP8_BLOCK → W4A8_MXFP8`。

**扩展点**：E3 + E4（目标 IR 为新枚举时需 E5）

```python
class Fp8BlockToW4A8Processor(BaseConvertProcessor):
    name = "Fp8BlockToW4A8Processor"
    src_ir = IRKind.FP8_BLOCK
    dst_ir = IRKind.W4A8_MXFP8
    loss_level = LossLevel.LOSSY.value
    def transform(self, module, context): ...
```

不能一步到达时，拆多跳并注册 auto route，例如：

`[FP8_BLOCK, FLOAT, W4A8_MXFP8]`

**无需**改 `QuantMode` 或 `infer_source_ir`。

---

### 场景 C：为已有模式补充 tensor 后缀别名

**典型情况**：FP8 checkpoint 的 scale 后缀是 `weight_scale` 而非 `weight_scale_inv`。

**扩展点**：仅 E1（改 `tensor_aliases`）

```python
"scale": frozenset({"weight_scale_inv", "weight_scale", "scales"}),
```

内置模式直接改 `detection/builtin.py` 对应类。同一物理后缀不要注册到互斥模式。

---

### 场景 D：仅新增单跳转换边

**典型情况**：识别与路由已确定，只加 `FLOAT → MY_CUSTOM_IR` 算子。

**扩展点**：仅 E3

```python
register_convert_processor(FloatToMyCustomProcessor())
```

YAML 可显式写 route：

```yaml
spec:
  linears:
    - match: ["model.layers.*.mlp.down_proj"]
      target: MY_CUSTOM_IR
      route: [FLOAT, MY_CUSTOM_IR]
```

---

### 场景 E：全新 IR 节点端到端接入

**典型情况**：引入 `NVFP4_MODELOPT` 作为源/目标 IR。

**扩展点**：E1 ~ E5

1. 在 `core/convert/types.py` 的 `IRKind` 增加枚举值
2. 按场景 A 实现 `QuantMode`、Processor、`register_convert_capability`
3. 声明所需 auto route（含多跳），相邻 IR 之间必须有 processor 边

```python
auto_routes=[
    (IRKind.NVFP4_MODELOPT, IRKind.FLOAT, [IRKind.NVFP4_MODELOPT, IRKind.FLOAT]),
    (IRKind.FP8_BLOCK, IRKind.NVFP4_MODELOPT,
     [IRKind.FP8_BLOCK, IRKind.FLOAT, IRKind.NVFP4_MODELOPT]),
]
```
