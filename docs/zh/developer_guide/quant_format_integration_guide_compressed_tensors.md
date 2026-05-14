# 量化导出格式接入指南（以 `IFormat` 与 `CompressedTensorsQuantFormat` 为例）

本文说明如何按 **`IFormat`** 契约实现一种新的「量化后落盘格式」，并以仓库中的 **`CompressedTensorsQuantFormat`** 为参考实现，便于对照接入。

---

## 1. 角色与继承关系

```mermaid
flowchart TB
    subgraph contract [契约层]
        QFC[QuantFormatConfig]
        IF[IFormat]
        IOI[IOOperationInfra]
    end
    subgraph base [基类]
        QF[QuantFormat]
    end
    subgraph impl [示例实现]
        CTFC[CompressedTensorsQuantFormatConfig]
        CTF[CompressedTensorsQuantFormat]
    end
    subgraph runtime [运行时]
        QSP[QuantSaveProcessor]
        REG[processor.save.registry]
    end

    QFC --> CTFC
    IF --> QF
    IOI --> QF
    QF --> CTF
    CTFC -.->|type 字段| CTF
    QSP --> REG
    REG -->|create_quant_format| CTF
```

| 类型 | 职责 |
|------|------|
| **`QuantFormatConfig`** | Pydantic 配置基类；子类用 `type: Literal["xxx"]` 与 YAML 对齐。 |
| **`IFormat`** | 导出格式的生命周期与能力声明（是否分布式、`preprocess` / `postprocess` / `post_run`）。 |
| **`IOOperationInfra`** | 如何创建 `json_writer` / `safetensors_writer`；`QuantFormat` 默认委托 `DefaultIOOperation`。 |
| **`QuantFormat`** | 内置 QIR 类型 → `on_xxx` 分发；子类实现具体 `on_xxx` 与 **`post_run`**。 |
| **`QuantSaveProcessor`** | 会话编排：HookIR、遍历、`preprocess` / `postprocess` / `post_run` 委托给 `IFormat`。 |

---

## 2. `IFormat` 接口规范（必须满足的契约）

定义见 `msmodelslim/format/interface.py`。

```37:63:msmodelslim/format/interface.py
class IFormat(ABC):
    config: Any
    processed_modules: Set[nn.Module]

    @abstractmethod
    def support_distributed(self) -> bool:
        ...

    def preprocess(self, request: BatchProcessRequest) -> None:
        if self.support_distributed() and type(self).preprocess is IFormat.preprocess:
            raise NotImplementedError(
                f"{type(self).__name__} must implement preprocess() when support_distributed() is True"
            )
        pass

    
    def postprocess(self, request: BatchProcessRequest) -> None:
        if self.support_distributed() and type(self).postprocess is IFormat.postprocess:
            raise NotImplementedError(
                f"{type(self).__name__} must implement postprocess() when support_distributed() is True"
            )
        pass

    @abstractmethod
    def post_run(self, model: nn.Module) -> None:
        ...
```

### 2.1 方法说明表

| 方法 | 是否必须实现 | 约定 |
|------|----------------|------|
| **`support_distributed()`** | 是（`@abstractmethod`） | 返回 `True` 时，**必须**覆写 `preprocess` / `postprocess`（不能用基类空实现），否则会在首次调用时 `NotImplementedError`。 |
| **`preprocess(request)`** | 仅分布式为真时 | 每个 `BatchProcessRequest` 进入前调用；用于准备 rank 本地状态等。 |
| **`postprocess(request)`** | 仅分布式为真时 | 每个子模块子树处理完后调用；用于清理或合并前写临时文件等。 |
| **`post_run(model)`** | 是（`@abstractmethod`） | **整网遍历结束**后只调用一次；适合做 **flush 写盘、写 JSON、拷贝 HF 文件、改 config.json** 等。 |

### 2.2 与 `QuantSaveProcessor` 的调用顺序（单卡 / `support_distributed()==False`）

```mermaid
sequenceDiagram
    participant P as QuantSaveProcessor
    participant F as IFormat 实现

    Note over P,F: 逐子模块 visit 或前向校准链末尾
    P->>F: preprocess batch
    P->>F: postprocess batch
    Note over P,F: 全部子模块处理完毕
    P->>F: post_run model
```

`CompressedTensorsQuantFormat` **不**支持分布式，因此**不**覆写 `preprocess` / `postprocess`，只实现 `support_distributed` 与 `post_run`。

---

## 3. `CompressedTensorsQuantFormat` 如何对齐 `IFormat`

### 3.1 分布式能力

```93:94:msmodelslim/format/compressed_tensors_format/compressed_tensors.py
    def support_distributed(self) -> bool:
        return False
```

当前实现明确声明 **不支持** 分布式保存；若你的格式需要多 rank 分片合并，应返回 `True` 并实现 `preprocess` / `postprocess`。

### 3.2 收尾落盘：`post_run`

```96:99:msmodelslim/format/compressed_tensors_format/compressed_tensors.py
    def post_run(self, model: nn.Module) -> None:
        self.safetensors_writer.close()
        self._copy_hf_files(self.adapter.model_path, self.save_directory)
        self._update_config_json(model)
```

典型三步：

1. **关闭权重写入器**（分片或单文件 safetensors，含 index）。  
2. **从原始 HF 模型目录拷贝** `.json` / `.py` / `.txt` / `.jinja` 等辅助文件。  
3. **读改写 `config.json`**，写入 `quantization_config`（与 vLLM / compressed-tensors 约定一致）。

---

## 4. 与 `QuantFormat` 的配合：QIR 回调（落盘语义主体）

`QuantSaveProcessor` 在 `postprocess` / `post_run` 中会 **`dispatch_maybe_wrapper_ir`**，最终调用子类实现的 **`on_xxx`**。`CompressedTensorsQuantFormat` 只实现了部分 QIR（其余仍继承基类的 `NotImplementedError`，接入新格式时需按目标算子补全）。

### 4.1 已实现示例：`on_w8a8_static`

```104:131:msmodelslim/format/compressed_tensors_format/compressed_tensors.py
    def on_w8a8_static(self, prefix: str, module: qir.W8A8StaticFakeQuantLinear):
        with torch.device(module.weight.device):
            weight = getattr(module, "weight")
            weight_scale = getattr(module, "weight_scale", None)
            weight_offset = getattr(module, "weight_offset", None)
            if weight_scale is None:
                raise ValueError(f"{prefix}: missing weight_scale for compressed-tensors export")

            self.write_tensor(prefix + ".weight", weight.to(torch.int8))
            self.write_tensor(prefix + ".weight_scale", weight_scale.unsqueeze(1))
            ...
```

要点：

- **键名**与下游推理栈约定一致（如 `.weight`、`.weight_scale`、`.input_scale`）。  
- **dtype / shape** 满足 compressed-tensors 期望（例如 per-channel scale 用 `(N, 1)`）。  
- 统一通过 **`write_tensor`** 写入 **`self.safetensors_writer`**（由基类 `QuantFormat.__init__` 创建）。

### 4.2 浮点回退：`on_float_module`

```160:162:msmodelslim/format/compressed_tensors_format/compressed_tensors.py
    def on_float_module(self, prefix: str, module: nn.Module):
        for name, param in module.named_parameters(recurse=False, prefix=prefix):
            self.write_tensor(name, param.detach())
```

用于仍保持 FP 的子模块参数直接落盘。

---

## 5. 配置类与 YAML 接入

### 5.1 配置类

```54:56:msmodelslim/format/compressed_tensors_format/compressed_tensors.py
class CompressedTensorsQuantFormatConfig(QuantFormatConfig):
    type: Literal["compressed_tensors"] = "compressed_tensors"
    part_file_size: int = 4
```

- 继承 **`QuantFormatConfig`**，并固定 **`type`** 字面量，供 `parse_save_config` 路由。  
- 业务字段（如 `part_file_size`）与 `DefaultIOOperation` / 自定义 `IOOperationInfra` 对齐。

### 5.2 服务侧 `save` 写法（经 `quantize` 包装后）

YAML 中原始项形如：

```yaml
save:
  - type: compressed_tensors
    part_file_size: 4
```

`ModelslimV1QuantService.quantize` 会将其包装为 `type: saver` + `format: {...}`，再经 `QuantSaveProcessorConfig` 校验；`format` 字典由 **`parse_save_config`** 解析为 **`CompressedTensorsQuantFormatConfig`**。

### 5.3 注册（必须）

在 `msmodelslim/format/registry.py` 中注册 **配置类 → 格式类**：

```python
register_quant_format(CompressedTensorsQuantFormatConfig, CompressedTensorsQuantFormat)
```

运行时需保证 **`import msmodelslim.format.registry`**（或等价入口）执行过，否则 `create_quant_format` 找不到映射。

---

## 6. 端到端数据流（从 QIR 到文件）

```mermaid
flowchart LR
    subgraph visit [遍历阶段]
        M[nn.Module 子树]
        D[dispatch_maybe_wrapper_ir]
        H[on_w8a8_static 等]
    end
    subgraph io [I/O]
        W[SafetensorsWriter]
        F[磁盘 safetensors]
    end
    subgraph end [post_run]
        C[close writer]
        H2[copy HF files]
        J[config.json quantization_config]
    end

    M --> D --> H --> W --> F
    H --> end
    C --> F
    H2 --> J
```

---

## 7. 新格式接入 Checklist

| 步骤 | 内容 |
|------|------|
| 1 | 定义 **`XxxQuantFormatConfig(QuantFormatConfig)`**，声明唯一 **`type`**。 |
| 2 | 实现 **`XxxQuantFormat(QuantFormat)`**：`support_distributed`、`post_run` 必填；分布式为真时补 `preprocess` / `postprocess`。 |
| 3 | 按模型实际 QIR，**实现或覆写**所需 **`on_xxx`**；未实现的类型在遍历时仍会命中基类 `NotImplementedError`。 |
| 4 | 如需自定义 JSON/分片策略，可覆写 **`get_json_writer` / `get_safetensors_writer`**，或组合注入 **`IOOperationInfra`**。 |
| 5 | 在 **`format/registry.py`** 调用 **`register_quant_format(Config, Format)`**。 |
| 6 | 在 YAML **`save`** 中增加对应 **`type`** 与字段；确保入口 **`import msmodelslim.format.registry`**。 |

---

## 8. 参考文件索引

| 路径 | 说明 |
|------|------|
| `msmodelslim/format/interface.py` | `IFormat` / `QuantFormatConfig` |
| `msmodelslim/format/quant_format.py` | `QuantFormat` 基类与分发 |
| `msmodelslim/format/compressed_tensors_format/compressed_tensors.py` | 本文示例完整实现 |
| `msmodelslim/processor/save/processor.py` | `QuantSaveProcessor` 如何调用 `IFormat` |
| `msmodelslim/processor/save/registry.py` | `register_quant_format` / `create_quant_format` |

---

以上内容以当前主线实现为准；若 `IFormat` 或 `QuantFormat` 后续增加字段或钩子，请以源码为准同步更新本指南。
