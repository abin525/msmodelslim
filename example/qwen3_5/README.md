# Qwen3.5 量化适配进展速递

我们已经在量化工具中完成对新模型 **Qwen3.5-MoE** 的适配，重点覆盖文本主干的可量化子结构；同时兼容其多模态链路与 MTP 分支的加载/前向流程。下面用三节快速介绍这次工作。

## 第一章：Qwen3.5 模型特点（300字内）

Qwen3.5-MoE 是新一代多模态模型，整体结构融合了类似 Qwen3-Next 的 DeltaNet/DeltaNext 设计、图文多模态融合链路与 MTP（Multi-Token Prediction）分支。其解码层中 `linear_attention` 与 `self_attention` 交错排列，在长序列效率与关键语义建模之间取得平衡；同时结合 MoE 专家路由机制，在保持高容量的同时提升推理阶段的计算利用率。

## 第二章：量化工具适配特性

### 2.1 关键能力（聚焦文本可量化路径） 

- **离群值抑制**：基于平滑类接口（如 IterSmooth/FlexSmooth 思路）抑制激活峰值，降低异常值对量化 scale 的放大效应。
- **动态量化**：对 MoE 路径使用动态激活统计（如 per-token minmax），适配 token 间分布差异。
- **结构感知量化**：显式区分可量化与不量化模块，避免将敏感结构强行压缩。

### 2.2 面向 Qwen3.5 的结构化策略

结合当前 `qwen3_5-w8a8.yaml` 与适配代码实现，策略如下：

- `self_attn` 的可量化线性层纳入 W8A8 流程，`o_proj` 做精度保护（排除量化）。
- `mlp.experts` 采用动态 W8A8，利用 per-token 激活统计适配专家分支的离散分布。
- 对 MoE 融合专家权重执行“解包重构”（3D 融合权重拆分为标准 `nn.Linear` 专家层），再接入统一量化管线。
- `linear_attention` 相关结构当前不做量化，保持浮点执行以控制精度风险。
- 多模态部分（视觉编码与图文融合链路）当前不做量化，保留浮点精度。
- MTP 分支当前完成结构适配与前向打通，暂不作为本轮量化目标。
- 逐层加载与处理主干层，降低超大模型量化时的峰值内存占用。

```mermaid
flowchart LR
    V[Visual Encoder\n(多模态入口)] --> FUSION[Vision-Text Fusion]
    T[Text Tokens] --> FUSION
    FUSION --> B0[Decoder Block i]

    B0 --> SEL{Attention Type}
    SEL -->|self_attention| SAQKV[self_attn q/k/v linear\nW8A8]
    SEL -->|linear_attention| LA[linear_attention\nFP16/BF16]
    SAQKV --> AO[self_attn o_proj\nFP16/BF16]
    LA --> AO
    AO --> MOE[MoE Experts Linear\nW8A8]
    MOE --> B1[Decoder Block i+1]
    B1 --> MTP[MTP Branch\n(结构适配)]

    classDef q fill:#e8f3ff,stroke:#1f78d1,stroke-width:1.5px,color:#083b66;
    class SAQKV,MOE q;
```

## 第三章：权重生成流程（命令行）

准备好浮点权重目录与保存目录后，直接通过 `msmodelslim quant` 调用 Qwen3.5 适配器，并指定本次配置文件 `qwen3_5-w8a8.yaml` 即可完成量化权重生成。若是多卡量化，可先配置 NPU 可见卡环境变量再执行命令。

```shell
msmodelslim quant \
  --model_path /path/to/qwen3_5_float \
  --save_path /path/to/qwen3_5_w8a8 \
  --device npu \
  --model_type Qwen3.5 \
  --config_path ./lab_practice/qwen3_5/qwen3_5-w8a8.yaml \
  --trust_remote_code True
```
