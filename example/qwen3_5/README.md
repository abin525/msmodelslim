# Qwen3.5 量化适配进展速递

我们已经在量化工具中完成对新模型 **Qwen3.5-MoE (Multimodal)** 的适配，重点覆盖文本主干的可量化子结构；同时兼容其多模态链路与 MTP 分支的加载/前向流程。下面用三节快速介绍这次工作。

## 第一章：Qwen3.5 模型特点

Qwen3.5 是 Qwen 系列最新的旗舰**多模态**模型，采用了 **MoE (Mixture of Experts)** 架构，在保持极强模型能力的同时显著降低了推理成本。其核心架构特点包括：
1.  **原生多模态能力**：集成了高性能 Vision Encoder，支持图像与文本的深度融合理解。
2.  **混合注意力机制**：模型在 Decoder 层中交替使用 **Self-Attention** (标准自注意力) 和 **Linear-Attention** (线性注意力)，在捕捉长距离依赖与降低计算复杂度之间取得了极佳平衡。
3.  **MTP (Multi-Token Prediction)**：引入了多 Token 预测分支，提升了生成的连贯性与推断速度。
4.  **高性能 MoE**：通过精细的专家路由与共享专家机制，实现了参数的高效利用。

## 第二章：量化工具适配特性

针对 Qwen3.5 的复杂结构，我们采用了以下核心量化策略：

### 2.1 核心量化技术
*   **离群值抑制 (Outlier Suppression)**：针对 MoE 结构中激活值波动大的问题，引入平滑技术（如 IterSmooth/FlexSmooth），有效平抑激活峰值，避免量化精度崩塌。
*   **动态量化 (Dynamic Quantization)**：对 MoE 的专家网络（Experts）采用 Per-Token 的动态量化策略，自适应处理不同 Token 的分布差异，最大程度保留专家能力。
*   **多模态精度保护**：Vision Encoder 及图文融合层（Fusion）保持 **BF16/BF16**，确保视觉特征输入的准确性。

### 2.2 结构化量化策略
结合 `qwen3_5-w8a8.yaml` 配置，我们的具体策略如下：
*   **Attention 层**：
    *   **Self-Attention**：Q/K/V 投影层采用 **W8A8** 量化；Output 投影层 (`o_proj`) 保留 **BF16** 以保护精度。
    *   **Linear-Attention**：作为 Self-Attention 的交替变体，为保证长序列建模精度，整体保留 **BF16**。
*   **MoE 层**：
    *   **Experts**：通过“解包重构”将 3D 融合权重拆解为标准 Linear 层，并应用 **W8A8 动态量化**。
    *   **Router/Shared Expert**：保留 BF16 或视配置而定。

### 2.3 结构与策略示意图

```mermaid
graph TD
    subgraph Inputs ["Multimodal Inputs"]
        direction TB
        Img([Vision Input])
        Txt([Text Input])
    end

    subgraph Vision_Stage ["Vision Stage (BF16)"]
        direction TB
        Img --> VisEnc[Vision Encoder]
        VisEnc --> Fusion["masked_scatter"]
        Txt --> Fusion
    end

    Fusion --> Attention_Block

    subgraph Attention_Block ["Attention Block (Hybrid)"]
        direction TB
        SA["Self-Attention Layer<br/>(W8A8)"]
        LA["Linear-Attention Layer<br/>(BF16)"]
    end

    Attention_Block --> MoE_Block

    subgraph MoE_Block ["MoE Block"]
        direction TB
        Router[Router] --> Experts["Experts MLP <br/> (Dynamic W8A8)"]
        Shared["Shared Expert <br/> (BF16)"]
    end

    MoE_Block --> Output([Next Layer])

    style SA fill:#ffcccc,stroke:#333,stroke-width:2px
    style Experts fill:#ffcccc,stroke:#333,stroke-width:2px
    style LA fill:#e6f3ff,stroke:#333,stroke-width:2px
    style VisEnc fill:#e6f3ff,stroke:#333,stroke-width:2px
    style Fusion fill:#e6f3ff,stroke:#333,stroke-width:2px
```

## 第三章：权重生成流程

使用 `msmodelslim` 命令行工具即可一键生成量化权重。只需指定模型路径、输出路径及配置文件 `qwen3_5-w8a8.yaml`。

```bash
msmodelslim quant \
  --model_path /path/to/qwen3_5_float \
  --save_path /path/to/qwen3_5_w8a8 \
  --model_type Qwen3.5 \
  --config_path ./lab_practice/qwen3_5/qwen3_5-w8a8.yaml \
  --trust_remote_code True
```
