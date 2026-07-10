# QuaRot离线自检自验报告

## 验证目标

验证`quarot_self_check`能够包装并执行正式离线QuaRot流程，使用自构建dummy数据对比处理前后实际执行的线性层输出，并准确定位旋转配置缺失导致的首个异常结构。

## 交付标准覆盖

| 交付标准 | 实现与验证证据 |
|---|---|
| 对比处理前后的各线性层hidden states，并打印不一致点位 | 处理前后分别通过forward hook采集线性层输出；同一层多次调用时逐次比较。异常日志包含`target`、`invocation`、`reason`和`max_abs_diff`。 |
| QuaRot结构按旋转配置还原后比较 | 自检包装真实`QuaRotProcessor`。`RIGHT`旋转只改变输入坐标，不对输出错误反旋转；`LEFT`旋转按命令逆序还原输出坐标后比较。 |
| 支持指定模型结构范围 | `compare_targets`同时支持精确名称和glob表达式。精确目标不存在、表达式未匹配、前后调用次数不一致和输出shape不一致均有独立异常。 |
| 使用自构建dummy数据推理 | `build_dummy_inputs`根据模型`forward`签名和`config`自动生成`input_ids`/`attention_mask`或`hidden_states`，无需外部数据集。 |
| 提供使用资料 | QuaRot用户指南包含替换式YAML配置、全部新增字段、LEFT/RIGHT语义、Context结果和独立接口说明。 |
| DeepSeek V3删除任意旋转配置后提示理论异常结构 | 测试直接调用仓库`deepseek_v3.get_rotate_map`生成32维真实旋转矩阵，构造`embed_tokens -> q_a_proj -> q_b_proj`补偿链，并通过真实`QuaRotProcessor`修改权重。分别删除embedding右旋、`q_a_proj`右旋、`q_a_proj`左旋和`q_b_proj`右旋，首个异常分别落在理论预期的`q_a_proj`或`q_b_proj`。 |
| 限定部分结构做对照 | 使用`model.layers.0.self_attn.*`只检查指定子树，结果只包含该范围内实际执行的两个线性层。 |
| DFX可扩展性 | dummy构造、hook采集、通用`compare_hidden_states`和QuaRot输出坐标还原均为独立函数；其他离群值抑制算法可通过自定义输出归一化函数复用比较框架。 |
| 低精度误差边界 | 未显式配置阈值时，根据实际hidden states dtype推导容差。正确BF16旋转链路能够通过，而删除`q_b_proj`右旋后仍能准确报告该结构异常。 |

## 关键语义验证

设线性层权重为`W`，输入为行向量`x`：

- 右旋后`W' = W R`，上游补偿输入为`x' = x R`，因此`x' W'^T = x W^T`。线性层输出本身不应再乘右旋矩阵。
- 左旋后`W' = R^T W`，输出变为`x W'^T = x W^T R`，比较前需要右乘`R^T`恢复原坐标。
- 同一目标存在多条左旋命令时，按权重处理的逆序逐条恢复。

测试包含一个正确补偿模型：处理前后最终输出一致，自检的两个线性层也全部通过。旧实现会把RIGHT矩阵作用于输出并对该模型产生假阳性，当前回归用例已锁定该问题。

BF16正确补偿链路的最大绝对误差为`4.8828125e-4`，高于固定`1.0e-5`，但属于低精度舍入误差；dtype自适应阈值下两个线性层均通过。删除`q_b_proj`右旋后，最大绝对误差为`1.81640625e-1`，自检仍准确失败，说明自适应阈值没有掩盖真实配置缺失。

## DeepSeek V3缺配置传播预期

| 删除配置 | 首个理论异常结构 | 原因 |
|---|---|---|
| `model.embed_tokens`右旋 | `model.layers.0.self_attn.q_a_proj` | `q_a_proj`权重仍期待旋转后的输入。 |
| `model.layers.0.self_attn.q_a_proj`右旋 | `model.layers.0.self_attn.q_a_proj` | embedding已输出旋转坐标，但该层输入补偿缺失。 |
| `model.layers.0.self_attn.q_a_proj`左旋 | `model.layers.0.self_attn.q_b_proj` | `q_b_proj`仍期待`q_a_proj`的旋转输出。 |
| `model.layers.0.self_attn.q_b_proj`右旋 | `model.layers.0.self_attn.q_b_proj` | 上游已输出旋转坐标，但下游权重补偿缺失。 |

## 本地复验

验证环境：Python 3.11、PyTorch 2.12.1、CPU。

```bash
python -m pytest test/cases/processor/quarot/test_quarot_self_check.py test/cases/processor/quarot/test_quarot_processor.py -q
# 63 passed, 4 subtests passed

python -m pytest test/cases/processor/quarot -q
# 144 passed, 58 subtests passed

python -m compileall -q msmodelslim/processor/quarot msmodelslim/processor/__init__.py test/cases/processor/quarot/test_quarot_self_check.py
python -m ruff check --config pre-commit/pyproject.toml msmodelslim/processor/quarot/offline_quarot/self_check.py test/cases/processor/quarot/test_quarot_self_check.py
python -m ruff format --check --config pre-commit/pyproject.toml msmodelslim/processor/quarot/offline_quarot/self_check.py test/cases/processor/quarot/test_quarot_self_check.py
git diff --check
```

## 验证边界

- 自检面向离线QuaRot，`online: True`会被明确拒绝。
- 测试使用DeepSeek V3真实旋转映射和真实QuaRot权重处理代码，但使用32维tiny模型，不下载真实DeepSeek V3大模型权重。
- 核心功能不依赖NPU、A3或外部推理框架；真实大模型可先用`compare_targets`限定新增结构，再逐步扩大范围。
