# QuaRot离线自检自验报告

## 验证目标

本报告用于说明`quarot_self_check`处理器的本地验证范围。该能力用于在QuaRot离线预处理后，对比处理前后的线性层hidden states，并在反旋转后定位不一致的模型内部结构。

## 覆盖的交付标准

| 交付标准 | 覆盖方式 |
|---|---|
| 对比算法处理前后的线性层hidden states，并日志打印不一致点位 | `check_models_hidden_states`通过forward hook采集线性层输出；异常时返回`target`、`reason`、`max_abs_diff/detail`并打印日志。 |
| QuaRot处理后按旋转配置反旋转再对比 | `inverse_rotate_hidden_state`覆盖左旋、右旋和分片旋转；`check_quarot_hidden_states`在比较前执行反旋转。 |
| 支持配置指定模型结构范围 | `compare_targets`用于限定采集和对比范围；不存在的目标会返回缺失hidden state异常，避免误判通过。 |
| 使用自构建dummy数据执行推理过程 | 单元测试使用TinyModel和自构建Tensor输入执行前向，采集`nn.Linear`输出。 |
| 提供资料描述使用方式 | QuaRot用户指南已补充`quarot_self_check` YAML示例、字段说明、接口说明和本自验报告链接。 |
| DeepSeek V3删除任意QuaRot旋转配置后提示理论异常结构 | 单元测试基于DeepSeek V3 tiny config生成旋转映射，删除`model.layers.0.self_attn.q_a_proj`后，结果和日志均定位到该结构的`missing_rotation`异常。 |
| 限定部分结构做对照 | 单元测试删除非对比范围内的`o_proj`旋转配置，同时仅对比`q_a_proj`，结果符合预期。 |
| DFX可扩展性 | 采集、反旋转、比对和异常结构输出拆分为独立函数；默认QuaRot流程不变，自检处理器为显式可选processor，后续其他离群值抑制算法可复用采集与比对框架。 |

## 本地复验命令

在Python 3.11 CPU环境中，从仓库根目录执行：

```bash
python -m pytest test/cases/processor/quarot/test_quarot_self_check.py test/cases/processor/quarot/test_quarot_processor.py -q
python -m compileall -q msmodelslim/processor/quarot msmodelslim/processor/__init__.py test/cases/processor/quarot/test_quarot_self_check.py
python -m ruff check --config pre-commit/pyproject.toml msmodelslim/processor/quarot/offline_quarot/self_check.py test/cases/processor/quarot/test_quarot_self_check.py
python -m ruff format --check --config pre-commit/pyproject.toml msmodelslim/processor/quarot/offline_quarot/self_check.py test/cases/processor/quarot/test_quarot_self_check.py
git diff --check
```

## 说明

- 本地验证不依赖NPU、A3或外部推理框架。
- 本地验证使用小模型和dummy输入覆盖自检逻辑，不下载或加载真实DeepSeek V3大模型权重。
- 真实大模型接入时，建议将`compare_targets`先限定到新增或改动的模型结构，再逐步扩大范围。
