# QuaRot离线自检自验报告

## 验证目标

验证`quarot_self_check`能够包装并执行正式离线QuaRot流程，使用自构建dummy数据对比处理前后实际执行的线性层输出，并准确定位旋转配置缺失导致的首个异常结构。

## 交付标准覆盖

| 交付标准 | 实现与验证证据 |
|---|---|
| 对比处理前后的各线性层hidden states，并打印不一致点位 | 处理前后分别通过forward hook采集线性层输出；同一层多次调用时逐次比较。异常日志包含`target`、`invocation`、`reason`和`max_abs_diff`。 |
| QuaRot结构按旋转配置还原后比较 | 自检包装真实`QuaRotProcessor`。`RIGHT`旋转只改变输入坐标，不对输出错误反旋转；`LEFT`旋转按命令逆序还原输出坐标后比较。 |
| 支持指定模型结构范围 | `compare_targets`同时支持精确名称和glob表达式。范围未选中任何线性层时直接报配置错误；部分表达式未匹配、前后调用次数不一致和输出shape不一致均明确失败。 |
| 使用自构建dummy数据推理 | `build_dummy_inputs`根据模型`forward`签名和`config`自动生成`input_ids`/`attention_mask`或`hidden_states`，无需外部数据集。 |
| 兼容逐层加载和卸载 | 对实现`generate_model_forward`的模型建立双前向流，按真实`LayerWiseRunner`请求逐层采集，测试覆盖CPU加载、`meta`卸载、动态创建后续层及单层模型，不要求全部DecoderLayer同时驻留。 |
| 覆盖DeepSeek MTP最终层 | 回归直接复用`DeepSeekV3ModelAdapter.generate_model_forward`控制流。处理后MTP请求延迟到最后一层及尾部结构完成QuaRot处理后生成，并在`model.norm -> lm_head`出口补充前后对照。 |
| 未执行目标不静默通过 | 已选线性层未被dummy路径执行时记录`missing_reference_hidden_state`或`missing_processed_hidden_state`，同时写入`unexecuted_targets`；部分glob表达式未匹配时记录`unmatched_compare_pattern`。 |
| 提供使用资料 | QuaRot用户指南包含替换式YAML配置、全部新增字段、LEFT/RIGHT语义、Context结果和独立接口说明。 |
| DeepSeek V3删除任意旋转配置后提示理论异常结构 | 测试直接调用仓库`deepseek_v3.get_rotate_map`生成32维真实旋转矩阵，构造`embed_tokens -> q_a_proj -> q_b_proj`补偿链，并通过真实`QuaRotProcessor`修改权重。分别删除embedding右旋、`q_a_proj`右旋、`q_a_proj`左旋和`q_b_proj`右旋，首个异常分别落在理论预期的`q_a_proj`或`q_b_proj`。逐层回归另覆盖全局embedding、MTP embedding、最后一层`q_proj`、`o_proj`缺失。 |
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

## 逐层调度与MTP验证

逐层用例使用仓库真实`LayerWiseRunner`，在每层处理前通过`LoadProcessor`加载到CPU，处理后卸载到`meta`。轻量适配器直接复用`DeepSeekV3ModelAdapter.generate_model_forward`，仅替换模型层加载和MTP数学夹具，因此覆盖的生成器暂停、恢复、最终层`mtp_preprocess`调用时机与DeepSeek V3生产路径一致。

处理前流在模块执行QuaRot前采集输出；处理后流在同一模块完成QuaRot后采集输出。进入MTP最终层时，处理后流暂不提前生成请求：自检先完成最终层参考输出和未处理`lm_head`的参考输出，再执行最终层及尾部剩余QuaRot操作，随后恢复处理后流生成MTP请求。该顺序避免MTP的`norm`、`lm_head`、MTP embedding等模块处于部分处理状态，同时没有复制或常驻全部模型参数。

回归覆盖以下场景：

- 两层按需加载模型完整配置通过，检查两层`q_proj`、`o_proj`及`lm_head`共5个目标。
- 单层模型从首个请求直接进入MTP最终层，完整配置通过，且QuaRot待处理命令和融合映射均被清空。
- 删除全局embedding右旋后，首个异常位于第一层`q_proj`。
- 删除MTP embedding右旋或最后一层`q_proj`右旋后，首个异常位于最后一层`q_proj`。
- 删除最后一层`o_proj`左旋后，`lm_head`出口准确报告不一致。
- 条件分支中的未执行线性层不会从验收目标中删除，自检结果明确失败。

## DeepSeek V3缺配置传播预期

| 删除配置 | 首个理论异常结构 | 原因 |
|---|---|---|
| `model.embed_tokens`右旋 | `model.layers.0.self_attn.q_a_proj` | `q_a_proj`权重仍期待旋转后的输入。 |
| `model.layers.0.self_attn.q_a_proj`右旋 | `model.layers.0.self_attn.q_a_proj` | embedding已输出旋转坐标，但该层输入补偿缺失。 |
| `model.layers.0.self_attn.q_a_proj`左旋 | `model.layers.0.self_attn.q_b_proj` | `q_b_proj`仍期待`q_a_proj`的旋转输出。 |
| `model.layers.0.self_attn.q_b_proj`右旋 | `model.layers.0.self_attn.q_b_proj` | 上游已输出旋转坐标，但下游权重补偿缺失。 |

## 本地复验

验证环境：Python 3.10、PyTorch 2.1.0、CPU。

```bash
python -m pytest \
  test/cases/processor/quarot/test_quarot_self_check.py \
  test/cases/processor/quarot/test_quarot_self_check_layer_wise.py \
  test/cases/processor/quarot/test_quarot_processor.py -q
# 71 passed, 4 subtests passed

python -m pytest test/cases/processor/quarot -q
# 152 passed, 58 subtests passed

python -m pytest test/cases/model/deepseek_v3/test_quarot.py \
  test/cases/model/deepseek_v3/test_model_adapter.py::TestDeepSeekV3ModelAdapter::test_generate_model_forward_when_normal_flow_then_yield_process_requests \
  test/cases/model/deepseek_v3/test_model_adapter.py::TestDeepSeekV3ModelAdapter::test_mtp_preprocess_when_called_with_dict_inputs_then_return_processed_inputs -q
# 6 passed

python -m compileall -q msmodelslim/processor/quarot test/cases/processor/quarot
python -m ruff check --config pre-commit/pyproject.toml msmodelslim/processor/quarot test/cases/processor/quarot
python -m ruff format --check --config pre-commit/pyproject.toml msmodelslim/processor/quarot test/cases/processor/quarot
git diff --check
```

## 验证边界

- 自检面向离线QuaRot，`online: True`会被明确拒绝。
- 测试使用DeepSeek V3真实旋转映射、真实QuaRot权重处理代码和真实`generate_model_forward`控制流，但使用轻量tiny模型，不下载真实DeepSeek V3大模型权重。
- 核心功能不依赖NPU、A3或外部推理框架；真实大模型可先用`compare_targets`限定新增结构，再逐步扩大范围。
