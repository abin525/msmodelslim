# `msmodelslim qat` 命令说明

## 定位

- `msmodelslim quant`：面向量化流程（最佳实践检索、量化算法编排、权重导出）。
- `msmodelslim qat`：面向训练委托流程（按 YAML 将训练任务委托给 QAT 后端）。

首版 `qat` 命令仅支持 `mindspeed_qat_train_v1`，用于 ParetoQ 训练。

## 命令格式

```bash
msmodelslim qat \
  --config_path <train_yaml> \
  --model_path <model_dir> \
  --save_path <save_dir> \
  --device npu:0,1,2,3 \
  [--model_type <model_type>] \
  [--trust_remote_code True|False]
```

## 参数说明

- `config_path`：必选，QAT 配置文件路径（YAML），且 `apiversion` 必须是 `mindspeed_qat_train_v1`。
- `model_path`：必选，原始模型路径，作为训练默认加载路径（当 YAML 未设置 `spec.load`）。
- `save_path`：必选，训练输出路径，作为训练默认保存路径（当 YAML 未设置 `spec.save`）。
- `device`：可选，默认 `npu`，支持 `npu:0,1,2,3` 这类多卡格式。
- `model_type`：可选，不填时内部使用 `mindspeed_qat_train` 占位模型类型。
- `trust_remote_code`：可选，默认 `False`。

## 最小可运行示例（Qwen3-4B + ParetoQ）

```bash
msmodelslim qat \
  --config_path msmodelslim/test/smoke/configs/qwen3_4b_paretoq_train.yaml \
  --model_path /path/to/Qwen3-4B-Instruct-2507 \
  --save_path /path/to/paretoq_train_out \
  --device npu:0,1,2,3,4,5,6,7
```

## 配置模板

- 推荐直接使用模板：`test/smoke/configs/qwen3_4b_paretoq_train.yaml`
- 训练参数分组可通过以下字段完整传递给 MindSpeed：
  - `spec.gpt_args`
  - `spec.data_args`
  - `spec.output_args`
  - `spec.tune_args`
  - `spec.qat_args`
  - `spec.extra_args`

dict 格式与 MindSpeed-LLM shell 脚本（`GPT_ARGS` 等）等价；布尔 `false` 表示不传 flag。关闭功能请使用 `no-*` / `disable-*` flag，详见 [MindSpeed QAT 训练](mindspeed_qat_train.md#cli-参数字典格式) 中的「CLI 参数字典格式」小节。

## 相关文档

- `mindspeed_qat_train_v1` 说明：`docs/zh/user_guide/feature_guide/quick_quantization_v1/mindspeed_qat_train.md`
