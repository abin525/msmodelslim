# 使用 `msmodelslim qat` 启动 MindSpeed ParetoQ 训练

## 适用场景

当你希望通过单个 YAML 和单条 `msmodelslim qat` 命令启动 MindSpeed QAT 训练（而不是运行独立 shell 脚本）时，使用 `apiversion: mindspeed_qat_train_v1`。

## 命令示例

```bash
msmodelslim qat \
  --config_path msmodelslim/test/smoke/configs/qwen3_4b_paretoq_train.yaml \
  --model_path /path/to/Qwen3-4B-Instruct-2507/ \
  --save_path /path/to/save/ \
  --device npu:0,1,2,3,4,5,6,7
```

说明：

- `config_path`：训练 YAML 路径，必须包含 `apiversion: mindspeed_qat_train_v1`。
- `model_path`：模型路径；当 YAML 中未设置 `spec.load` 时，可作为默认加载路径使用。
- `save_path`：保存路径；当 YAML 中未设置 `spec.save` 时，可作为默认保存路径使用。
- `model_type`：可选；若不提供，内部使用通用适配类型 `mindspeed_qat_train`。

## YAML 关键字段

- `spec.env`：训练进程环境变量（如 `CUDA_DEVICE_MAX_CONNECTIONS`）。
- `spec.working_directory`：训练执行目录（通常是 MindSpeed-LLM 根目录）。
- `spec.training_script`：训练入口脚本（例如 `posttrain_gpt.py`）。
- `spec.distributed`：torchrun 分布式参数（`nproc_per_node` 等）。
- `spec.gpt_args` / `spec.data_args` / `spec.output_args` / `spec.tune_args` / `spec.qat_args`：完整训练参数分组。
- `spec.distributed_backend` / `spec.load` / `spec.save`：启动命令尾部常用参数。

## CLI 参数字典格式

`spec.gpt_args` / `spec.data_args` / `spec.output_args` / `spec.tune_args` / `spec.qat_args` / `spec.extra_args` 与 MindSpeed-LLM 训练 shell 脚本中的参数分组一一对应：

| MindSpeed-LLM shell 变量 | msmodelslim YAML 字段 |
|--------------------------|----------------------|
| `GPT_ARGS` | `spec.gpt_args` |
| `DATA_ARGS` | `spec.data_args` |
| `OUTPUT_ARGS` | `spec.output_args` |
| `TUNE_ARGS` | `spec.tune_args` |
| 命令尾部（`--transformer-impl` 等） | `spec.qat_args` + `spec.distributed_backend` / `load` / `save` |

官方示例可参考 MindSpeed-LLM 仓库中的 `examples/mcore/qwen3/tune_qwen3_4b_4K_full_ptd.sh`。dict 格式是该脚本中 `$GPT_ARGS` 等变量的 YAML 等价写法，最终生成的 argv 与 `torchrun ... posttrain_gpt.py $GPT_ARGS $DATA_ARGS ...` 一致。

每个字段支持两种写法：

- **dict 格式**（可读性好，适合 smoke 模板）：键为参数名（不含 `--` 前缀），值为参数值。
- **list 格式**（与 shell 命令行一一对应）：直接写 argv 列表，如 `["--bf16", "--kv-channels", "128"]`。

MindSpeed-LLM / Megatron 的布尔参数**只以 flag 存在性传递**，从不使用 `--flag false`。使用 dict 格式时，`cli_args_dict_to_list()` 复现 shell 脚本中「写了 flag 才传、没写就不传」的行为：

| 场景 | MindSpeed-LLM shell | dict 写法 | 实际 argv |
|------|---------------------|-----------|-----------|
| 开启功能 | `--use-mcore-models` | `use-mcore-models: true` | `--use-mcore-models` |
| 不写 flag（默认） | （省略） | `use-mcore-models: false` | （无，与 shell 省略等价） |
| 关闭功能 | `--no-load-optim` | `no-load-optim: true` | `--no-load-optim` |
| 关闭 bias | `--disable-bias-linear` | `disable-bias-linear: true` | `--disable-bias-linear` |
| 完全对齐 shell | `$GPT_ARGS` 字符串 | 使用 list 格式 | `["--use-mcore-models", ...]` |

**注意**：dict 格式中，布尔值 `false` 表示不传该 flag，与 MindSpeed-LLM shell 脚本中省略 flag 等价，不会生成 `--flag false`。若需关闭某功能，请查阅 MindSpeed-LLM / Megatron 参数定义，使用对应的 `no-*` 或 `disable-*` flag（与官方 shell 脚本写法相同），例如 `no-load-optim: true`、`no-masked-softmax-fusion: true`、`disable-bias-linear: true`。也可改用 list 格式精确控制 argv。

## ParetoQ 注入机制

后端会通过内置 launcher 在训练脚本运行前完成 ParetoQ patch 注入：

1. 解析训练参数中的 `--qat-scheme` 等字段。
2. 调用 `msmodelslim.pytorch.mindspeed_adapter.register_paretoq_patches` 注册 patch。
3. 执行原始 `posttrain_gpt.py`，保持 MindSpeed 训练流程不变。

## 参考模板

完整 Qwen3-4B 模板可参考：

- `test/smoke/configs/qwen3_4b_paretoq_train.yaml`

