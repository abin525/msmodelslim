# 使用 `msmodelslim qat` 启动 MindSpeed ParetoQ 训练

## 适用场景

当你希望通过单个 YAML 和单条 `msmodelslim qat` 命令启动 MindSpeed QAT 训练（而不是运行独立 shell 脚本）时，使用 `apiversion: mindspeed_qat_train_v1`。

## 命令示例

```bash
msmodelslim qat \
  --config_path /data/yhw/msmodelslim/test/smoke/configs/qwen3_4b_paretoq_train.yaml \
  --model_path /shared-nvme/Qwen3-4B-Instruct-2507 \
  --save_path /shared-nvme/yhw/no_weight_decay \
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

## ParetoQ 注入机制

后端会通过内置 launcher 在训练脚本运行前完成 ParetoQ patch 注入：

1. 解析训练参数中的 `--qat-scheme` 等字段。
2. 调用 `msmodelslim.pytorch.mindspeed_adapter.register_paretoq_patches` 注册 patch。
3. 执行原始 `posttrain_gpt.py`，保持 MindSpeed 训练流程不变。

## 参考模板

完整 Qwen3-4B 模板可参考：

- `test/smoke/configs/qwen3_4b_paretoq_train.yaml`

