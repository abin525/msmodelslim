#!/bin/bash
# ParetoQ 训练后 MG -> HF 权重转换示例
# 用法：按需修改下方路径后执行

source /usr/local/Ascend/ascend-toolkit/set_env.sh
export CUDA_DEVICE_MAX_CONNECTIONS=1

# checkpoint 反序列化依赖 megatron 模块（位于 Megatron-LM / MindSpeed-LLM 仓库）
MS_ROOT="${MS_ROOT:-/path/to/your/ms_root}"
export PYTHONPATH="${MS_ROOT}/Megatron-LM:${MS_ROOT}/MindSpeed-LLM:${MS_ROOT}/MindSpeed:${PYTHONPATH}"

python -m msmodelslim.pytorch.mindspeed_adapter.checkpoint \
    --load-model-type mg \
    --save-model-type hf \
    --load-dir /path/to/load/mg_checkpoint/ \
    --save-dir /path/to/save/hf_checkpoint/ \
    --hf-cfg-dir /path/to/origin_hf_config/ \
    --model-type-hf qwen3
