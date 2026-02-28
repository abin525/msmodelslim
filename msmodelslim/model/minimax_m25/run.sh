#!/bin/bash
# run.sh

# 环境变量设置 (根据你的 Ascend 环境实际情况调整)
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

echo "Starting W8A8 Quantization for MiniMax 2.5..."

# 启动 modelslim 量化任务
# 注意：确保 yaml 文件路径和模型路径正确
msmodelslim quant \
    --model_path /opt/data/models/MiniMax-M2.5-BF16/ \
    --save_path /opt/data/models/MiniMax-M2.5_W8A8 \
    --model_type minimax_m2 \
    --config_path ./minimax_quant.yaml \
    --device npu:0,1,2,3 \
    --trust_remote_code True

echo "Quantization finished! Check /opt/data/models/MiniMax-M2.5_W8A8 for the output."
