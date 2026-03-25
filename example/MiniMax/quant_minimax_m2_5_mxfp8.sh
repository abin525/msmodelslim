#!/usr/bin/env bash
# MiniMax-M2.5 W8A8 MXFP8 量化入口（msModelSlim 一键量化）
#
# 前置条件：
#   1) 已按仓库 install.sh 安装 msmodelslim，且不要在 msmodelslim 源码根目录直接跑 msmodelslim（避免 import 冲突）
#   2) Ascend NPU 环境、CANN、torch_npu 等与当前 msModelSlim 版本要求一致
#   3) 已下载 HF 权重目录（含 config.json、自定义 Python、分片 safetensors 等）
#      https://huggingface.co/MiniMaxAI/MiniMax-M2.5
#
# 说明：
#   - MXFP8 策略定义在 lab_practice/minimax_m2/minimax-m2.5-w8a8-mxfp8.yaml
#   - MiniMax 未在 config/config.ini 注册，必须使用 --model_type default + --trust_remote_code True
#   - 超大模型请在 YAML 中取消注释 runner: dp_layer_wise，并配合多卡，例如：
#       export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
#       export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG_PATH="${REPO_ROOT}/lab_practice/minimax_m2/minimax-m2.5-w8a8-mxfp8.yaml"

: "${MODEL_PATH:?请设置 MODEL_PATH 为本地 MiniMax-M2.5 权重目录}"
: "${SAVE_PATH:?请设置 SAVE_PATH 为量化输出目录}"

DEVICE="${DEVICE:-npu}"

msmodelslim quant \
  --model_path "${MODEL_PATH}" \
  --save_path "${SAVE_PATH}" \
  --device "${DEVICE}" \
  --model_type default \
  --config_path "${CONFIG_PATH}" \
  --trust_remote_code True
