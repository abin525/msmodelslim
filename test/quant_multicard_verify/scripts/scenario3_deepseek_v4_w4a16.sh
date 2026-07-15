#!/usr/bin/env bash
# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
#
# 场景3：DeepSeek-V4-Flash W4A16（100条数据集）
# 量化方案：QuaRot + SmoothQuant + W4A16 LinearQuant (SSZ)
#
# 前置条件：
#   1. 已安装 msmodelslim
#   2. 已设置 OMP/MKL 环境变量（OMP_NUM_THREADS=64, OMP_PROC_BIND=close, OMP_PLACES=cores, MKL_NUM_THREADS=64, MKL_DYNAMIC=FALSE）
#   3. NPU 环境可用
#   4. transformers==4.48.2
#   5. 模型文件已下载到 MODEL_PATH 指定路径
#
# 用法：
#   export MODEL_PATH=/path/to/DeepSeek-V4-Flash
#   export SAVE_BASE=/path/to/output
#   export DEVICE="npu:0"              # 单卡（默认）
#   export DEVICE="npu:0,1,2,3"        # 4卡多卡
#   bash run.sh

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/../../.." &>/dev/null && pwd)
CONFIG_DIR=$(cd "$SCRIPT_DIR/../configs" &>/dev/null && pwd)

MODEL_PATH="${MODEL_PATH:?环境变量 MODEL_PATH 未设置，请指定 DeepSeek-V4-Flash 模型路径}"
SAVE_BASE="${SAVE_BASE:-${PROJECT_DIR}/test/quant_multicard_verify/output}"
DEVICE="${DEVICE:-npu:0}"
SCENARIO_NAME="scenario3_deepseek-v4-flash_w4a16-100"
SAVE_PATH="${SAVE_BASE}/${SCENARIO_NAME}"

echo "============================================"
echo "场景3：DeepSeek-V4-Flash W4A16（100条数据集）"
echo "模型路径: ${MODEL_PATH}"
echo "输出路径: ${SAVE_PATH}"
echo "配置文件: ${CONFIG_DIR}/deepseek_v4_w4a16-100.yaml"
echo "设备:     ${DEVICE}"
echo "============================================"

rm -rf "${SAVE_PATH}"
mkdir -p "${SAVE_PATH}"

msmodelslim quant \
  --model_type DeepSeek-V4-Flash \
  --model_path "${MODEL_PATH}" \
  --save_path "${SAVE_PATH}" \
  --config_path "${CONFIG_DIR}/deepseek_v4_w4a16-100.yaml" \
  --device "${DEVICE}" \
  --trust_remote_code True

echo "============================================"
echo "场景3 量化完成！输出路径：${SAVE_PATH}"
echo "============================================"