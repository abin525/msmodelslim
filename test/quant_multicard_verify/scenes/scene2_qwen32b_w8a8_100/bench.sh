#!/usr/bin/env bash
# 场景2：Qwen3-32B（dense）SmoothQuant+Histogram+GPTQ W8A8（100条）多卡加速比基准
# 验收：精度损失<1%，4卡加速比>=1.2x，8卡加速比>=2.4x
# 用法：bash bench.sh [--1card-only|--4card-only|--8card-only]
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/../../../.." &>/dev/null && pwd)
BENCH_TEMPLATE="${PROJECT_DIR}/test/quant_multicard_verify/common/bench_template.sh"

export MODEL_TYPE="Qwen3-32B"
export MODEL_PATH="${MODEL_PATH:-$HOME/enjun/models/Qwen3-32B}"
export CONFIG_PATH="test/quant_multicard_verify/scenes/scene2_qwen32b_w8a8_100/config.yaml"
export SAVE_BASE="${SAVE_BASE:-$HOME/enjun/models/out/scene2-qwen32b-w8a8-100}"

for arg in "$@"; do
  case "$arg" in
    --1card-only) export RUN_4CARD=0; export RUN_8CARD=0 ;;
    --4card-only) export RUN_1CARD=0; export RUN_8CARD=0 ;;
    --8card-only) export RUN_1CARD=0; export RUN_4CARD=0 ;;
  esac
done

exec bash "${BENCH_TEMPLATE}"
