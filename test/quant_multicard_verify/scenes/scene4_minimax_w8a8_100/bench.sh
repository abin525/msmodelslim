#!/usr/bin/env bash
# 场景4：MiniMax-M2.5/M2.7 SmoothQuant+Histogram+GPTQ W8A8（100条）多卡加速比基准
# 验收：正常运行，4卡加速比>=2x，8卡加速比>=4x
# 用法：bash bench.sh [--1card-only|--4card-only|--8card-only]
# 注意：默认 MiniMax-M2.7；如需 M2.5 请覆盖 MODEL_TYPE 与 MODEL_PATH
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/../../../.." &>/dev/null && pwd)
BENCH_TEMPLATE="${PROJECT_DIR}/test/quant_multicard_verify/common/bench_template.sh"

export MODEL_TYPE="${MODEL_TYPE:-MiniMax-M2.7}"
export MODEL_PATH="${MODEL_PATH:-$HOME/enjun/models/MiniMax-M2.7}"
export CONFIG_PATH="test/quant_multicard_verify/scenes/scene4_minimax_w8a8_100/config.yaml"
export SAVE_BASE="${SAVE_BASE:-$HOME/enjun/models/out/scene4-minimax-w8a8-100}"

for arg in "$@"; do
  case "$arg" in
    --1card-only) export RUN_4CARD=0; export RUN_8CARD=0 ;;
    --4card-only) export RUN_1CARD=0; export RUN_8CARD=0 ;;
    --8card-only) export RUN_1CARD=0; export RUN_4CARD=0 ;;
  esac
done

exec bash "${BENCH_TEMPLATE}"
