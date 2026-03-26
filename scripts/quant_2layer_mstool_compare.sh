#!/usr/bin/env bash
# 减层（2 层）量化后，用 mstool 对比权重目录。
#
# 依赖：msmodelslim quant、mstool；MSMODELSLIM_NUM_HIDDEN_LAYERS（见 transformers 加载）。
#
# 用法示例：
#   export MODEL_PATH=/path/to/Qwen3-30B-A3B
#   export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
#   export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
#
#   # B) 两次相同并行配置（可复现性）
#   ./scripts/quant_2layer_mstool_compare.sh run-twice
#
#   # D) 单次 2 层量化
#   ./scripts/quant_2layer_mstool_compare.sh run-once
#
# 两阶段 SSZ 物化（设计与调试入口）见：
#   docs/zh/developer_guide/distributed_task_scheduler.md
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

NUM_LAYERS="${MSMODELSLIM_NUM_HIDDEN_LAYERS:-2}"
MODEL_PATH="${MODEL_PATH:-/home/openmind/.local/models/Qwen3-30B-A3B}"
MODEL_TYPE="${MODEL_TYPE:-Qwen3-30B}"
QUANT_TYPE="${QUANT_TYPE:-w4a8}"
BASE_OUT="${BASE_OUT:-$HOME/.local/models/quant_2layer_mstool_cmp}"
SAVE_A="${SAVE_A:-$BASE_OUT/run_a}"
SAVE_B="${SAVE_B:-$BASE_OUT/run_b}"
SAVE_PARALLEL="${SAVE_PARALLEL:-$BASE_OUT/parallel}"
MSMODELSLIM_LOG_LEVEL="${MSMODELSLIM_LOG_LEVEL:-info}"

# $1=out_dir
_run_quant() {
  local out="$1"
  rm -rf "$out"
  mkdir -p "$out"
  export MSMODELSLIM_NUM_HIDDEN_LAYERS="$NUM_LAYERS"
  export MSMODELSLIM_LOG_LEVEL
  # shellcheck disable=SC2086
  msmodelslim quant \
    --model_type "$MODEL_TYPE" \
    --model_path "$MODEL_PATH" \
    --save_path "$out" \
    --device "${DEVICE:-npu:0,1,2,3}" \
    --quant_type "$QUANT_TYPE" \
    --trust_remote_code True \
    2>&1 | tee "$out/run.log"
}

_cmp() {
  local a="$1"
  local b="$2"
  if [[ ! -d "$a" || ! -d "$b" ]]; then
    echo "cmp-only: 目录不存在: $a 或 $b" >&2
    exit 1
  fi
  echo "==> mstool cmp \"$a\" \"$b\""
  mstool cmp "$a" "$b"
  echo "==> mstool cmp 完成（无差异则退出码为 0）"
}

mode="${1:-help}"

case "$mode" in
  run-twice)
    echo "==> MSMODELSLIM_NUM_HIDDEN_LAYERS=$NUM_LAYERS 第一次（并行） -> $SAVE_A"
    _run_quant "$SAVE_A"
    echo "==> MSMODELSLIM_NUM_HIDDEN_LAYERS=$NUM_LAYERS 第二次（并行） -> $SAVE_B"
    _run_quant "$SAVE_B"
    _cmp "$SAVE_A" "$SAVE_B"
    ;;
  run-once)
    echo "==> MSMODELSLIM_NUM_HIDDEN_LAYERS=$NUM_LAYERS 单次（并行） -> $SAVE_A"
    _run_quant "$SAVE_A"
    ;;
  cmp-only)
    if [[ $# -lt 3 ]]; then
      echo "用法: $0 cmp-only <dir_a> <dir_b>" >&2
      exit 1
    fi
    _cmp "$2" "$3"
    ;;
  help|*)
    sed -n '2,45p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
    ;;
esac
