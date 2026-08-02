#!/usr/bin/env bash
# Qwen3-30B-A3B 仅 GPTQ 权重量化 — 多卡效率对比（1 卡基线 vs 多卡）
#
# 量化方案：linear_quant（act=float/none 直通 + weight=gptq）
# 不含 SmoothQuant / Histogram 激活量化
#
# 用法：
#   export MODEL_PATH=/data/models/qwen/Qwen3-30B-A3B
#   export SAVE_BASE=/home/hongchuan/output/gptq_multicard_bench
#   export DEVICE_1CARD=npu:1
#   export DEVICE_MCARD=npu:1,5,6
#   bash bench_qwen3_30b_gptq_multicard.sh
#
# 可选：
#   bash bench_qwen3_30b_gptq_multicard.sh --1card-only
#   bash bench_qwen3_30b_gptq_multicard.sh --mcard-only

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/../../../.." &>/dev/null && pwd)
CONFIG_PATH="${CONFIG_PATH:-${SCRIPT_DIR}/../configs/qwen3-30b-gptq-only-w8a8.yaml}"

# 优先 source 量化环境（OMP/MKL + taskset 约定），避免单核亲和导致加载极慢
QUANT_ENV_SH="${QUANT_ENV_SH:-/home/hongchuan/msmodelslim-agent/tools/quant-env.sh}"
if [[ -f "${QUANT_ENV_SH}" ]]; then
  # shellcheck disable=SC1090
  source "${QUANT_ENV_SH}"
fi

MODEL_PATH="${MODEL_PATH:-/data/models/qwen/Qwen3-30B-A3B}"
SAVE_BASE="${SAVE_BASE:-/home/hongchuan/output/gptq_multicard_bench}"
DEVICE_1CARD="${DEVICE_1CARD:-npu:1}"
DEVICE_MCARD="${DEVICE_MCARD:-npu:1,5,6}"
MODEL_TYPE="${MODEL_TYPE:-Qwen3-30B}"
# 父进程不要绑死在 0-63：多卡 spawn 子进程会继承亲和性掩码，导致无法再扩到其他核。
# 多卡时由各 rank 在 HCCL init 后自行绑核（默认每 rank 64 核：0-63 / 64-127 / ...）。
# 单卡时可用 CPU_AFFINITY 限制父进程；多卡默认不 taskset。
CPU_AFFINITY="${CPU_AFFINITY:-}"
CORES_PER_RANK="${CORES_PER_RANK:-64}"
export MSMODELSLIM_CORES_PER_RANK="${CORES_PER_RANK}"

RUN_1CARD=1
RUN_MCARD=1
for arg in "$@"; do
  case "$arg" in
    --1card-only) RUN_MCARD=0 ;;
    --mcard-only) RUN_1CARD=0 ;;
  esac
done

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-64}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-64}"
export MKL_DYNAMIC="${MKL_DYNAMIC:-FALSE}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}"

LOG_DIR="${SAVE_BASE}/logs"
RESULT_FILE="${SAVE_BASE}/bench_result.txt"
mkdir -p "${LOG_DIR}"
: > "${RESULT_FILE}"

run_quant() {
  local tag="$1"
  local device="$2"
  local save_path="${SAVE_BASE}/${tag}"
  local log_file="${LOG_DIR}/${tag}.log"

  echo "============================================"
  echo "[${tag}] device=${device}"
  echo "  model: ${MODEL_PATH}"
  echo "  save:  ${save_path}"
  echo "  log:   ${log_file}"
  echo "============================================"

  rm -rf "${save_path}"
  mkdir -p "${save_path}"

  local start_ts end_ts elapsed
  start_ts=$(date +%s)

  # 多卡：父进程保持全核可见，子 rank 各自绑 64 核；单卡：可选 CPU_AFFINITY
  local -a cmd=(msmodelslim quant
    --model_type "${MODEL_TYPE}"
    --model_path "${MODEL_PATH}"
    --save_path "${save_path}"
    --config_path "${CONFIG_PATH}"
    --device "${device}"
    --trust_remote_code True
  )
  if [[ -n "${CPU_AFFINITY}" ]]; then
    taskset -c "${CPU_AFFINITY}" "${cmd[@]}" 2>&1 | tee "${log_file}"
  else
    "${cmd[@]}" 2>&1 | tee "${log_file}"
  fi

  end_ts=$(date +%s)
  elapsed=$((end_ts - start_ts))
  echo "${tag} ${device} ${elapsed}s" >> "${RESULT_FILE}"
  echo "[${tag}] 完成，耗时 ${elapsed}s ($((elapsed / 60))min)"
}

cd "${PROJECT_DIR}"

# 默认先跑多卡再跑单卡（多卡占用大，优先在空闲卡上启动）
if [[ "${RUN_MCARD}" -eq 1 ]]; then
  MCARD_TAG="mcard_${DEVICE_MCARD//,/_}"
  MCARD_TAG="${MCARD_TAG//:/_}"
  run_quant "${MCARD_TAG}" "${DEVICE_MCARD}"
fi

if [[ "${RUN_1CARD}" -eq 1 ]]; then
  run_quant "1card_baseline" "${DEVICE_1CARD}"
fi

echo ""
echo "========== 汇总 =========="
cat "${RESULT_FILE}"

if [[ "${RUN_1CARD}" -eq 1 && "${RUN_MCARD}" -eq 1 ]]; then
  t1=$(awk '/1card_baseline/ {print $3}' "${RESULT_FILE}" | sed 's/s//')
  t2=$(awk '/mcard_/ {print $3}' "${RESULT_FILE}" | sed 's/s//')
  if [[ -n "${t1}" && -n "${t2}" && "${t2}" -gt 0 ]]; then
    python3 - <<PY
t1, t2 = float("${t1}"), float("${t2}")
speedup = t1 / t2
print(f"单卡: {t1:.0f}s  多卡: {t2:.0f}s  加速比: {speedup:.2f}x")
PY
  fi
fi
