#!/usr/bin/env bash
# 通用多卡量化加速比基准脚本（wall-clock 整流程计时）
#
# 验收口径：同一份 config/校准数据，1 卡全流程耗时 t1，N 卡全流程耗时 tN，
#           加速比 = t1 / tN。这是验收标准使用的"整流程加速比"，
#           区别于 DTS 调度器内部日志的 exec_s/wall 加速比。
#
# 用法：
#   MODEL_TYPE=Qwen3-30B \
#   MODEL_PATH=~/enjun/models/Qwen3-30B-A3B \
#   CONFIG_PATH=test/quant_multicard_verify/scenes/scene1_qwen30b_w8a8_500/config.yaml \
#   SAVE_BASE=~/enjun/models/out/scene1-bench \
#   bash test/quant_multicard_verify/common/bench_template.sh
#
# 可选环境变量：
#   DEVICE_1CARD  单卡设备（默认 npu:0）
#   DEVICE_4CARD  4 卡设备（默认 npu:0,1,2,3）
#   DEVICE_8CARD  8 卡设备（默认 npu:0,1,2,3,4,5,6,7）
#   RUN_1CARD=0   跳过单卡基线（默认 1）
#   RUN_4CARD=0   跳过 4 卡（默认 1）
#   RUN_8CARD=0   跳过 8 卡（默认 1）
#   CPU_AFFINITY  单卡时 taskset 绑核（多卡默认不绑，子 rank 自行绑核）
#   CORES_PER_RANK 每 rank 绑核数（默认 64，经 MSMODELSLIM_CORES_PER_RANK 生效）

set -euo pipefail

# 定位项目根目录（本脚本位于 test/quant_multicard_verify/common/ 下，上溯 3 级）
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/../../.." &>/dev/null && pwd)
cd "${PROJECT_DIR}"

# ---------- 必填参数 ----------
: "${MODEL_TYPE:?请设置 MODEL_TYPE（如 Qwen3-30B）}"
: "${MODEL_PATH:?请设置 MODEL_PATH（原始 float 模型路径）}"
: "${CONFIG_PATH:?请设置 CONFIG_PATH（量化配置文件，相对项目根）}"
: "${SAVE_BASE:?请设置 SAVE_BASE（产物/日志根目录）}"

# ---------- 可选参数 ----------
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-64}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-64}"
export MKL_DYNAMIC="${MKL_DYNAMIC:-FALSE}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}"
CORES_PER_RANK="${CORES_PER_RANK:-64}"
export MSMODELSLIM_CORES_PER_RANK="${CORES_PER_RANK}"
CPU_AFFINITY="${CPU_AFFINITY:-}"

DEVICE_1CARD="${DEVICE_1CARD:-npu:0}"
DEVICE_4CARD="${DEVICE_4CARD:-npu:0,1,2,3}"
DEVICE_8CARD="${DEVICE_8CARD:-npu:0,1,2,3,4,5,6,7}"
RUN_1CARD="${RUN_1CARD:-1}"
RUN_4CARD="${RUN_4CARD:-1}"
RUN_8CARD="${RUN_8CARD:-1}"

# 优先 source 量化环境（OMP/MKL + taskset 约定），避免单核亲和导致加载极慢
QUANT_ENV_SH="${QUANT_ENV_SH:-}"
if [[ -n "${QUANT_ENV_SH}" && -f "${QUANT_ENV_SH}" ]]; then
  # shellcheck disable=SC1090
  source "${QUANT_ENV_SH}"
fi

LOG_DIR="${SAVE_BASE}/logs"
RESULT_FILE="${SAVE_BASE}/bench_result.txt"
mkdir -p "${LOG_DIR}"
: > "${RESULT_FILE}"

# 单卡/多卡共用：父进程保持全核可见（多卡 spawn 子进程会继承亲和性掩码）。
# 单卡时可用 CPU_AFFINITY 限制父进程；多卡由各 rank 在 HCCL init 后自行绑核。
run_quant() {
  local tag="$1"
  local device="$2"
  local save_path="${SAVE_BASE}/${tag}"
  local log_file="${LOG_DIR}/${tag}.log"

  echo "============================================"
  echo "[${tag}] device=${device}"
  echo "  model: ${MODEL_PATH}"
  echo "  config: ${CONFIG_PATH}"
  echo "  save:  ${save_path}"
  echo "  log:   ${log_file}"
  echo "============================================"

  rm -rf "${save_path}"
  mkdir -p "${save_path}"

  local start_ts end_ts elapsed
  start_ts=$(date +%s)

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

# ---------- 执行：先多卡后单卡（多卡占用大，优先在空闲卡上启动） ----------
if [[ "${RUN_4CARD}" -eq 1 ]]; then
  run_quant "4card" "${DEVICE_4CARD}"
fi

if [[ "${RUN_8CARD}" -eq 1 ]]; then
  run_quant "8card" "${DEVICE_8CARD}"
fi

if [[ "${RUN_1CARD}" -eq 1 ]]; then
  run_quant "1card_baseline" "${DEVICE_1CARD}"
fi

echo ""
echo "========== 汇总（wall-clock 整流程） =========="
cat "${RESULT_FILE}"

# ---------- 计算加速比 ----------
if [[ "${RUN_1CARD}" -eq 1 ]]; then
  t1=$(awk '/1card_baseline/ {print $3}' "${RESULT_FILE}" | sed 's/s//')
  if [[ -n "${t1}" && "${t1}" -gt 0 ]]; then
    python3 - <<PY
import re

t1 = float("${t1}")
rows = {}
for line in open("${RESULT_FILE}"):
    parts = line.split()
    if len(parts) == 3 and parts[2].endswith("s"):
        rows[parts[0]] = float(parts[2][:-1])

print(f"单卡基线: {t1:.0f}s")
for tag in ("4card", "8card"):
    if tag in rows:
        print(f"{tag}: {rows[tag]:.0f}s  加速比: {t1 / rows[tag]:.2f}x")
PY
  fi
fi
