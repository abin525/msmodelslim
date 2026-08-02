#!/usr/bin/env bash
# 从 ModelScope 下载多卡量化验收所需的模型权重
#
# 用法：
#   bash test/quant_multicard_verify/common/download_models.sh            # 下载全部模型（scene1/2/3/4）
#   bash test/quant_multicard_verify/common/download_models.sh scene1     # 只下载场景1 模型（Qwen3-30B-A3B）
#   bash test/quant_multicard_verify/common/download_models.sh scene4     # 下载场景4 默认模型（MiniMax-M2.7）
#   bash test/quant_multicard_verify/common/download_models.sh minimax2.5 # 场景4 备选：MiniMax-M2.5
#
# 可用参数：scene1 | scene2 | scene3 | scene4 | minimax2.5 | all（默认）
#
# 可选环境变量：
#   MODEL_DIR              模型存放根目录（默认 $HOME/enjun/models，
#                          与 scenes/*/bench.sh 的默认 MODEL_PATH 保持一致）
#   MODELSCOPE_REVISION    模型 revision（默认 master）
#
# 依赖：pip install modelscope（脚本会自动检查，未安装时给出提示）
#
# 说明：
#   - 使用 modelscope 的 snapshot_download，支持断点续传；已存在且完整时自动跳过
#   - 模型仓库 ID 对应关系（ModelScope 官方仓库）：
#       scene1  -> Qwen/Qwen3-30B-A3B
#       scene2  -> Qwen/Qwen3-32B
#       scene3  -> deepseek-ai/DeepSeek-V4-Flash
#       scene4  -> MiniMax/MiniMax-M2.7（备选 minimax2.5 -> MiniMax/MiniMax-M2.5）

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-$HOME/enjun/models}"
REVISION="${MODELSCOPE_REVISION:-master}"

# 场景/别名 -> "ModelScope 仓库 ID|本地目录名"
declare -A MODELS=(
  [scene1]="Qwen/Qwen3-30B-A3B|Qwen3-30B-A3B"
  [scene2]="Qwen/Qwen3-32B|Qwen3-32B"
  [scene3]="deepseek-ai/DeepSeek-V4-Flash|DeepSeek-V4-Flash"
  [scene4]="MiniMax/MiniMax-M2.7|MiniMax-M2.7"
  [minimax2.5]="MiniMax/MiniMax-M2.5|MiniMax-M2.5"
)

# ---------- 依赖检查 ----------
if ! python3 -c "import modelscope" &>/dev/null; then
  echo "[ERROR] 未检测到 modelscope，请先安装：pip install modelscope" >&2
  exit 1
fi

# ---------- 解析参数 ----------
targets=()
if [[ $# -eq 0 ]]; then
  targets=(scene1 scene2 scene3 scene4)
else
  for arg in "$@"; do
    if [[ "${arg}" == "all" ]]; then
      targets=(scene1 scene2 scene3 scene4)
    elif [[ -n "${MODELS[${arg}]:-}" ]]; then
      targets+=("${arg}")
    else
      echo "[ERROR] 未知参数: ${arg}（可用: scene1 scene2 scene3 scene4 minimax2.5 all）" >&2
      exit 1
    fi
  done
fi

# ---------- 下载 ----------
mkdir -p "${MODEL_DIR}"
echo "模型存放目录: ${MODEL_DIR}"

for key in "${targets[@]}"; do
  IFS='|' read -r repo_id local_name <<< "${MODELS[${key}]}"
  local_dir="${MODEL_DIR}/${local_name}"

  echo ""
  echo "============================================"
  echo "[${key}] 仓库: ${repo_id}"
  echo "  下载到: ${local_dir}"
  echo "============================================"

  python3 - "${repo_id}" "${local_dir}" "${REVISION}" <<'PY'
import sys
from modelscope import snapshot_download

repo_id, local_dir, revision = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(repo_id, local_dir=local_dir, revision=revision)
print(f"完成: {repo_id} -> {local_dir}")
PY
done

echo ""
echo "========== 全部下载完成 =========="
for key in "${targets[@]}"; do
  IFS='|' read -r repo_id local_name <<< "${MODELS[${key}]}"
  echo "  ${key}: ${MODEL_DIR}/${local_name}  (${repo_id})"
done
