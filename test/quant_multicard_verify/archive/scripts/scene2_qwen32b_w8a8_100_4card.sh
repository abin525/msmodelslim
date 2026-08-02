#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=48
export MKL_NUM_THREADS=48
export HCCL_CONNECT_TIMEOUT=600

# 定位项目根目录（脚本位于 test/quant_multicard_verify/scripts/quant/ 下，上溯 4 级）
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_DIR=$(cd "${SCRIPT_DIR}/../../../.." &>/dev/null && pwd)
cd "${PROJECT_DIR}"
exec msmodelslim quant \
  --model_type Qwen3-32B \
  --model_path ~/enjun/models/Qwen3-32B \
  --save_path ~/enjun/models/out/scene2-qwen32b-w8a8-100 \
  --config_path test/quant_multicard_verify/configs/scene2-qwen32b-w8a8-100.yaml \
  --device npu:0,1,2,3 \
  --trust_remote_code True
