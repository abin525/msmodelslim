#!/usr/bin/env bash

# -------------------------- 核心：引入通用参数解析脚本 --------------------------
# 注意：路径需根据实际目录结构调整（如通用脚本在 ../common 目录，则写 ../common/common_arg_parser.sh）
COMMON_PARSER_PATH="../../common/common_arg_parser.sh"
if [[ ! -f "$COMMON_PARSER_PATH" ]]; then
    echo "[错误] 通用参数解析脚本不存在：$COMMON_PARSER_PATH"
    exit 1
fi
source "$COMMON_PARSER_PATH"  # 引入脚本后，自动获得 TASK_TIMESTAMP 变量

OUTPUT_DIR=${OUTPUT_RESOURCE_PATH}/output_${TASK_TIMESTAMP}/Qwen3-14B-w8a8-itersmooth


rm -rf ${OUTPUT_DIR}

msmodelslim quant \
  --model_path ${MODEL_RESOURCE_PATH}/Qwen3-14B \
  --save_path ${OUTPUT_DIR} \
  --device npu \
  --model_type Qwen3-14B \
  --config_path ./dense-w8a8-itersmooth-v1.yaml \
  --trust_remote_code True

# 需清理环境 此处不能直接做操作，不然会误以为执行成功