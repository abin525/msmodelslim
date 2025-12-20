#!/usr/bin/env bash

#rm -rf $PROJECT_PATH/output/llm_ptq_w4a16_pergroup_hqq
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False

# -------------------------- 核心：引入通用参数解析脚本 --------------------------
# 注意：路径需根据实际目录结构调整（如通用脚本在 ../common 目录，则写 ../common/common_arg_parser.sh）
COMMON_PARSER_PATH="../../common/common_arg_parser.sh"
if [[ ! -f "$COMMON_PARSER_PATH" ]]; then
    echo "[错误] 通用参数解析脚本不存在：$COMMON_PARSER_PATH"
    exit 1
fi
source "$COMMON_PARSER_PATH"  # 引入脚本后，自动获得 TASK_TIMESTAMP 变量

# 1. 拼接唯一输出目录（用 TASK_TIMESTAMP）
OUTPUT_DIR=${OUTPUT_RESOURCE_PATH}/output_${TASK_TIMESTAMP}/llm_ptq_w4a16_pergroup_hqq
export OUTPUT_DIR
rm -rf ${OUTPUT_DIR}
python run.py