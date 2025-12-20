#!/bin/bash
# 通用参数解析脚本：供所有测试用例复用，解析 --timestamp 等公共参数
# 输出变量：TASK_TIMESTAMP（时间戳，非空）

# -------------------------- 1. 初始化默认值 --------------------------
# 默认时间戳：本地当前时间（格式与 Python 一致：YYYYMMDDHHMMSS）
TASK_TIMESTAMP=$(date +%Y%m%d%H%M%S)

# -------------------------- 2. 通用参数解析逻辑 --------------------------
# 解析命令行参数（支持 --timestamp，后续新增参数只需加 case 即可）
parse_common_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            # 解析 --timestamp 参数（值为下一个参数）
            --timestamp)
                if [[ -n "$2" && "$2" != --* ]]; then  # 确保值存在且不是下一个参数名
                    TASK_TIMESTAMP="$2"
                    shift 2  # 跳过已解析的 [--timestamp, 值]
                else
                    echo "[警告] --timestamp 缺少值，使用默认时间戳：$TASK_TIMESTAMP"
                    shift 1  # 跳过空的 --timestamp
                fi
                ;;
            # -------------------------- 3. 预留扩展：新增参数只需加这里 --------------------------
            # 示例：后续要加 --timeout，只需新增以下 case
            # --timeout)
            #     if [[ -n "$2" && "$2" != --* ]]; then
            #         CASE_TIMEOUT="$2"
            #         shift 2
            #     else
            #         echo "[警告] --timeout 缺少值，使用默认值：300秒"
            #         CASE_TIMEOUT=300
            #         shift 1
            #     fi
            #     ;;
            # 未知参数：忽略（或报错，根据需求调整）
            *)
                echo "[警告] 未知参数：$1，已忽略"
                shift 1
                ;;
        esac
    done

    # 输出解析结果（可选，方便调试）
    echo "[通用参数解析] 最终时间戳：$TASK_TIMESTAMP"
}

# -------------------------- 4. 自动执行解析（引入脚本时直接触发） --------------------------
parse_common_args "$@"