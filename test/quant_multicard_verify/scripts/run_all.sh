#!/usr/bin/env bash
# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
#
# 多卡量化验收测试全量执行脚本
#
# 对每个验收场景自动执行 1卡基线 → 4卡 → 8卡 三轮量化，
# 记录耗时，计算加速比，输出汇总表。
#
# 前置条件：
#   1. 已安装 msmodelslim
#   2. 已设置 OMP/MKL 环境变量（OMP_NUM_THREADS=64, OMP_PROC_BIND=close, OMP_PLACES=cores, MKL_NUM_THREADS=64, MKL_DYNAMIC=FALSE）
#   3. NPU 环境可用（至少 1 卡，全量验证需 8 卡）
#   4. 所有模型文件已下载到对应路径
#   5. 校准数据集 `lab_calib/mix_calib.jsonl` 已存在于仓库中
#
# 用法：
#   export QWEN3_30B_PATH=/path/to/Qwen3-30B-A3B
#   export QWEN3_32B_PATH=/path/to/Qwen3-32B
#   export DSV4_PATH=/path/to/DeepSeek-V4-Flash
#   export MINIMAX_PATH=/path/to/MiniMax-M2.7
#   export SAVE_BASE=/path/to/output
#   bash run_all.sh                          # 全量执行（1卡+4卡+8卡）
#   bash run_all.sh --single                 # 只跑 1卡 基线
#   bash run_all.sh --multi4                 # 只跑 4卡
#   bash run_all.sh --multi8                 # 只跑 8卡
#   bash run_all.sh --scenario 1             # 只跑指定场景
#   bash run_all.sh --accuracy               # 跑完后执行 mstool 精度对比

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/../.." &>/dev/null && pwd)
SAVE_BASE="${SAVE_BASE:-${PROJECT_DIR}/test/quant_multicard_verify/output}"
LOG_DIR="${SAVE_BASE}/logs"
RESULTS_FILE="${SAVE_BASE}/.run_results.tmp"

mkdir -p "${SAVE_BASE}" "${LOG_DIR}"
rm -f "${RESULTS_FILE}"
touch "${RESULTS_FILE}"

# ============================================================================
# 场景定义
# ============================================================================
# 每个场景: 场景名 | 模型类型 | 模型路径环境变量 | 配置YAML | 数据集 | 期望4卡加速比 | 期望8卡加速比 | 期望精度损失
SCENARIO_DEFS=(
  "1|Qwen3-30B-A3B W8A8 (500条)|Qwen3-30B|QWEN3_30B_PATH|scenario1_qwen3_30b_a3b_w8a8.sh|qwen3-30b-a3b-w8a8-500.yaml|mix_calib.jsonl|2.0|4.0|1%"
  "2|Qwen3-32B W8A8 (100条)|Qwen3-32B|QWEN3_32B_PATH|scenario2_qwen3_32b_w8a8.sh|qwen3-32b-dense-w8a8-100.yaml|mix_calib.jsonl|1.2|2.4|1%"
  "3|DeepSeek-V4-Flash W4A16 (100条)|DeepSeek-V4-Flash|DSV4_PATH|scenario3_deepseek_v4_w4a16.sh|deepseek_v4_w4a16-100.yaml|mix_calib.jsonl|2.0|4.0|N/A"
  "4|MiniMax-M2.7 W8A8 (100条)|MiniMax-M2.7|MINIMAX_PATH|scenario4_minimax_m27_w8a8.sh|minimax_m27_w8a8-100.yaml|mix_calib.jsonl|2.0|4.0|N/A"
  "6|Qwen3-30B-A3B W4A16 (100条)|Qwen3-30B|QWEN3_30B_PATH|scenario5_qwen3_30b_a3b_w4a16.sh|qwen3-30b-a3b-w4a16-100.yaml|mix_calib.jsonl|2.0|4.0|1%"
)

# 设备配置
DEVICE_SINGLE="npu:0"
DEVICE_MULTI4="npu:0,1,2,3"
DEVICE_MULTI8="npu:0,1,2,3,4,5,6,7"

# 运行模式
RUN_SINGLE=true
RUN_MULTI4=true
RUN_MULTI8=true
RUN_ACCURACY=false
FILTER_SCENARIO=""

# ============================================================================
# 辅助函数
# ============================================================================

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()  { echo -e "${BLUE}[INFO]${NC}  $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }

# 存储结果: results_set <key> <value>
results_set() { echo "$1=$2" >> "$RESULTS_FILE"; }
# 读取结果: results_get <key>
results_get() { grep "^$1=" "$RESULTS_FILE" 2>/dev/null | tail -1 | sed 's/^[^=]*=//'; }

# 格式化时间（秒 -> 分:秒）
fmt_time() {
    local s=$1
    printf "%dm%02ds" $((s / 60)) $((s % 60))
}

# 运行单个场景 × 单种设备配置
# 参数: $1=场景编号, $2=场景描述, $3=模型类型, $4=模型路径环境变量名, $5=脚本名, $6=设备标签, $7=设备值
run_single_pass() {
    local sid=$1 desc=$2 model_type=$3 model_var=$4 script_name=$5 dev_label=$6 dev_value=$7

    local script_path="${SCRIPT_DIR}/${script_name}"

    # 构建保存路径（区分设备数）
    local nproc=1
    if [ "$dev_label" = "multi4" ]; then nproc=4; fi
    if [ "$dev_label" = "multi8" ]; then nproc=8; fi
    local save_path="${SAVE_BASE}/scenario${sid}/${nproc}card"
    mkdir -p "$save_path"

    local log_file="${LOG_DIR}/scenario${sid}_${nproc}card.log"
    local time_file="${SAVE_BASE}/.time_scenario${sid}_${nproc}card"

    echo ""
    echo "───────────────────────────────────────────────────────────────────────────"
    info "场景${sid}: ${desc}"
    info "  设备: ${dev_value} (${nproc}卡)"
    info "  保存: ${save_path}"
    echo "───────────────────────────────────────────────────────────────────────────"

    # 跳过已有结果（断点续跑）
    if [ -f "$time_file" ]; then
        local prev_time
        prev_time=$(cat "$time_file")
        warn "已有运行记录 ($(fmt_time prev_time))，跳过。如需重新运行请删除: $time_file"
        results_set "t_${sid}_${dev_label}" "$prev_time"
        echo ""
        return 0
    fi

    # 执行量化
    local start_time end_time elapsed
    start_time=$(date +%s)

    export MODEL_PATH="${!model_var:-}"
    export SAVE_BASE="${save_path}"
    export DEVICE="${dev_value}"

    # 用 bash -c 执行，捕获退出码
    set +e
    bash "$script_path" > "$log_file" 2>&1
    local exit_code=$?
    set -e

    end_time=$(date +%s)
    elapsed=$(( end_time - start_time ))
    echo "$elapsed" > "$time_file"
    results_set "t_${sid}_${dev_label}" "$elapsed"

    if [ $exit_code -ne 0 ]; then
        error "量化失败 (exit code: $exit_code)，耗时: $(fmt_time elapsed)"
        echo "  日志: $log_file"
        results_set "s_${sid}_${dev_label}" "FAIL"
        return 1
    else
        ok "量化完成，耗时: $(fmt_time elapsed)"
        results_set "s_${sid}_${dev_label}" "PASS"
    fi
    echo ""
    return 0
}

# 汇总结果表
print_summary() {
    echo ""
    echo "============================================================================"
    echo -e "${GREEN}多卡量化验收测试结果汇总${NC}"
    echo "============================================================================"
    printf "%-8s %-32s %-10s %-10s %-10s %-10s %-10s %-10s\n" \
        "场景" "模型" "1卡(s)" "4卡(s)" "8卡(s)" "4卡加速比" "8卡加速比" "结论"
    echo "----------------------------------------------------------------------------"

    local all_pass=true

    for def in "${SCENARIO_DEFS[@]}"; do
        IFS='|' read -r sid desc model_type model_var script_name config_name dataset expect4 expect8 expect_loss <<< "$def"

        local t1 t4 t8
        t1=$(results_get "t_${sid}_single")
        t4=$(results_get "t_${sid}_multi4")
        t8=$(results_get "t_${sid}_multi8")
        local s1 s4 s8
        s1=$(results_get "s_${sid}_single")
        s4=$(results_get "s_${sid}_multi4")
        s8=$(results_get "s_${sid}_multi8")
        [ -z "$s1" ] && s1="PASS"
        [ -z "$s4" ] && s4="PASS"
        [ -z "$s8" ] && s8="PASS"

        # 计算加速比
        local ratio4="N/A" ratio8="N/A" verdict=""

        # 判断是否有失败
        if [ "$s1" = "FAIL" ] || [ "$s4" = "FAIL" ] || [ "$s8" = "FAIL" ]; then
            verdict="${RED}FAIL${NC}"
            all_pass=false
        else
            if [ -n "$t1" ] && [ -n "$t4" ] && [ "$t4" != "0" ]; then
                ratio4=$(echo "scale=2; $t1 / $t4" | bc 2>/dev/null || echo "err")
            fi
            if [ -n "$t1" ] && [ -n "$t8" ] && [ "$t8" != "0" ]; then
                ratio8=$(echo "scale=2; $t1 / $t8" | bc 2>/dev/null || echo "err")
            fi

            # 判断是否达标
            local ok4=true ok8=true
            if [ -n "$t4" ] && [ "$ratio4" != "N/A" ] && [ "$ratio4" != "err" ]; then
                ok4=$(echo "$ratio4 >= $expect4" | bc 2>/dev/null || echo "1")
                [ "$ok4" = "0" ] && ok4=false || ok4=true
            fi
            if [ -n "$t8" ] && [ "$ratio8" != "N/A" ] && [ "$ratio8" != "err" ]; then
                ok8=$(echo "$ratio8 >= $expect8" | bc 2>/dev/null || echo "1")
                [ "$ok8" = "0" ] && ok8=false || ok8=true
            fi

            if [ -z "$t1" ]; then
                verdict="${YELLOW}NO_BASELINE${NC}"
            elif [ -z "$t4" ] && [ -z "$t8" ]; then
                verdict="${YELLOW}INCOMPLETE${NC}"
            elif $ok4 && $ok8; then
                verdict="${GREEN}PASS${NC}"
            else
                verdict="${RED}FAIL${NC}"
                all_pass=false
            fi
        fi

        local t1_disp="${t1:-"-"}"
        local t4_disp="${t4:-"-"}"
        local t8_disp="${t8:-"-"}"

        printf "%-8s %-32s %-10s %-10s %-10s %-10s %-10s %-10b\n" \
            "场景$sid" "$desc" "$t1_disp" "$t4_disp" "$t8_disp" "$ratio4" "$ratio8" "$verdict"
    done

    echo "============================================================================"
    echo ""

    # 精度对比
    if [ "$RUN_ACCURACY" = "true" ]; then
        echo ""
        echo "============================================================================"
        echo -e "${BLUE}精度对比结果${NC}"
        echo "============================================================================"
        for def in "${SCENARIO_DEFS[@]}"; do
            IFS='|' read -r sid desc model_type model_var script_name config_name dataset expect4 expect8 expect_loss <<< "$def"
            if [ "$expect_loss" = "N/A" ]; then
                echo "  场景${sid}: ${desc} — 无需精度对比"
                continue
            fi
            local model_path="${!model_var:-}"
            if [ -z "$model_path" ]; then
                echo "  场景${sid}: 跳过（${model_var} 未设置）"
                continue
            fi
            local quant_path="${SAVE_BASE}/scenario${sid}/1card"
            if [ ! -d "$quant_path" ]; then
                echo "  场景${sid}: 跳过（量化结果不存在: $quant_path）"
                continue
            fi
            echo ""
            echo "  场景${sid}: ${desc}"
            echo "    原始模型: ${model_path}"
            echo "    量化模型: ${quant_path}"
            echo "    数据集:   ${PROJECT_DIR}/lab_calib/${dataset}"
            echo "    命令:"
            echo "      mstool compare \\"
            echo "        --base_model ${model_path} \\"
            echo "        --quant_model ${quant_path} \\"
            echo "        --dataset ${PROJECT_DIR}/lab_calib/${dataset} \\"
            echo "        --metrics accuracy"
            echo ""
        done
        echo "============================================================================"
    fi

    if ! $all_pass; then
        return 1
    fi
    return 0
}

# 打印场景列表
print_scenarios() {
    echo "可用的验收场景:"
    echo "----------------------------------------------------------------------------"
    for def in "${SCENARIO_DEFS[@]}"; do
        IFS='|' read -r sid desc model_type model_var script_name config_name dataset expect4 expect8 expect_loss <<< "$def"
        echo "  ${sid}: ${desc}"
        echo "        期望加速比: 4卡>=${expect4}x, 8卡>=${expect8}x"
        echo "        精度要求: ${expect_loss}"
    done
    echo "----------------------------------------------------------------------------"
}

# ============================================================================
# 参数解析
# ============================================================================

usage() {
    echo "用法: $0 <选项>"
    echo ""
    echo "选项:"
    echo "  --run           执行全量测试（1卡+4卡+8卡，默认所有场景）"
    echo "  --single        只跑 1卡 基线"
    echo "  --multi4        只跑 4卡"
    echo "  --multi8        只跑 8卡"
    echo "  --scenario <N>  只跑指定场景 (1/2/3/4/6)"
    echo "  --accuracy      执行完成后输出精度对比命令（不自动执行，需手动运行 mstool）"
    echo "  --list          列出所有场景"
    echo "  --help          显示帮助"
    echo ""
    echo "示例:"
    echo "  $0 --run                         # 全量（1卡+4卡+8卡）"
    echo "  $0 --run --single                # 只跑1卡基线"
    echo "  $0 --run --scenario 1            # 只跑场景1"
    echo "  $0 --run --scenario 1 --multi8   # 只跑场景1的8卡"
    echo "  $0 --run --accuracy              # 跑完后输出精度对比命令"
    exit 0
}

# 无参数时显示帮助
if [ $# -eq 0 ]; then
    usage
fi

while [[ $# -gt 0 ]]; do
    case $1 in
        --run)       RUN_SINGLE=true; RUN_MULTI4=true; RUN_MULTI8=true ;;
        --single)    RUN_MULTI4=false; RUN_MULTI8=false ;;
        --multi4)    RUN_SINGLE=false; RUN_MULTI8=false ;;
        --multi8)    RUN_SINGLE=false; RUN_MULTI4=false ;;
        --scenario)  FILTER_SCENARIO="$2"; shift ;;
        --accuracy)  RUN_ACCURACY=true ;;
        --list)      print_scenarios; exit 0 ;;
        --help|-h)   usage ;;
        *) error "未知参数: $1"; usage ;;
    esac
    shift
done

# ============================================================================
# 主流程
# ============================================================================

echo ""
echo "============================================================================"
echo -e "${BLUE}msmodelslim 多卡量化验收测试${NC}"
echo "============================================================================"
echo "输出目录:   ${SAVE_BASE}"
echo "日志目录:   ${LOG_DIR}"
echo "设备配置:   单卡=${DEVICE_SINGLE}, 4卡=${DEVICE_MULTI4}, 8卡=${DEVICE_MULTI8}"
[ -n "$FILTER_SCENARIO" ] && echo "限定场景:   场景${FILTER_SCENARIO}"
echo "============================================================================"
echo ""

# 遍历场景执行
for def in "${SCENARIO_DEFS[@]}"; do
    IFS='|' read -r sid desc model_type model_var script_name config_name dataset expect4 expect8 expect_loss <<< "$def"

    # 如果指定了过滤场景，跳过不匹配的
    [ -n "$FILTER_SCENARIO" ] && [ "$sid" != "$FILTER_SCENARIO" ] && continue

    # 检查模型路径
    if [ -z "${!model_var:-}" ]; then
        warn "场景${sid}: ${desc} — 环境变量 ${model_var} 未设置，跳过"
        echo ""
        continue
    fi

    echo "============================================================================"
    echo -e "${YELLOW}>>> 场景${sid}: ${desc}${NC}"
    echo "============================================================================"

    # 1卡基线
    if $RUN_SINGLE; then
        run_single_pass "$sid" "$desc" "$model_type" "$model_var" "$script_name" "single" "$DEVICE_SINGLE" || true
    fi

    # 4卡
    if $RUN_MULTI4; then
        run_single_pass "$sid" "$desc" "$model_type" "$model_var" "$script_name" "multi4" "$DEVICE_MULTI4" || true
    fi

    # 8卡
    if $RUN_MULTI8; then
        run_single_pass "$sid" "$desc" "$model_type" "$model_var" "$script_name" "multi8" "$DEVICE_MULTI8" || true
    fi
done

# 输出汇总
print_summary
exit $?