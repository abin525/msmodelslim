#!/bin/bash
set -euo pipefail

# 用途：一键执行测试用例（日志合并版）
# 功能：前置安装+依赖检查+失败用例解析+日志定位
# 使用：./run_st.sh [Python脚本参数] 例如：./run_st.sh -d ./cases -m module1


# -------------------------- 基础配置 --------------------------
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
DEFAULT_PY_SCRIPT="${SCRIPT_DIR}/run_st.py"
DEFAULT_INSTALL_SCRIPT="${SCRIPT_DIR}/../install.sh"
ERROR_STACK_LINES=15
RED='\033[0;31m'    # 错误/失败
GREEN='\033[0;32m'  # 成功
YELLOW='\033[1;33m' # 提示
CYAN='\033[0;36m'   # 路径/行号
NC='\033[0m'        # 重置


# -------------------------- 工具函数 --------------------------
check_command() {
    local cmd="$1"
    local desc="$2"
    if ! command -v "$cmd" &> /dev/null; then
        echo -e "\n${RED}[ERROR] 缺少工具「${desc}」（命令：${cmd}），请先安装${NC}"
        exit 1
    fi
}

check_file_exists() {
    local file="$1"
    local desc="$2"
    if [ ! -f "$file" ]; then
        echo -e "\n${RED}[ERROR] 未找到${desc}：${CYAN}${file}${NC}"
        exit 1
    fi
}

# 修复1：提取失败用例（修正sed正则、grep固定匹配、行号计算）
extract_failed_cases() {
    local task_log="$1"
    # 1. sed启用扩展正则（-r），匹配Python输出的「状态：失败/超时/异常」
    sed -rn '/=== 用例执行详情 ===/,/=== 执行结果 ===/{
        /状态：(失败|超时|异常)/{  # ERE支持未转义的()和|，匹配Python结构化状态
            H;x;
            s/.*模块名：([^ ]*).*用例名：([^ ]*).*/\1 \2/p;  # 提取模块名和用例名
            x;
        }
    }' "$task_log" | while read -r module case_name; do
        if [ -z "$module" ] || [ -z "$case_name" ]; then
            continue
        fi
        # 2. grep添加-F（固定字符串匹配），避免用例名含括号导致语法错误
        start_line=$(grep -Fn "用例名：${case_name}" "$task_log" | head -1 | cut -d: -f1)
        # 3. 查找用例块起始行（=== 用例执行详情 ===）
        start_line=$(sed -n "1,${start_line}p" "$task_log" | grep -Fn "=== 用例执行详情 ===" | tail -1 | cut -d: -f1)
        echo "${module} ${case_name} ${start_line}"
    done
}


# -------------------------- 步骤1：依赖检查 --------------------------
echo -e "${YELLOW}\n[1/5] 检查必要工具...${NC}"
check_command "bash" "Bash解释器"
check_command "python3" "Python 3"
check_command "grep" "日志筛选"
check_command "sed" "日志解析"
check_command "tail" "报错栈截取"
check_command "wc" "行号计算"
echo -e "${GREEN}[OK] 所有工具就绪${NC}"


# -------------------------- 步骤2：前置安装 --------------------------
echo -e "\n${YELLOW}[2/5] 执行前置安装...${NC}"
if [ -f "$DEFAULT_INSTALL_SCRIPT" ]; then
    echo -e "${YELLOW}  发现安装脚本：${CYAN}${DEFAULT_INSTALL_SCRIPT}${NC}"
    CUR_DIR=$(pwd)
    INSTALL_DIR=$(dirname "$DEFAULT_INSTALL_SCRIPT")
    echo -e "${YELLOW}  切换到安装脚本目录：${CYAN}${INSTALL_DIR}${NC}"
    cd "$INSTALL_DIR" || {
        echo -e "${RED}[ERROR] 无法切换到目录：${INSTALL_DIR}${NC}"
        cd "$CUR_DIR" || exit 1
        exit 1
    }

    if [ ! -x "install.sh" ]; then
        echo -e "${YELLOW}  自动添加执行权限（chmod +x install.sh）${NC}"
        chmod +x "install.sh" || {
            echo -e "${RED}[ERROR] 无法添加权限，请手动切换到${INSTALL_DIR}执行：bash install.sh${NC}"
            cd "$CUR_DIR" || exit 1
            exit 1
        }
    }

    echo -e "${YELLOW}  正在安装...${NC}"
    bash "install.sh" || {
        echo -e "${RED}[ERROR] 前置安装失败${NC}"
        cd "$CUR_DIR" || exit 1
        exit 1
    }

    echo -e "${YELLOW}  切换回原目录：${CYAN}${CUR_DIR}${NC}"
    cd "$CUR_DIR" || {
        echo -e "${RED}[ERROR] 无法切换回原目录：${CUR_DIR}${NC}"
        exit 1
    }
    echo -e "${GREEN}[OK] 安装完成${NC}"
else
    echo -e "${YELLOW}  未找到安装脚本，跳过${NC}"
fi


# -------------------------- 步骤3：检查Python脚本 --------------------------
echo -e "\n${YELLOW}[3/5] 检查核心脚本...${NC}"
check_file_exists "$DEFAULT_PY_SCRIPT" "Python测试脚本（run_st.py）"
echo -e "${GREEN}[OK] 核心脚本就绪：${CYAN}${DEFAULT_PY_SCRIPT}${NC}"


# -------------------------- 步骤4：执行测试（修复日志提取） --------------------------
echo -e "\n${YELLOW}[4/5] 开始执行测试用例...${NC}"
echo -e "${YELLOW}  执行命令：python3 ${DEFAULT_PY_SCRIPT} $*${NC}\n"

# 提取Python输出的「单次任务总日志：xxx.log」（支持相对/绝对路径）
TASK_LOG=$(python3 "$DEFAULT_PY_SCRIPT" "$@" | grep -oP '单次任务总日志：\K.*?(?=（|$))' | tail -1)
PY_EXIT_CODE=$?

# 验证日志文件（转为绝对路径，避免相对路径问题）
if [ -z "$TASK_LOG" ] || [ ! -f "$TASK_LOG" ]; then
    echo -e "${RED}[WARNING] 未找到单次任务总日志，可能执行异常${NC}"
    exit "$PY_EXIT_CODE"
fi
TASK_LOG_ABS=$(realpath "$TASK_LOG")
echo -e "\n${YELLOW}  单次任务总日志：${CYAN}${TASK_LOG_ABS}${NC}"


# -------------------------- 步骤5：失败用例解析（修复行号计算） --------------------------
echo -e "\n${YELLOW}[5/5] 解析测试结果...${NC}"
FAILED_CASES=$(extract_failed_cases "$TASK_LOG_ABS")
FAILED_COUNT=$(echo "$FAILED_CASES" | wc -l | tr -d ' ')

if [ "$FAILED_COUNT" -gt 0 ]; then
    echo -e "${RED}[FAIL] 共 ${FAILED_COUNT} 个用例失败，详情如下：${NC}"
    echo "$FAILED_CASES" | while read -r module case_name start_line; do
        # 修复2：计算用例块结束行（下一个「=== 用例分隔线 ===」或日志末尾）
        end_line=$(sed -n "${start_line},$p" "$TASK_LOG_ABS" | grep -Fn "=== 用例分隔线 ===" | head -1 | cut -d: -f1)
        if [ -z "$end_line" ]; then
            end_line=$(wc -l < "$TASK_LOG_ABS")  # 无分隔线则取日志最后一行
        else
            end_line=$((start_line + end_line - 2))  # 调整到分隔线前一行
        fi

        # 输出失败用例详情
        echo -e "\n${RED}  🔴 失败用例：${CYAN}${module}/${case_name}${NC}"
        echo -e "${RED}     日志定位：起始行${CYAN}${start_line} ~ 结束行${CYAN}${end_line}${NC}"
        echo -e "${RED}     查看完整日志：sed -n '${start_line},${end_line}p' ${TASK_LOG_ABS}${NC}"
        echo -e "${RED}     报错栈（最后${ERROR_STACK_LINES}行）：${NC}"
        sed -n "${start_line},${end_line}p" "$TASK_LOG_ABS" | tail -n "$ERROR_STACK_LINES" | sed 's/^/     /'
        echo -e "${RED}     ------------------------------${NC}"
    done
else
    echo -e "${GREEN}[SUCCESS] 无失败用例，所有用例通过！${NC}"
fi

# 最终状态提示
echo -e "\n${YELLOW}  测试执行完成！${NC}"
echo -e "${YELLOW}  核心日志文件：${NC}"
echo -e "    - 单次任务总日志（所有用例）：${CYAN}${TASK_LOG_ABS}${NC}"
echo -e "    - 全局流程日志（执行进度）：${CYAN}${SCRIPT_DIR}/test_execution.log${NC}"
echo -e "${YELLOW}  外部状态接口：退出码 = ${PY_EXIT_CODE}（0=成功，1=失败）${NC}"

exit "$PY_EXIT_CODE"