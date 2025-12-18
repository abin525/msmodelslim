#!/bin/bash
set -euo pipefail

# 用途：一键执行测试用例（日志合并版）
# 功能：前置安装+依赖检查+失败用例解析+日志定位
# 使用：./run_st.sh [Python脚本参数] 例如：./run_st.sh -d ./cases -m module1


# -------------------------- 基础配置 --------------------------
# 脚本自身目录（实现相对路径适配，任意目录可执行）
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
# 默认核心文件路径（基于脚本目录的相对路径）
DEFAULT_PY_SCRIPT="${SCRIPT_DIR}/run_st.py"
DEFAULT_INSTALL_SCRIPT="${SCRIPT_DIR}/../install.sh"  # install.sh在上一层目录
# 失败日志截取配置（显示最后N行报错栈）
ERROR_STACK_LINES=15
# 颜色定义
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

# 从总日志中提取失败用例信息（返回：用例名 模块名 日志起始行号）
extract_failed_cases() {
    local task_log="$1"
    # 匹配用例块中的“状态：失败/超时/异常”，提取用例名、模块名、起始行号
    sed -n '/=== 用例执行详情 ===/,/=== 执行结果 ===/{
        /状态：(失败|超时|异常)/{
            H;x;
            s/.*模块名：\([^ ]*\).*用例名：\([^ ]*\).*/\1 \2/p;
            x;
        }
    }' "$task_log" | while read -r module case_name; do
        # 查找该用例块的起始行号
        start_line=$(grep -n "用例名：${case_name}" "$task_log" | head -1 | cut -d: -f1)
        # 向上查找“=== 用例执行详情 ===”的行号（确保是用例块起始）
        start_line=$(sed -n "1,${start_line}p" "$task_log" | grep -n "=== 用例执行详情 ===" | tail -1 | cut -d: -f1)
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


# -------------------------- 步骤2：前置安装（关键修改：目录切换） --------------------------
echo -e "\n${YELLOW}[2/5] 执行前置安装...${NC}"
if [ -f "$DEFAULT_INSTALL_SCRIPT" ]; then
    echo -e "${YELLOW}  发现安装脚本：${CYAN}${DEFAULT_INSTALL_SCRIPT}${NC}"
    
    # 1. 保存当前工作目录（执行完install后需切回）
    CUR_DIR=$(pwd)
    # 2. 获取install.sh所在目录（即SCRIPT_DIR的上一层）
    INSTALL_DIR=$(dirname "$DEFAULT_INSTALL_SCRIPT")
    echo -e "${YELLOW}  切换到安装脚本目录：${CYAN}${INSTALL_DIR}${NC}"
    cd "$INSTALL_DIR" || {
        echo -e "${RED}[ERROR] 无法切换到目录：${INSTALL_DIR}${NC}"
        exit 1
    }

    # 赋予执行权限（此时路径已切换，用相对路径即可）
    if [ ! -x "install.sh" ]; then
        echo -e "${YELLOW}  自动添加执行权限（chmod +x install.sh）${NC}"
        chmod +x "install.sh" || {
            echo -e "${RED}[ERROR] 无法添加权限，请手动切换到${INSTALL_DIR}执行：bash install.sh${NC}"
            # 切换回原目录再退出，避免影响用户当前环境
            cd "$CUR_DIR" || exit 1
            exit 1
        }
    fi

    # 执行安装（相对路径执行）
    echo -e "${YELLOW}  正在安装...${NC}"
    bash "install.sh" || {
        echo -e "${RED}[ERROR] 前置安装失败${NC}"
        # 切换回原目录再退出
        cd "$CUR_DIR" || exit 1
        exit 1
    }

    # 3. 切回原工作目录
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


# -------------------------- 步骤4：执行测试 --------------------------
echo -e "\n${YELLOW}[4/5] 开始执行测试用例...${NC}"
echo -e "${YELLOW}  执行命令：python3 ${DEFAULT_PY_SCRIPT} $*${NC}\n"

# 执行Python脚本，捕获退出码和总日志文件名
# （通过Python脚本的stdout提取总日志名，匹配“单次任务总日志：xxx.log”）
TASK_LOG=$(python3 "$DEFAULT_PY_SCRIPT" "$@" | grep -oP '单次任务总日志：\K.*?(?=（|$))' | tail -1)
PY_EXIT_CODE=$?

# 验证总日志是否存在
if [ -z "$TASK_LOG" ] || [ ! -f "$TASK_LOG" ]; then
    echo -e "${RED}[WARNING] 未找到单次任务总日志，可能执行异常${NC}"
    exit "$PY_EXIT_CODE"
fi
TASK_LOG_ABS=$(realpath "$TASK_LOG")
echo -e "\n${YELLOW}  单次任务总日志：${CYAN}${TASK_LOG_ABS}${NC}"


# -------------------------- 步骤5：失败用例解析与打屏 --------------------------
echo -e "\n${YELLOW}[5/5] 解析测试结果...${NC}"

# 提取失败用例（模块名 用例名 日志起始行号）
FAILED_CASES=$(extract_failed_cases "$TASK_LOG_ABS")
FAILED_COUNT=$(echo "$FAILED_CASES" | wc -l | tr -d ' ')

if [ "$FAILED_COUNT" -gt 0 ]; then
    echo -e "${RED}[FAIL] 共 ${FAILED_COUNT} 个用例失败，详情如下：${NC}"
    echo "$FAILED_CASES" | while read -r module case_name start_line; do
        if [ -z "$module" ] || [ -z "$case_name" ]; then
            continue
        fi
        # 计算用例块结束行号（下一个“=== 用例分隔线 ===”的前一行）
        end_line=$(sed -n "${start_line},$p" "$TASK_LOG_ABS" | grep -n "=== 用例分隔线 ===" | head -1 | cut -d: -f1)
        end_line=$((start_line + end_line - 2)) # 调整为分隔线前一行

        # 打屏失败用例基本信息
        echo -e "\n${RED}  🔴 失败用例：${CYAN}${module}/${case_name}${NC}"
        echo -e "${RED}     日志定位：起始行${CYAN}${start_line} ~ 结束行${CYAN}${end_line}${NC}"
        echo -e "${RED}     完整日志：sed -n '${start_line},${end_line}p' ${TASK_LOG_ABS}${NC}"
        echo -e "${RED}     报错栈（最后${ERROR_STACK_LINES}行）：${NC}"

        # 提取用例块的最后N行（报错栈）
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