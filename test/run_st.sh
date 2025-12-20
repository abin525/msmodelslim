#!/bin/bash
set -euo pipefail

# 用途：一键执行测试用例（纯功能版）
# 功能：仅保留核心流程（依赖检查+前置安装+调用Python执行），取消所有日志解析
# 使用：./run_st.sh [Python脚本参数] 例如：./run_st.sh -d ./cases -m module1

# 颜色定义（仅保留关键提示，减少字符串处理）
RED='\033[0;31m'    # 错误
GREEN='\033[0;32m'  # 成功
YELLOW='\033[1;33m' # 提示
NC='\033[0m'        # 重置

# -------------------------- 基础配置（仅保留核心路径） --------------------------
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
DEFAULT_PY_SCRIPT="${SCRIPT_DIR}/run_st.py"  # 核心Python执行脚本
DEFAULT_INSTALL_SCRIPT="${SCRIPT_DIR}/../install.sh"  # 前置安装脚本

# ====================== 资源路径环境变量（未设置则报错，无默认值） ======================
# 1. 模型资源路径：必须提前设置环境变量，未检测到则报错
if [ -z "${MODEL_RESOURCE_PATH:-}" ]; then  # 检查变量是否为空（-z 表示空字符串）
    echo -e "\n${RED}[ERROR] 环境变量「MODEL_RESOURCE_PATH」未定义！${NC}"
    echo -e "${YELLOW}  请先手动设置模型资源路径，示例：${NC}"
    echo -e "    export MODEL_RESOURCE_PATH=/your/real/models/path （替换为实际模型路径）"
    exit 1  # 终止脚本，避免后续流程出错
fi
export MODEL_RESOURCE_PATH  # 确认变量已存在，导出给子进程使用

# 2. 输出结果路径：必须提前设置环境变量，未检测到则报错
if [ -z "${OUTPUT_RESOURCE_PATH:-}" ]; then
    echo -e "\n${RED}[ERROR] 环境变量「OUTPUT_RESOURCE_PATH」未定义！${NC}"
    echo -e "${YELLOW}  请先手动设置输出结果路径，示例：${NC}"
    echo -e "    export OUTPUT_RESOURCE_PATH=/your/real/output/path （替换为实际输出路径）"
    exit 1
fi
export OUTPUT_RESOURCE_PATH
# ==========================================================================================




# -------------------------- 核心工具函数（仅保留必要检查） --------------------------
# 检查命令是否存在（保证执行环境）
check_command() {
    local cmd="$1"
    local desc="$2"
    if ! command -v "$cmd" &> /dev/null; then
        echo -e "\n${RED}[ERROR] 缺少必要工具「${desc}」（命令：${cmd}），请先安装${NC}"
        exit 1
    fi
}

# 检查文件是否存在（保证核心脚本可用）
check_file_exists() {
    local file="$1"
    local desc="$2"
    if [ ! -f "$file" ]; then
        echo -e "\n${RED}[ERROR] 未找到${desc}：${file}${NC}"
        exit 1
    fi
}


# -------------------------- 步骤1：依赖检查（仅保留核心工具） --------------------------
echo -e "${YELLOW}\n[1/3] 检查核心执行工具...${NC}"
check_command "bash" "Bash解释器"       # 保证Shell正常运行
check_command "python3" "Python 3"      # 保证Python脚本能执行
check_command "chmod" "权限设置"        # 保证install.sh可执行
echo -e "${GREEN}[OK] 所有核心工具就绪${NC}"


# -------------------------- 步骤2：前置安装（保留原逻辑，避免依赖缺失） --------------------------
echo -e "\n${YELLOW}[2/3] 执行前置依赖安装...${NC}"
if [ -f "$DEFAULT_INSTALL_SCRIPT" ]; then
    echo -e "${YELLOW}  发现安装脚本：${DEFAULT_INSTALL_SCRIPT}${NC}"
    
    # 保存原目录（避免安装后路径混乱）
    CUR_DIR=$(pwd)
    # 切换到install.sh所在目录（保证安装路径正确）
    INSTALL_DIR=$(dirname "$DEFAULT_INSTALL_SCRIPT")
    echo -e "${YELLOW}  切换到安装目录：${INSTALL_DIR}${NC}"
    cd "$INSTALL_DIR" || {
        echo -e "${RED}[ERROR] 无法切换到安装目录：${INSTALL_DIR}${NC}"
        cd "$CUR_DIR" || exit 1
        exit 1
    }

    # 给安装脚本加执行权限（避免权限不足）
    if [ ! -x "install.sh" ]; then
        echo -e "${YELLOW}  自动添加执行权限：chmod +x install.sh${NC}"
        chmod +x "install.sh" || {
            echo -e "${RED}[ERROR] 无法给install.sh加权限，请手动执行：bash ${DEFAULT_INSTALL_SCRIPT}${NC}"
            cd "$CUR_DIR" || exit 1
            exit 1
        }
    fi

    # 执行安装（核心依赖必须装）
    echo -e "${YELLOW}  正在安装依赖...${NC}"
    bash "install.sh" || {
        echo -e "${RED}[ERROR] 前置依赖安装失败，无法执行用例${NC}"
        cd "$CUR_DIR" || exit 1
        exit 1
    }

    # 切回原目录（不影响用户后续操作）
    echo -e "${YELLOW}  切换回原目录：${CUR_DIR}${NC}"
    cd "$CUR_DIR" || {
        echo -e "${RED}[ERROR] 无法切换回原目录：${CUR_DIR}${NC}"
        exit 1
    }
    echo -e "${GREEN}[OK] 前置依赖安装完成${NC}"
else
    echo -e "${YELLOW}  未找到install.sh，跳过前置安装（若执行失败请手动安装依赖）${NC}"
fi


# -------------------------- 步骤3：执行测试用例（核心功能，取消所有日志处理） --------------------------
echo -e "\n${YELLOW}[3/3] 开始执行测试用例...${NC}"
# 检查Python核心脚本是否存在
check_file_exists "$DEFAULT_PY_SCRIPT" "Python测试执行脚本"
# 打印执行命令（方便用户排查参数问题）
echo -e "${YELLOW}  执行命令：python3 ${DEFAULT_PY_SCRIPT} $*${NC}\n"

# 直接调用Python脚本执行用例（不处理日志，仅传递参数+保留退出码）
python3 "$DEFAULT_PY_SCRIPT" "$@"
PY_EXIT_CODE=$?  # 保存Python执行结果（0=成功，1=失败）


# -------------------------- 最终结果提示（仅保留核心状态） --------------------------
echo -e "\n${YELLOW}================ 测试执行完成 ================${NC}"
if [ "$PY_EXIT_CODE" -eq 0 ]; then
    echo -e "${GREEN}[SUCCESS] 所有用例执行通过！${NC}"
else
    echo -e "${RED}[FAIL] 部分用例执行失败（具体请查看Python脚本控制台输出）${NC}"
fi
echo -e "${YELLOW}执行结果码：${PY_EXIT_CODE}（0=成功，1=失败）${NC}"

# 传递退出码（方便外部脚本判断结果）
exit "$PY_EXIT_CODE"