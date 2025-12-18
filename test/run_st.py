#!/usr/bin/env python3
"""
用例执行脚本（日志合并版）
单次任务所有用例日志合并到一个总文件，失败不中断，支持快速定位
"""

import os
import sys
import subprocess
import argparse
import time
from pathlib import Path
from typing import List, Dict, Tuple
import logging

# -------------------------- 全局配置（仅保留必要项） --------------------------
# 全局流程日志（记录执行进度，如“发现用例”“开始执行”，与任务总日志分离）
GLOBAL_LOG_FILE = "test_execution.log"
# 用例日志块分隔符（用于区分不同用例，便于后续解析）
CASE_SEPARATOR = "\n" + "=" * 80 + "\n"

# -------------------------- 全局流程日志初始化（仅初始化进度日志） --------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(GLOBAL_LOG_FILE, encoding='utf-8', mode='a')  # 追加模式，保留历史
    ]
)
logger = logging.getLogger(__name__)


class TestCaseExecutor:
    """用例执行器（日志合并版）—— 日志路径绑定到base-dir"""

    def __init__(self, base_dir: str = ".", timeout: int = 300):
        self.base_dir = Path(base_dir).resolve()  # 确保base-dir是绝对路径
        self.timeout = timeout
        self.results = []  # 存储用例执行结果（含日志行号，用于定位）
        # 核心修复：任务总日志路径绑定到base-dir（绝对路径，避免混乱）
        self.task_log_file = self.base_dir / f"test_task_{time.strftime('%Y%m%d_%H%M%S')}.log"
        self._init_task_log()  # 初始化任务总日志（仅在类内执行，避免全局冗余）

    def _init_task_log(self):
        """初始化单次任务总日志（写入任务基础信息，确保日志在base-dir下）"""
        try:
            with open(self.task_log_file, 'w', encoding='utf-8') as f:
                f.write(f"=== 测试任务开始 ===\n")
                f.write(f"任务启动时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"执行脚本路径：{Path(__file__).resolve()}\n")
                f.write(f"当前工作目录：{os.getcwd()}\n")
                f.write(f"用例基础目录：{self.base_dir}\n")
                f.write(f"总日志文件：{self.task_log_file}\n")
                f.write(CASE_SEPARATOR)
            # 日志提示：显示相对于cwd的路径（友好且避免路径类型混合）
            logger.info(f"单次任务总日志已创建：{self.task_log_file.relative_to(Path.cwd())}")
        except Exception as e:
            logger.error(f"初始化任务总日志失败：{str(e)}", exc_info=True)
            raise  # 日志初始化失败需终止任务

    # -------------------------- 新增：递归设置base-dir权限为750 --------------------------
    def set_base_dir_permissions(self, mode: str = "750"):
        """
        对base-dir目录递归执行chmod，确保用例文件和子目录权限统一
        mode: 权限模式（默认750：所有者rwx，组用户r-x，其他用户---）
        """
        logger.info(f"开始对用例基础目录递归设置权限：{self.base_dir} -> 权限模式 {mode}")
        try:
            # 执行chmod -R（递归）命令，使用shell=True确保路径含空格时正常处理
            result = subprocess.run(
                ["chmod", "-R", mode, str(self.base_dir)],
                capture_output=True,
                text=True,
                encoding='utf-8',
                check=True  # 若命令返回非0码，直接触发CalledProcessError
            )
            # 记录权限设置结果到总日志
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(f"=== 目录权限设置结果 ===\n")
                f.write(f"目标目录：{self.base_dir}\n")
                f.write(f"权限模式：{mode}\n")
                f.write(f"执行命令：chmod -R {mode} {self.base_dir}\n")
                f.write(f"执行结果：成功（无错误输出）\n")
                f.write(CASE_SEPARATOR)
            logger.info(f"用例基础目录权限设置完成：{self.base_dir} -> 权限模式 {mode}")
        except subprocess.CalledProcessError as e:
            err_msg = f"权限设置命令执行失败（返回码：{e.returncode}），错误信息：{e.stderr.strip()}"
            logger.error(err_msg, exc_info=True)
            # 权限设置失败不强制终止（可能部分文件无权限修改），但需写入日志提醒
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(f"=== 目录权限设置结果 ===\n")
                f.write(f"目标目录：{self.base_dir}\n")
                f.write(f"权限模式：{mode}\n")
                f.write(f"执行命令：chmod -R {mode} {self.base_dir}\n")
                f.write(f"执行结果：失败\n")
                f.write(f"错误详情：{err_msg}\n")
                f.write(CASE_SEPARATOR)
        except Exception as e:
            err_msg = f"权限设置过程异常：{str(e)}"
            logger.error(err_msg, exc_info=True)
            # 同样写入日志提醒
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(f"=== 目录权限设置结果 ===\n")
                f.write(f"目标目录：{self.base_dir}\n")
                f.write(f"权限模式：{mode}\n")
                f.write(f"执行结果：异常\n")
                f.write(f"异常详情：{err_msg}\n")
                f.write(CASE_SEPARATOR)

    def discover_test_cases(self, pattern: str = "**/*.sh") -> List[Path]:
        """发现测试用例（修复Shell敏感符号问题）"""
        test_cases = []
        try:
            for test_file in self.base_dir.glob(pattern):
                if test_file.is_file():
                    # 权限已通过set_base_dir_permissions统一设置，此处仍保留检查（防特殊情况）
                    if os.access(test_file, os.X_OK):
                        test_cases.append(test_file)
                    else:
                        rel_path = test_file.relative_to(self.base_dir)
                        logger.warning(f"跳过无执行权限：{rel_path} - 已尝试自动设置权限，可能需手动检查")

            # 按目录+文件名排序，确保执行顺序一致
            test_cases.sort(key=lambda x: (x.parent.name, x.name))
            logger.info(f"共发现 {len(test_cases)} 个可执行用例")

            # 写入总日志（替换为self.task_log_file）
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(f"发现用例统计：\n")
                f.write(f"  用例基础目录：{self.base_dir}\n")
                f.write(f"  匹配模式：{pattern}\n")
                f.write(f"  可执行用例数：{len(test_cases)}\n")
                for idx, case in enumerate(test_cases, 1):
                    f.write(f"    {idx:2d}. {case.relative_to(self.base_dir)}\n")
                f.write(CASE_SEPARATOR)

            return test_cases
        except Exception as e:
            logger.error(f"发现用例失败：{str(e)}", exc_info=True)
            return []

    def execute_single_case(self, test_case: Path, case_idx: int) -> Tuple[bool, str, float, int]:
        """
        执行单个用例（日志追加到总文件，记录起始行号）
        Returns: (执行成功, 完整输出, 耗时, 日志起始行号)
        """
        # 记录当前总日志的起始行号（使用类属性self.task_log_file）
        with open(self.task_log_file, 'r', encoding='utf-8') as f:
            log_start_line = sum(1 for _ in f)

        case_name = test_case.name
        module_name = test_case.parent.name
        # 优化：移除[]符号，避免Shell解析问题
        logger.info(f"执行进度 {case_idx}：开始执行 {module_name}/{case_name}")

        start_time = time.time()
        start_time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))
        full_output = []

        try:
            # 执行用例
            result = subprocess.run(
                [str(test_case)],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=test_case.parent,
                encoding='utf-8'
            )
            exec_time = time.time() - start_time
            end_time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())

            # 构建用例完整输出（含执行信息）
            full_output = [
                f"=== 用例执行详情 ===",
                f"用例序号：{case_idx}",
                f"模块名：{module_name}",
                f"用例名：{case_name}",
                f"用例路径：{test_case.resolve()}",
                f"执行目录：{test_case.parent.resolve()}",
                f"开始时间：{start_time_str}",
                f"结束时间：{end_time_str}",
                f"耗时：{exec_time:.2f}秒",
                f"超时时间：{self.timeout}秒",
                "",
                f"=== 标准输出（STDOUT） ===",
                result.stdout if result.stdout else "无",
                "",
                f"=== 标准错误（STDERR） ===",
                result.stderr if result.stderr else "无",
                "",
                f"=== 执行结果 ===",
                f"返回码：{result.returncode}",
                f"状态：{'成功' if result.returncode == 0 else '失败'}"
            ]
            full_output_str = "\n".join(full_output)

            # 追加到总日志（替换为self.task_log_file）
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(full_output_str + CASE_SEPARATOR)

            # 判定结果
            if result.returncode == 0:
                logger.info(f"用例执行成功 - 耗时：{exec_time:.2f}秒")
                return True, full_output_str, exec_time, log_start_line
            else:
                logger.error(f"用例执行失败 - 返回码：{result.returncode}")
                return False, full_output_str, exec_time, log_start_line

        except subprocess.TimeoutExpired as e:
            exec_time = time.time() - start_time
            end_time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
            full_output = [
                f"=== 用例执行详情 ===",
                f"用例序号：{case_idx}",
                f"模块名：{module_name}",
                f"用例名：{case_name}",
                f"用例路径：{test_case.resolve()}",
                f"开始时间：{start_time_str}",
                f"结束时间：{end_time_str}",
                f"耗时：{exec_time:.2f}秒",
                "",
                f"=== 执行结果 ===",
                f"状态：超时",
                f"超时详情：超过{self.timeout}秒"
            ]
            full_output_str = "\n".join(full_output)
            # 追加超时日志（替换为self.task_log_file）
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(full_output_str + CASE_SEPARATOR)
            # 优化：移除()符号，避免Shell解析问题
            logger.error(f"用例执行超时 - 超时时间 {self.timeout} 秒")
            return False, full_output_str, exec_time, log_start_line

        except Exception as e:
            exec_time = time.time() - start_time
            end_time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
            full_output = [
                f"=== 用例执行详情 ===",
                f"用例序号：{case_idx}",
                f"模块名：{module_name}",
                f"用例名：{case_name}",
                f"用例路径：{test_case.resolve()}",
                f"开始时间：{start_time_str}",
                f"结束时间：{end_time_str}",
                f"耗时：{exec_time:.2f}秒",
                "",
                f"=== 执行结果 ===",
                f"状态：异常",
                f"异常详情：{str(e)}"
            ]
            full_output_str = "\n".join(full_output)
            # 追加异常日志（替换为self.task_log_file）
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(full_output_str + CASE_SEPARATOR)
            logger.error(f"用例执行异常：{str(e)}", exc_info=True)
            return False, full_output_str, exec_time, log_start_line

    def execute_sequentially(self, test_cases: List[Path]) -> bool:
        """顺序执行用例（失败不中断，记录所有结果）"""
        logger.info(f"\n开始执行 {len(test_cases)} 个用例 - 失败不中断")
        all_passed = True
        self.results = []

        for case_idx, test_case in enumerate(test_cases, 1):
            # 执行单个用例
            success, full_output, exec_time, log_start_line = self.execute_single_case(
                test_case, case_idx
            )

            # 记录结果（日志文件路径使用类属性，已为绝对路径）
            self.results.append({
                "case_idx": case_idx,
                "module": test_case.parent.name,
                "case_name": test_case.name,
                "case_path": test_case.resolve(),
                "success": success,
                "exec_time": exec_time,
                "log_start_line": log_start_line,  # 用例在总日志中的起始行号
                "log_file": self.task_log_file  # 直接使用类属性，无需重复resolve
            })

            # 失败不中断，仅标记最终状态
            if not success:
                all_passed = False

        # 写入任务总结到总日志（替换为self.task_log_file）
        total = len(self.results)
        passed = sum(1 for r in self.results if r["success"])
        failed = total - passed
        total_time = sum(r["exec_time"] for r in self.results)
        with open(self.task_log_file, 'a', encoding='utf-8') as f:
            f.write(f"=== 测试任务总结 ===\n")
            f.write(f"任务结束时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"总用例数：{total} | 通过：{passed} | 失败：{failed}\n")
            f.write(f"总耗时：{total_time:.2f}秒 | 平均耗时：{total_time / total:.2f}秒/用例\n")
            f.write(f"失败用例列表：\n")
            failed_cases = [r for r in self.results if not r["success"]]
            if failed_cases:
                for r in failed_cases:
                    f.write(f"  - {r['module']}/{r['case_name']} - 日志起始行：{r['log_start_line']}\n")
            else:
                f.write(f"  无失败用例\n")
            f.write("=" * 80 + "\n")

        return all_passed

    def execute_in_parallel(self, test_cases: List[Path]) -> bool:
        """并行执行（预留接口，自动切换为顺序执行）"""
        logger.warning("并行执行未实现 - 自动切换为顺序执行")
        return self.execute_sequentially(test_cases)

    def generate_report(self) -> str:
        """生成执行报告（含总日志路径+用例定位行号，避免全局变量）"""
        if not self.results:
            return "\n【报告】无执行结果 - 未发现用例"

        # 基础统计（使用类属性self.task_log_file，已为绝对路径）
        total = len(self.results)
        passed = sum(1 for r in self.results if r["success"])
        failed = total - passed
        total_time = sum(r["exec_time"] for r in self.results)
        # 计算相对路径（绝对路径→绝对路径，无ValueError风险）
        task_log_rel = self.task_log_file.relative_to(Path.cwd())

        # 模块统计
        module_stats = {}
        for r in self.results:
            module = r["module"]
            if module not in module_stats:
                module_stats[module] = {"total": 0, "passed": 0, "failed": 0}
            module_stats[module]["total"] += 1
            if r["success"]:
                module_stats[module]["passed"] += 1
            else:
                module_stats[module]["failed"] += 1

        # 构建报告（彩色标识+定位信息，移除Shell敏感符号）
        report = [
            "\n" + "=" * 100,
            "                      测试用例执行报告（日志合并版）",
            "=" * 100,
            f"任务启动时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"单次任务总日志：\033[96m{task_log_rel}\033[0m - 所有用例日志合并在此文件",
            f"全局流程日志：\033[96m{GLOBAL_LOG_FILE}\033[0m - 记录执行进度",
            "-" * 100,
            f"总用例数：{total:>6} | 通过：\033[92m{passed:>6}\033[0m | 失败：\033[91m{failed:>6}\033[0m",
            f"总耗时：{total_time:.2f}秒 | 平均耗时：{total_time / total:.2f}秒/用例",
            "-" * 100,
            "【模块统计】",
        ]

        # 模块统计
        for module, stats in sorted(module_stats.items()):
            pass_rate = (stats["passed"] / stats["total"]) * 100 if stats["total"] > 0 else 0
            report.append(
                f"  {module:>20}：总{stats['total']:>3} | 通过\033[92m{stats['passed']:>3}\033[0m | "
                f"失败\033[91m{stats['failed']:>3}\033[0m | 通过率{pass_rate:>5.1f}%"
            )

        # 详细结果（先失败后成功，含日志定位）
        failed_cases = [r for r in self.results if not r["success"]]
        passed_cases = [r for r in self.results if r["success"]]

        report.extend([
            "-" * 100,
            "【详细结果】- 状态 | 模块/用例名 | 耗时 | 日志定位",
            f"  日志定位说明：在总日志中执行 sed -n '行号,$p' {task_log_rel} 可查看用例完整日志",
            "-" * 100
        ])

        # 失败用例（标红+行号）
        for r in failed_cases:
            report.append(
                f"\033[91m✗ 失败\033[0m | "
                f"{r['module']}/{r['case_name']:<30} | "
                f"{r['exec_time']:>6.2f}秒 | "
                f"日志起始行：\033[96m{r['log_start_line']}\033[0m"
            )

        # 成功用例（标绿+行号）
        for r in passed_cases:
            report.append(
                f"\033[92m✓ 通过\033[0m | "
                f"{r['module']}/{r['case_name']:<30} | "
                f"{r['exec_time']:>6.2f}秒 | "
                f"日志起始行：\033[96m{r['log_start_line']}\033[0m"
            )

        # 结尾提示
        if failed > 0:
            report.extend([
                "-" * 100,
                f"\033[91m⚠️  提示：{failed}个用例失败，可通过日志行号快速定位 - 总日志：{task_log_rel}\033[0m",
                "=" * 100
            ])
        else:
            report.extend([
                "-" * 100,
                f"\033[92m✅ 所有用例执行成功！总日志：{task_log_rel}\033[0m",
                "=" * 100
            ])

        return "\n".join(report)


def main():
    """主函数（参数解析）"""
    parser = argparse.ArgumentParser(description='测试用例执行脚本（日志合并版）')
    parser.add_argument('--base-dir', '-d', default='./st_pr',
                        help='用例基础目录（默认：./st_pr）')
    parser.add_argument('--pattern', '-p', default='**/*.sh',
                        help='用例匹配模式（默认：**/*.sh）')
    parser.add_argument('--timeout', '-t', type=int, default=300,
                        help='单个用例超时时间（秒，默认：300）')
    parser.add_argument('--parallel', action='store_true',
                        help='启用并行执行（暂未实现，自动切换为顺序）')
    parser.add_argument('--modules', '-m', nargs='+',
                        help='指定执行的模块列表（模块=用例所在目录名）')
    # -------------------------- 新增：权限模式可选参数（默认750） --------------------------
    parser.add_argument('--perm-mode', '-per', default='750',
                        help='base-dir递归权限模式（默认：750，如无需自动设权限可传空值）')
    args = parser.parse_args()

    # 初始化执行器（日志自动绑定到args.base-dir）
    executor = TestCaseExecutor(base_dir=args.base_dir, timeout=args.timeout)

    # -------------------------- 关键调用：执行base-dir权限设置 --------------------------
    if args.perm_mode:  # 若未传空值，则执行权限设置
        executor.set_base_dir_permissions(mode=args.perm_mode)

    # 发现用例（此时权限已生效）
    test_cases = executor.discover_test_cases(pattern=args.pattern)
    if not test_cases:
        logger.error("未发现可执行用例，退出")
        sys.exit(1)

    # 按模块过滤
    if args.modules:
        filtered = [c for c in test_cases if c.parent.name in args.modules]
        if not filtered:
            logger.error(f"指定模块 {args.modules} 无可用用例，退出")
            sys.exit(1)
        test_cases = filtered
        logger.info(f"按模块过滤后剩余 {len(test_cases)} 个用例")

    # 执行用例
    if args.parallel:
        all_passed = executor.execute_in_parallel(test_cases)
    else:
        all_passed = executor.execute_sequentially(test_cases)

    # 生成报告
    print(executor.generate_report())

    # 退出码（0=成功，1=失败）
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()