#!/usr/bin/env python3
"""
用例执行脚本（日志合并版）
修复BrokenPipeError：日志流断开时优雅处理，不中断脚本执行
"""

import os
import sys
import subprocess
import argparse
import time
import signal
from pathlib import Path
from typing import List, Dict, Tuple
import logging
from logging.handlers import MemoryHandler

# -------------------------- 全局配置 --------------------------
GLOBAL_LOG_FILE = "test_execution.log"
CASE_SEPARATOR = "\n" + "=" * 80 + "\n"


# -------------------------- 修复1：自定义StreamHandler（捕获BrokenPipeError） --------------------------
class SafeStreamHandler(logging.StreamHandler):
    """安全的流处理器：捕获BrokenPipeError，避免日志写入管道断开时崩溃"""

    def emit(self, record):
        try:
            # 先格式化日志（避免重复计算）
            msg = self.format(record)
            # 写入流时捕获BrokenPipeError
            self.stream.write(msg + self.terminator)
            self.flush()
        except BrokenPipeError:
            # 管道断开时：关闭流，后续不再向stdout/stderr输出（仅保留文件日志）
            self.stream = open(os.devnull, 'w')
        except Exception:
            # 其他异常按原逻辑处理
            self.handleError(record)


# -------------------------- 修复2：日志初始化（使用安全处理器+内存缓冲） --------------------------
def init_logging():
    """初始化日志系统：防BrokenPipeError，同时保留文件日志"""
    # 全局日志器
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()  # 清空默认处理器

    # 1. 文件处理器（核心：确保日志落地，不受管道影响）
    file_handler = logging.FileHandler(GLOBAL_LOG_FILE, encoding='utf-8', mode='a')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    # 2. 安全流处理器（处理stdout，捕获BrokenPipeError）
    stream_handler = SafeStreamHandler(sys.stdout)
    stream_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    # 内存缓冲：避免频繁写入，降低管道压力
    buffered_stream_handler = MemoryHandler(
        capacity=1024,  # 缓冲1024条日志后再输出
        target=stream_handler,
        flushLevel=logging.ERROR  # 错误日志立即输出
    )
    logger.addHandler(buffered_stream_handler)

    # 修复3：忽略SIGPIPE信号（系统层面避免BrokenPipeError）
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

    return logger


# 初始化日志（替换原直接配置）
logger = init_logging()


class TestCaseExecutor:
    """用例执行器（日志合并版）—— 日志路径绑定到base-dir"""

    def __init__(self, base_dir: str = ".", timeout: int = 300):
        self.base_dir = Path(base_dir).resolve()
        self.timeout = timeout
        self.results = []
        self.task_log_file = self.base_dir / f"test_task_{time.strftime('%Y%m%d_%H%M%S')}.log"
        self._init_task_log()

    def _init_task_log(self):
        """初始化单次任务总日志"""
        try:
            with open(self.task_log_file, 'w', encoding='utf-8') as f:
                f.write(f"=== 测试任务开始 ===\n")
                f.write(f"任务启动时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"执行脚本路径：{Path(__file__).resolve()}\n")
                f.write(f"当前工作目录：{os.getcwd()}\n")
                f.write(f"用例基础目录：{self.base_dir}\n")
                f.write(f"总日志文件：{self.task_log_file}\n")
                f.write(CASE_SEPARATOR)
            logger.info(f"单次任务总日志已创建：{self.task_log_file.relative_to(Path.cwd())}")
        except Exception as e:
            logger.error(f"初始化任务总日志失败：{str(e)}", exc_info=True)
            raise

    def set_base_dir_permissions(self, mode: str = "750"):
        """递归设置base-dir权限为750"""
        logger.info(f"开始对用例基础目录递归设置权限：{self.base_dir} -> 权限模式 {mode}")
        try:
            result = subprocess.run(
                ["chmod", "-R", mode, str(self.base_dir)],
                capture_output=True,
                text=True,
                encoding='utf-8',
                check=True
            )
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
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(f"=== 目录权限设置结果 ===\n")
                f.write(f"目标目录：{self.base_dir}\n")
                f.write(f"权限模式：{mode}\n")
                f.write(f"执行结果：异常\n")
                f.write(f"异常详情：{err_msg}\n")
                f.write(CASE_SEPARATOR)

    def discover_test_cases(self, pattern: str = "**/*.sh") -> List[Path]:
        """发现测试用例"""
        test_cases = []
        try:
            for test_file in self.base_dir.glob(pattern):
                if test_file.is_file():
                    if os.access(test_file, os.X_OK):
                        test_cases.append(test_file)
                    else:
                        rel_path = test_file.relative_to(self.base_dir)
                        logger.warning(f"跳过无执行权限：{rel_path} - 已尝试自动设置权限，可能需手动检查")

            test_cases.sort(key=lambda x: (x.parent.name, x.name))
            logger.info(f"共发现 {len(test_cases)} 个可执行用例")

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
        """执行单个用例"""
        with open(self.task_log_file, 'r', encoding='utf-8') as f:
            log_start_line = sum(1 for _ in f)

        case_name = test_case.name
        module_name = test_case.parent.name
        logger.info(f"执行进度 {case_idx}：开始执行 {module_name}/{case_name}")

        start_time = time.time()
        start_time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))
        full_output = []

        try:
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

            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(full_output_str + CASE_SEPARATOR)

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
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(full_output_str + CASE_SEPARATOR)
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
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(full_output_str + CASE_SEPARATOR)
            logger.error(f"用例执行异常：{str(e)}", exc_info=True)
            return False, full_output_str, exec_time, log_start_line

    # -------------------------- 修复4：执行用例时日志输出防BrokenPipe --------------------------
    def execute_sequentially(self, test_cases: List[Path]) -> bool:
        """顺序执行用例（失败不中断）"""
        try:
            # 日志输出前先检查流是否可用
            logger.info(f"\n开始执行 {len(test_cases)} 个用例 - 失败不中断")
        except BrokenPipeError:
            # 即使stdout断开，仍继续执行，仅记录到文件日志
            pass

        all_passed = True
        self.results = []

        for case_idx, test_case in enumerate(test_cases, 1):
            success, full_output, exec_time, log_start_line = self.execute_single_case(
                test_case, case_idx
            )

            self.results.append({
                "case_idx": case_idx,
                "module": test_case.parent.name,
                "case_name": test_case.name,
                "case_path": test_case.resolve(),
                "success": success,
                "exec_time": exec_time,
                "log_start_line": log_start_line,
                "log_file": self.task_log_file
            })

            if not success:
                all_passed = False

        # 写入任务总结（核心：文件日志不受管道影响）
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
        """并行执行（预留接口）"""
        logger.warning("并行执行未实现 - 自动切换为顺序执行")
        return self.execute_sequentially(test_cases)

    def generate_report(self) -> str:
        """生成执行报告"""
        if not self.results:
            return "\n【报告】无执行结果 - 未发现用例"

        total = len(self.results)
        passed = sum(1 for r in self.results if r["success"])
        failed = total - passed
        total_time = sum(r["exec_time"] for r in self.results)
        task_log_rel = self.task_log_file.relative_to(Path.cwd())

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

        for module, stats in sorted(module_stats.items()):
            pass_rate = (stats["passed"] / stats["total"]) * 100 if stats["total"] > 0 else 0
            report.append(
                f"  {module:>20}：总{stats['total']:>3} | 通过\033[92m{stats['passed']:>3}\033[0m | "
                f"失败\033[91m{stats['failed']:>3}\033[0m | 通过率{pass_rate:>5.1f}%"
            )

        failed_cases = [r for r in self.results if not r["success"]]
        passed_cases = [r for r in self.results if r["success"]]

        report.extend([
            "-" * 100,
            "【详细结果】- 状态 | 模块/用例名 | 耗时 | 日志定位",
            f"  日志定位说明：在总日志中执行 sed -n '行号,$p' {task_log_rel} 可查看用例完整日志",
            "-" * 100
        ])

        for r in failed_cases:
            report.append(
                f"\033[91m✗ 失败\033[0m | "
                f"{r['module']}/{r['case_name']:<30} | "
                f"{r['exec_time']:>6.2f}秒 | "
                f"日志起始行：\033[96m{r['log_start_line']}\033[0m"
            )

        for r in passed_cases:
            report.append(
                f"\033[92m✓ 通过\033[0m | "
                f"{r['module']}/{r['case_name']:<30} | "
                f"{r['exec_time']:>6.2f}秒 | "
                f"日志起始行：\033[96m{r['log_start_line']}\033[0m"
            )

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


# -------------------------- 修复5：主函数退出时优雅处理流 --------------------------
def main():
    """主函数"""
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
    parser.add_argument('--perm-mode', '-per', default='750',
                        help='base-dir递归权限模式（默认：750，如无需自动设权限可传空值）')
    args = parser.parse_args()

    try:
        executor = TestCaseExecutor(base_dir=args.base_dir, timeout=args.timeout)

        if args.perm_mode:
            executor.set_base_dir_permissions(mode=args.perm_mode)

        test_cases = executor.discover_test_cases(pattern=args.pattern)
        if not test_cases:
            logger.error("未发现可执行用例，退出")
            sys.exit(1)

        if args.modules:
            filtered = [c for c in test_cases if c.parent.name in args.modules]
            if not filtered:
                logger.error(f"指定模块 {args.modules} 无可用用例，退出")
                sys.exit(1)
            test_cases = filtered
            logger.info(f"按模块过滤后剩余 {len(test_cases)} 个用例")

        if args.parallel:
            all_passed = executor.execute_in_parallel(test_cases)
        else:
            all_passed = executor.execute_sequentially(test_cases)

        # 生成报告时捕获BrokenPipeError（避免stdout输出报告时崩溃）
        try:
            print(executor.generate_report())
        except BrokenPipeError:
            # 报告输出失败时，仅记录到文件日志
            logger.info(f"报告输出到stdout失败（管道断开），可查看任务总日志：{executor.task_log_file}")

        sys.exit(0 if all_passed else 1)
    except Exception as e:
        logger.error(f"脚本执行异常：{str(e)}", exc_info=True)
        sys.exit(1)
    finally:
        # 确保日志缓冲刷新（即使异常，文件日志也能落地）
        for handler in logger.handlers:
            if isinstance(handler, MemoryHandler):
                handler.flush()
            handler.close()


if __name__ == "__main__":
    main()
