#!/usr/bin/env python3
"""
用例执行脚本（日志合并版）
修复：1. BrokenPipeError 2. 移除Shell/grep敏感符号（括号、方括号等）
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


# -------------------------- 工具函数：移除Shell敏感符号 --------------------------
def sanitize_shell_str(s: str) -> str:
    """
    移除/替换Shell/grep敏感符号，避免正则解析错误
    敏感符号：()[]{}|*?+^$\\&<>
    """
    if not isinstance(s, str):
        return s
    # 定义需要替换/移除的敏感符号映射
    sensitive_chars = {
        '(': '',
        ')': '',
        '[': '',
        ']': '',
        '{': '',
        '}': '',
        '|': '-',
        '*': '_',
        '?': '_',
        '+': '_',
        '^': '_',
        '$': '_',
        '\\': '/',
        '&': 'and',
        '<': '_',
        '>': '_',
    }
    # 逐个替换敏感符号
    for char, repl in sensitive_chars.items():
        s = s.replace(char, repl)
    return s


# -------------------------- 修复1：自定义StreamHandler（捕获BrokenPipeError） --------------------------
class SafeStreamHandler(logging.StreamHandler):
    """安全的流处理器：捕获BrokenPipeError，避免日志写入管道断开时崩溃"""

    def emit(self, record):
        try:
            # 格式化前先清理敏感符号
            record.msg = sanitize_shell_str(record.msg)
            msg = self.format(record)
            self.stream.write(msg + self.terminator)
            self.flush()
        except BrokenPipeError:
            self.stream = open(os.devnull, 'w')
        except Exception:
            self.handleError(record)


# -------------------------- 修复2：日志初始化 --------------------------
def init_logging():
    """初始化日志系统：防BrokenPipeError+清理敏感符号"""
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # 文件处理器（核心日志落地）
    file_handler = logging.FileHandler(GLOBAL_LOG_FILE, encoding='utf-8', mode='a')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    # 安全流处理器（清理敏感符号+防BrokenPipe）
    stream_handler = SafeStreamHandler(sys.stdout)
    stream_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    buffered_stream_handler = MemoryHandler(
        capacity=1024,
        target=stream_handler,
        flushLevel=logging.ERROR
    )
    logger.addHandler(buffered_stream_handler)

    # 忽略SIGPIPE信号
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

    return logger


logger = init_logging()


class TestCaseExecutor:
    """用例执行器（日志合并版）"""

    def __init__(self, base_dir: str = ".", timeout: int = 300):
        self.base_dir = Path(base_dir).resolve()
        self.timeout = timeout
        self.results = []
        self.task_log_file = self.base_dir / f"test_task_{time.strftime('%Y%m%d_%H%M%S')}.log"
        self._init_task_log()

    def _init_task_log(self):
        """初始化单次任务总日志（清理敏感路径）"""
        try:
            # 清理路径中的敏感符号
            safe_base_dir = sanitize_shell_str(str(self.base_dir))
            safe_task_log = sanitize_shell_str(str(self.task_log_file))
            safe_script_path = sanitize_shell_str(str(Path(__file__).resolve()))
            safe_cwd = sanitize_shell_str(os.getcwd())

            with open(self.task_log_file, 'w', encoding='utf-8') as f:
                f.write(f"=== 测试任务开始 ===\n")
                f.write(f"任务启动时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"执行脚本路径：{safe_script_path}\n")
                f.write(f"当前工作目录：{safe_cwd}\n")
                f.write(f"用例基础目录：{safe_base_dir}\n")
                f.write(f"总日志文件：{safe_task_log}\n")
                f.write(CASE_SEPARATOR)
            logger.info(f"单次任务总日志已创建：{self.task_log_file.relative_to(Path.cwd())}")
        except Exception as e:
            logger.error(f"初始化任务总日志失败：{sanitize_shell_str(str(e))}", exc_info=True)
            raise

    def set_base_dir_permissions(self, mode: str = "750"):
        """递归设置base-dir权限为750（清理日志敏感符号）"""
        safe_base_dir = sanitize_shell_str(str(self.base_dir))
        logger.info(f"开始对用例基础目录递归设置权限：{safe_base_dir} -> 权限模式 {mode}")
        try:
            result = subprocess.run(
                ["chmod", "-R", mode, str(self.base_dir)],
                capture_output=True,
                text=True,
                encoding='utf-8',
                check=True
            )
            # 清理错误输出中的敏感符号
            safe_stderr = sanitize_shell_str(result.stderr)
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(f"=== 目录权限设置结果 ===\n")
                f.write(f"目标目录：{safe_base_dir}\n")
                f.write(f"权限模式：{mode}\n")
                f.write(f"执行命令：chmod -R {mode} {safe_base_dir}\n")
                f.write(f"执行结果：成功（无错误输出）\n")
                f.write(CASE_SEPARATOR)
            logger.info(f"用例基础目录权限设置完成：{safe_base_dir} -> 权限模式 {mode}")
        except subprocess.CalledProcessError as e:
            # 清理错误信息中的敏感符号
            err_msg = sanitize_shell_str(f"权限设置命令执行失败（返回码：{e.returncode}），错误信息：{e.stderr.strip()}")
            logger.error(err_msg, exc_info=True)
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(f"=== 目录权限设置结果 ===\n")
                f.write(f"目标目录：{safe_base_dir}\n")
                f.write(f"权限模式：{mode}\n")
                f.write(f"执行命令：chmod -R {mode} {safe_base_dir}\n")
                f.write(f"执行结果：失败\n")
                f.write(f"错误详情：{err_msg}\n")
                f.write(CASE_SEPARATOR)
        except Exception as e:
            err_msg = sanitize_shell_str(f"权限设置过程异常：{str(e)}")
            logger.error(err_msg, exc_info=True)
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(f"=== 目录权限设置结果 ===\n")
                f.write(f"目标目录：{safe_base_dir}\n")
                f.write(f"权限模式：{mode}\n")
                f.write(f"执行结果：异常\n")
                f.write(f"异常详情：{err_msg}\n")
                f.write(CASE_SEPARATOR)

    def discover_test_cases(self, pattern: str = "**/*.sh") -> List[Path]:
        """发现测试用例（清理路径敏感符号）"""
        test_cases = []
        try:
            for test_file in self.base_dir.glob(pattern):
                if test_file.is_file():
                    if os.access(test_file, os.X_OK):
                        test_cases.append(test_file)
                    else:
                        # 清理相对路径中的敏感符号
                        rel_path = sanitize_shell_str(str(test_file.relative_to(self.base_dir)))
                        logger.warning(f"跳过无执行权限：{rel_path} - 已尝试自动设置权限，可能需手动检查")

            test_cases.sort(key=lambda x: (x.parent.name, x.name))
            logger.info(f"共发现 {len(test_cases)} 个可执行用例")

            # 写入总日志时清理敏感符号
            safe_base_dir = sanitize_shell_str(str(self.base_dir))
            safe_pattern = sanitize_shell_str(pattern)
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(f"发现用例统计：\n")
                f.write(f"  用例基础目录：{safe_base_dir}\n")
                f.write(f"  匹配模式：{safe_pattern}\n")
                f.write(f"  可执行用例数：{len(test_cases)}\n")
                for idx, case in enumerate(test_cases, 1):
                    safe_case = sanitize_shell_str(str(case.relative_to(self.base_dir)))
                    f.write(f"    {idx:2d}. {safe_case}\n")
                f.write(CASE_SEPARATOR)

            return test_cases
        except Exception as e:
            logger.error(f"发现用例失败：{sanitize_shell_str(str(e))}", exc_info=True)
            return []

    def execute_single_case(self, test_case: Path, case_idx: int) -> Tuple[bool, str, float, int]:
        """执行单个用例（清理所有输出敏感符号）"""
        with open(self.task_log_file, 'r', encoding='utf-8') as f:
            log_start_line = sum(1 for _ in f)

        # 清理用例名/模块名中的敏感符号
        case_name = sanitize_shell_str(test_case.name)
        module_name = sanitize_shell_str(test_case.parent.name)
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

            # 清理stdout/stderr中的敏感符号
            safe_stdout = sanitize_shell_str(result.stdout) if result.stdout else "无"
            safe_stderr = sanitize_shell_str(result.stderr) if result.stderr else "无"
            safe_case_path = sanitize_shell_str(str(test_case.resolve()))
            safe_parent_path = sanitize_shell_str(str(test_case.parent.resolve()))

            full_output = [
                f"=== 用例执行详情 ===",
                f"用例序号：{case_idx}",
                f"模块名：{module_name}",
                f"用例名：{case_name}",
                f"用例路径：{safe_case_path}",
                f"执行目录：{safe_parent_path}",
                f"开始时间：{start_time_str}",
                f"结束时间：{end_time_str}",
                f"耗时：{exec_time:.2f}秒",
                f"超时时间：{self.timeout}秒",
                "",
                f"=== 标准输出（STDOUT） ===",
                safe_stdout,
                "",
                f"=== 标准错误（STDERR） ===",
                safe_stderr,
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
            safe_case_path = sanitize_shell_str(str(test_case.resolve()))

            full_output = [
                f"=== 用例执行详情 ===",
                f"用例序号：{case_idx}",
                f"模块名：{module_name}",
                f"用例名：{case_name}",
                f"用例路径：{safe_case_path}",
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
            safe_case_path = sanitize_shell_str(str(test_case.resolve()))
            safe_err = sanitize_shell_str(str(e))

            full_output = [
                f"=== 用例执行详情 ===",
                f"用例序号：{case_idx}",
                f"模块名：{module_name}",
                f"用例名：{case_name}",
                f"用例路径：{safe_case_path}",
                f"开始时间：{start_time_str}",
                f"结束时间：{end_time_str}",
                f"耗时：{exec_time:.2f}秒",
                "",
                f"=== 执行结果 ===",
                f"状态：异常",
                f"异常详情：{safe_err}"
            ]
            full_output_str = "\n".join(full_output)
            with open(self.task_log_file, 'a', encoding='utf-8') as f:
                f.write(full_output_str + CASE_SEPARATOR)
            logger.error(f"用例执行异常：{safe_err}", exc_info=True)
            return False, full_output_str, exec_time, log_start_line

    def execute_sequentially(self, test_cases: List[Path]) -> bool:
        """顺序执行用例（防BrokenPipe+清理符号）"""
        try:
            logger.info(f"\n开始执行 {len(test_cases)} 个用例 - 失败不中断")
        except BrokenPipeError:
            pass

        all_passed = True
        self.results = []

        for case_idx, test_case in enumerate(test_cases, 1):
            success, full_output, exec_time, log_start_line = self.execute_single_case(
                test_case, case_idx
            )

            # 结果中存储原始路径，但日志输出时清理
            self.results.append({
                "case_idx": case_idx,
                "module": sanitize_shell_str(test_case.parent.name),
                "case_name": sanitize_shell_str(test_case.name),
                "case_path": test_case.resolve(),
                "success": success,
                "exec_time": exec_time,
                "log_start_line": log_start_line,
                "log_file": self.task_log_file
            })

            if not success:
                all_passed = False

        # 写入任务总结（清理敏感符号）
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
        """生成执行报告（完全清理敏感符号，避免grep报错）"""
        if not self.results:
            return "\n【报告】无执行结果 - 未发现用例"

        total = len(self.results)
        passed = sum(1 for r in self.results if r["success"])
        failed = total - passed
        total_time = sum(r["exec_time"] for r in self.results)
        # 清理日志路径中的敏感符号
        task_log_rel = sanitize_shell_str(str(self.task_log_file.relative_to(Path.cwd())))
        global_log = sanitize_shell_str(GLOBAL_LOG_FILE)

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

        # 报告中移除所有ANSI颜色（避免grep解析问题）+ 清理敏感符号
        report = [
            "\n" + "=" * 100,
            "                      测试用例执行报告（日志合并版）",
            "=" * 100,
            f"任务启动时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"单次任务总日志：{task_log_rel} - 所有用例日志合并在此文件",
            f"全局流程日志：{global_log} - 记录执行进度",
            "-" * 100,
            f"总用例数：{total:>6} | 通过：{passed:>6} | 失败：{failed:>6}",
            f"总耗时：{total_time:.2f}秒 | 平均耗时：{total_time / total:.2f}秒/用例",
            "-" * 100,
            "【模块统计】",
        ]

        for module, stats in sorted(module_stats.items()):
            pass_rate = (stats["passed"] / stats["total"]) * 100 if stats["total"] > 0 else 0
            report.append(
                f"  {module:>20}：总{stats['total']:>3} | 通过{stats['passed']:>3} | "
                f"失败{stats['failed']:>3} | 通过率{pass_rate:>5.1f}%"
            )

        failed_cases = [r for r in self.results if not r["success"]]
        passed_cases = [r for r in self.results if r["success"]]

        report.extend([
            "-" * 100,
            "【详细结果】- 状态 | 模块/用例名 | 耗时 | 日志定位",
            f"  日志定位说明：在总日志中执行 sed -n '行号,$p' {task_log_rel} 可查看用例完整日志",
            "-" * 100
        ])

        # 移除报告中的彩色符号（\033[xxm），避免grep解析问题
        def remove_ansi(s: str) -> str:
            import re
            return re.sub(r'\033\[\d+m', '', s)

        for r in failed_cases:
            line = remove_ansi(
                f"✗ 失败 | "
                f"{r['module']}/{r['case_name']:<30} | "
                f"{r['exec_time']:>6.2f}秒 | "
                f"日志起始行：{r['log_start_line']}"
            )
            report.append(sanitize_shell_str(line))

        for r in passed_cases:
            line = remove_ansi(
                f"✓ 通过 | "
                f"{r['module']}/{r['case_name']:<30} | "
                f"{r['exec_time']:>6.2f}秒 | "
                f"日志起始行：{r['log_start_line']}"
            )
            report.append(sanitize_shell_str(line))

        if failed > 0:
            tip = remove_ansi(f"⚠️  提示：{failed}个用例失败，可通过日志行号快速定位 - 总日志：{task_log_rel}")
            report.extend([
                "-" * 100,
                sanitize_shell_str(tip),
                "=" * 100
            ])
        else:
            tip = remove_ansi(f"✅ 所有用例执行成功！总日志：{task_log_rel}")
            report.extend([
                "-" * 100,
                sanitize_shell_str(tip),
                "=" * 100
            ])

        return "\n".join(report)


def main():
    """主函数（最终清理+防BrokenPipe）"""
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
        # 清理入参中的敏感符号
        args.base_dir = sanitize_shell_str(args.base_dir)
        args.pattern = sanitize_shell_str(args.pattern)
        if args.modules:
            args.modules = [sanitize_shell_str(m) for m in args.modules]

        executor = TestCaseExecutor(base_dir=args.base_dir, timeout=args.timeout)

        if args.perm_mode:
            executor.set_base_dir_permissions(mode=args.perm_mode)

        test_cases = executor.discover_test_cases(pattern=args.pattern)
        if not test_cases:
            logger.error("未发现可执行用例，退出")
            sys.exit(1)

        if args.modules:
            filtered = [c for c in test_cases if sanitize_shell_str(c.parent.name) in args.modules]
            if not filtered:
                logger.error(f"指定模块 {args.modules} 无可用用例，退出")
                sys.exit(1)
            test_cases = filtered
            logger.info(f"按模块过滤后剩余 {len(test_cases)} 个用例")

        if args.parallel:
            all_passed = executor.execute_in_parallel(test_cases)
        else:
            all_passed = executor.execute_sequentially(test_cases)

        # 生成报告并清理符号，捕获BrokenPipe
        try:
            report = executor.generate_report()
            print(report)
        except BrokenPipeError:
            safe_log_path = sanitize_shell_str(str(executor.task_log_file))
            logger.info(f"报告输出到stdout失败（管道断开），可查看任务总日志：{safe_log_path}")

        sys.exit(0 if all_passed else 1)
    except Exception as e:
        logger.error(f"脚本执行异常：{sanitize_shell_str(str(e))}", exc_info=True)
        sys.exit(1)
    finally:
        # 确保日志缓冲刷新
        for handler in logger.handlers:
            if isinstance(handler, MemoryHandler):
                handler.flush()
            handler.close()


if __name__ == "__main__":
    main()
