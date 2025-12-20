#!/usr/bin/env python3
"""
用例执行脚本（联动版）：补全日志文件、结构化输出，适配 Shell 脚本解析
"""

import os
import sys
import subprocess
import argparse
import time
import signal
from pathlib import Path
from typing import List, Dict, Tuple


# -------------------------- 核心：移除所有Shell/grep敏感符号 --------------------------
def sanitize_all(s: str, enable: bool = False) -> str:
    """移除所有可能导致grep/Shell报错的特殊符号"""
    # 暂时不对日志做处理，默认不过滤
    if not enable:
        return s
    if not isinstance(s, str):
        return s
    sensitive = r'()[]{}|*?+^$\\&<>!@#%~`"'';:='
    for c in sensitive:
        s = s.replace(c, '')
    return s.strip()


# -------------------------- 忽略SIGPIPE信号（防BrokenPipe） --------------------------
signal.signal(signal.SIGPIPE, signal.SIG_DFL)


class TestCaseExecutor:
    """适配Shell的用例执行器：控制台+文件双日志、结构化输出"""

    def __init__(self, base_dir: str = ".", timeout: int = 300):
        self.base_dir = Path(base_dir).resolve()
        self.timeout = timeout
        self.results = []
        # 新增：生成时间戳日志文件（适配Shell脚本解析）
        self.timestamp = time.strftime('%Y%m%d%H%M%S')
        self.log_file = Path(f"test_task_{self.timestamp}.log").resolve()
        self.log_file.touch(exist_ok=True)  # 创建空日志文件
        # 双输出：同时打印到控制台和日志文件
        self.log_output(f"\n=== 测试任务初始化 ===")
        self.log_output(f"用例基础目录：{sanitize_all(str(self.base_dir))}")
        self.log_output(f"单个用例超时时间：{self.timeout}秒")
        self.log_output(f"单次任务总日志：{self.log_file}（控制台与文件同步输出）")  # Shell提取日志名的关键行
        self.log_output(f"======================\n")

    def log_output(self, msg: str, end: str = "\n"):
        """新增：双日志输出（控制台 + 文件）"""
        print(msg, end=end)  # 控制台输出
        with open(self.log_file, "a", encoding="utf-8") as f:  # 文件日志输出
            f.write(msg + end)

    def set_base_dir_permissions(self, mode: str = "750"):
        """递归设置base-dir权限（双日志输出）"""
        safe_dir = sanitize_all(str(self.base_dir))
        self.log_output(f"[权限设置] 开始对 {safe_dir} 递归设置权限 {mode}")
        try:
            result = subprocess.run(
                ["chmod", "-R", mode, str(self.base_dir)],
                capture_output=True,
                text=True,
                encoding='utf-8',
                check=True
            )
            self.log_output(f"[权限设置] 成功：{safe_dir} -> 权限 {mode}")
        except subprocess.CalledProcessError as e:
            err = sanitize_all(e.stderr.strip())
            self.log_output(f"[权限设置] 失败（返回码：{e.returncode}）：{err}")
        except Exception as e:
            err = sanitize_all(str(e))
            self.log_output(f"[权限设置] 异常：{err}")
        self.log_output("-" * 50)

    def discover_test_cases(self, pattern: str = "**/*.sh") -> List[Path]:
        """发现测试用例（双日志输出）"""
        test_cases = []
        safe_pattern = sanitize_all(pattern)
        safe_dir = sanitize_all(str(self.base_dir))
        self.log_output(f"[用例发现] 扫描目录：{safe_dir}，匹配模式：{safe_pattern}")

        try:
            for test_file in self.base_dir.glob(pattern):
                if test_file.is_file() and os.access(test_file, os.X_OK):
                    test_cases.append(test_file)

            test_cases.sort(key=lambda x: (x.parent.name, x.name))
            self.log_output(f"[用例发现] 共找到 {len(test_cases)} 个可执行用例：")
            for idx, case in enumerate(test_cases, 1):
                safe_case = sanitize_all(str(case.relative_to(self.base_dir)))
                self.log_output(f"  {idx}. {safe_case}")
        except Exception as e:
            err = sanitize_all(str(e))
            self.log_output(f"[用例发现] 异常：{err}")

        self.log_output("-" * 50)
        return test_cases

    def execute_single_case(self, test_case: Path, case_idx: int) -> Tuple[bool, float]:
        """执行单个用例（新增结构化输出：模块名/用例名/状态，适配Shell解析）"""
        safe_module = sanitize_all(test_case.parent.name)
        safe_name = sanitize_all(test_case.name)
        safe_path = sanitize_all(str(test_case.resolve()))

        # 新增：结构化用例头（Shell脚本提取模块名/用例名的关键）
        self.log_output(f"\n=== 用例执行详情 ===")
        self.log_output(f"模块名：{safe_module}")
        self.log_output(f"用例名：{safe_name}")
        self.log_output(f"用例路径：{safe_path}")
        self.log_output(f"开始时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")

        start_time = time.time()
        success = False

        # 1. 时间戳兜底：确保传递的时间戳非空（兼容极端情况）
        passed_timestamp = self.timestamp if self.timestamp else time.strftime('%Y%m%d%H%M%S')
        # 2. 传递命名参数 --timestamp
        safe_timestamp = sanitize_all(passed_timestamp, True)  # 过滤敏感符号
        # 格式：[用例路径, --参数名, 参数值]
        cmd = [str(test_case), "--timestamp", safe_timestamp]

        try:

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=test_case.parent,
                encoding='utf-8'
            )
            exec_time = time.time() - start_time
            safe_stdout = sanitize_all(result.stdout) if result.stdout else "无"
            safe_stderr = sanitize_all(result.stderr) if result.stderr else "无"

            self.log_output(f"耗时：{exec_time:.2f}秒")
            self.log_output(f"返回码：{result.returncode}")
            self.log_output(f"标准输出：\n{safe_stdout}")
            self.log_output(f"标准错误：\n{safe_stderr}")

            # 新增：结构化状态输出（Shell匹配失败用例的关键：状态：成功/失败/超时/异常）
            if result.returncode == 0:
                self.log_output(f"[执行结果] 状态：成功 ✅")
                success = True
            else:
                self.log_output(f"[执行结果] 状态：失败 ❌")

        except subprocess.TimeoutExpired:
            exec_time = time.time() - start_time
            self.log_output(f"耗时：{exec_time:.2f}秒")
            self.log_output(f"[执行结果] 状态：超时 ⏰（超过{self.timeout}秒）")
        except Exception as e:
            exec_time = time.time() - start_time
            err = sanitize_all(str(e))
            self.log_output(f"耗时：{exec_time:.2f}秒")
            self.log_output(f"[执行结果] 状态：异常 ⚠️  {err}")

        self.log_output("=== 用例分隔线 ===\n")  # 新增：用例块结束标识，适配Shell计算行号
        return success, exec_time

    def execute_sequentially(self, test_cases: List[Path]) -> bool:
        """顺序执行所有用例（补全总结果输出）"""
        total = len(test_cases)
        self.log_output(f"\n=== 开始执行所有用例（共{total}个，失败不中断）===")
        self.results = []
        all_passed = True

        for case_idx, test_case in enumerate(test_cases, 1):
            success, exec_time = self.execute_single_case(test_case, case_idx)
            self.results.append({
                "idx": case_idx,
                "module": sanitize_all(test_case.parent.name),
                "name": sanitize_all(test_case.name),
                "success": success,
                "time": exec_time
            })
            if not success:
                all_passed = False

        # 补全总结果（适配Shell汇总）
        self.log_output(f"\n=== 执行结果 ===")
        passed = sum(1 for r in self.results if r["success"])
        failed = total - passed
        total_time = sum(r["time"] for r in self.results)
        self.log_output(f"总用例数：{total} | 通过：{passed} | 失败：{failed}")
        self.log_output(f"总耗时：{total_time:.2f}秒 | 平均耗时：{total_time / total:.2f}秒/用例")
        self.log_output("=" * 50)
        return all_passed

    def execute_in_parallel(self, test_cases: List[Path]) -> bool:
        """并行执行（仅占位，实际顺序执行）"""
        self.log_output("[提示] 并行执行未实现，自动切换为顺序执行")
        return self.execute_sequentially(test_cases)


def main():
    parser = argparse.ArgumentParser(description='测试用例执行脚本（联动Shell版）')
    parser.add_argument('--base-dir', '-d', default='./st_pr', help='用例基础目录')
    parser.add_argument('--pattern', '-p', default='**/*.sh', help='用例匹配模式')
    parser.add_argument('--timeout', '-t', type=int, default=300, help='单个用例超时时间（秒）')
    parser.add_argument('--parallel', action='store_true', help='启用并行执行（暂未实现）')
    parser.add_argument('--modules', '-m', nargs='+', help='指定执行的模块列表')
    parser.add_argument('--perm-mode', '-per', default='750', help='base-dir递归权限模式（默认750）')
    args = parser.parse_args()

    executor = TestCaseExecutor(base_dir=args.base_dir, timeout=args.timeout)
    if args.perm_mode:
        executor.set_base_dir_permissions(mode=args.perm_mode)

    test_cases = executor.discover_test_cases(pattern=args.pattern)
    if not test_cases:
        executor.log_output("[错误] 未发现可执行用例，退出")
        sys.exit(1)

    if args.modules:
        safe_modules = [sanitize_all(m) for m in args.modules]
        filtered = [c for c in test_cases if sanitize_all(c.parent.name) in safe_modules]
        if not filtered:
            executor.log_output(f"[错误] 指定模块 {safe_modules} 无可用用例，退出")
            sys.exit(1)
        test_cases = filtered
        executor.log_output(f"[过滤] 按模块筛选后剩余 {len(test_cases)} 个用例")

    if args.parallel:
        all_passed = executor.execute_in_parallel(test_cases)
    else:
        all_passed = executor.execute_sequentially(test_cases)

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
