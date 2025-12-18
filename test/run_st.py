#!/usr/bin/env python3
"""
用例执行脚本（极简版）：仅控制台输出，关闭文件日志，移除所有Shell敏感符号
优先保证用例执行功能，日志全部打屏，无grep/管道报错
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
def sanitize_all(s: str) -> str:
    """移除所有可能导致grep/Shell报错的特殊符号"""
    if not isinstance(s, str):
        return s
    sensitive = r'()[]{}|*?+^$\\&<>!@#%~`"'';:='
    for c in sensitive:
        s = s.replace(c, '')
    return s.strip()


# -------------------------- 忽略SIGPIPE信号（防BrokenPipe） --------------------------
signal.signal(signal.SIGPIPE, signal.SIG_DFL)


class TestCaseExecutor:
    """极简用例执行器：仅控制台输出，无文件日志"""

    def __init__(self, base_dir: str = ".", timeout: int = 300):
        self.base_dir = Path(base_dir).resolve()
        self.timeout = timeout
        self.results = []
        # 关闭任务日志文件：所有输出直接打屏
        print(f"\n=== 测试任务初始化 ===")
        print(f"用例基础目录：{sanitize_all(str(self.base_dir))}")
        print(f"单个用例超时时间：{self.timeout}秒")
        print(f"======================\n")

    def set_base_dir_permissions(self, mode: str = "750"):
        """递归设置base-dir权限为750（仅控制台输出结果）"""
        safe_dir = sanitize_all(str(self.base_dir))
        print(f"[权限设置] 开始对 {safe_dir} 递归设置权限 {mode}")
        try:
            result = subprocess.run(
                ["chmod", "-R", mode, str(self.base_dir)],
                capture_output=True,
                text=True,
                encoding='utf-8',
                check=True
            )
            print(f"[权限设置] 成功：{safe_dir} -> 权限 {mode}")
        except subprocess.CalledProcessError as e:
            err = sanitize_all(e.stderr.strip())
            print(f"[权限设置] 失败（返回码：{e.returncode}）：{err}")
        except Exception as e:
            err = sanitize_all(str(e))
            print(f"[权限设置] 异常：{err}")
        print("-" * 50)

    def discover_test_cases(self, pattern: str = "**/*.sh") -> List[Path]:
        """发现测试用例（仅控制台输出）"""
        test_cases = []
        safe_pattern = sanitize_all(pattern)
        safe_dir = sanitize_all(str(self.base_dir))
        print(f"[用例发现] 扫描目录：{safe_dir}，匹配模式：{safe_pattern}")

        try:
            for test_file in self.base_dir.glob(pattern):
                if test_file.is_file() and os.access(test_file, os.X_OK):
                    test_cases.append(test_file)

            # 排序+去重
            test_cases.sort(key=lambda x: (x.parent.name, x.name))
            # 控制台输出发现的用例
            print(f"[用例发现] 共找到 {len(test_cases)} 个可执行用例：")
            for idx, case in enumerate(test_cases, 1):
                safe_case = sanitize_all(str(case.relative_to(self.base_dir)))
                print(f"  {idx}. {safe_case}")
        except Exception as e:
            err = sanitize_all(str(e))
            print(f"[用例发现] 异常：{err}")

        print("-" * 50)
        return test_cases

    def execute_single_case(self, test_case: Path, case_idx: int) -> Tuple[bool, float]:
        """执行单个用例（仅控制台输出，无文件日志）"""
        # 清理用例信息
        safe_module = sanitize_all(test_case.parent.name)
        safe_name = sanitize_all(test_case.name)
        safe_path = sanitize_all(str(test_case.resolve()))

        print(f"\n[执行中 {case_idx}] {safe_module}/{safe_name}")
        print(f"用例路径：{safe_path}")
        print(f"开始时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")

        start_time = time.time()
        success = False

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

            # 清理输出
            safe_stdout = sanitize_all(result.stdout) if result.stdout else "无"
            safe_stderr = sanitize_all(result.stderr) if result.stderr else "无"

            # 控制台输出结果
            print(f"耗时：{exec_time:.2f}秒")
            print(f"返回码：{result.returncode}")
            print(f"标准输出：\n{safe_stdout}")
            print(f"标准错误：\n{safe_stderr}")

            if result.returncode == 0:
                print(f"[执行结果] ✅ 成功")
                success = True
            else:
                print(f"[执行结果] ❌ 失败")

        except subprocess.TimeoutExpired:
            exec_time = time.time() - start_time
            print(f"耗时：{exec_time:.2f}秒")
            print(f"[执行结果] ⏰ 超时（超过{self.timeout}秒）")
        except Exception as e:
            exec_time = time.time() - start_time
            err = sanitize_all(str(e))
            print(f"耗时：{exec_time:.2f}秒")
            print(f"[执行结果] ⚠️  异常：{err}")

        print("-" * 50)
        return success, exec_time

    def execute_sequentially(self, test_cases: List[Path]) -> bool:
        """顺序执行所有用例（失败不中断）"""
        total = len(test_cases)
        print(f"\n=== 开始执行所有用例（共{total}个，失败不中断）===")
        self.results = []
        all_passed = True

        for case_idx, test_case in enumerate(test_cases, 1):
            success, exec_time = self.execute_single_case(test_case, case_idx)
            # 记录结果
            self.results.append({
                "idx": case_idx,
                "module": sanitize_all(test_case.parent.name),
                "name": sanitize_all(test_case.name),
                "success": success,
                "time": exec_time
            })
            if not success:
                all_passed = False

        # 输出汇总
        print(f"\n=== 执行汇总 ===")
        passed = sum(1 for r in self.results if r["success"])
        failed = total - passed
        total_time = sum(r["time"] for r in self.results)

        print(f"总用例数：{total} | 通过：{passed} | 失败：{failed}")
        print(f"总耗时：{total_time:.2f}秒 | 平均耗时：{total_time / total:.2f}秒/用例")

        if failed > 0:
            print(f"\n失败用例列表：")
            for r in self.results:
                if not r["success"]:
                    print(f"  - {r['module']}/{r['name']}（耗时：{r['time']:.2f}秒）")

        print("=" * 50)
        return all_passed

    def execute_in_parallel(self, test_cases: List[Path]) -> bool:
        """并行执行（仅占位，实际顺序执行）"""
        print("[提示] 并行执行未实现，自动切换为顺序执行")
        return self.execute_sequentially(test_cases)


def main():
    """极简主函数：仅控制台输出，无日志文件"""
    parser = argparse.ArgumentParser(description='测试用例执行脚本（极简版）')
    parser.add_argument('--base-dir', '-d', default='./st_pr', help='用例基础目录')
    parser.add_argument('--pattern', '-p', default='**/*.sh', help='用例匹配模式')
    parser.add_argument('--timeout', '-t', type=int, default=300, help='单个用例超时时间（秒）')
    parser.add_argument('--parallel', action='store_true', help='启用并行执行（暂未实现）')
    parser.add_argument('--modules', '-m', nargs='+', help='指定执行的模块列表')
    parser.add_argument('--perm-mode', '-per', default='750', help='base-dir递归权限模式（默认750）')
    args = parser.parse_args()

    # 初始化执行器
    executor = TestCaseExecutor(base_dir=args.base_dir, timeout=args.timeout)

    # 1. 设置目录权限（核心需求）
    if args.perm_mode:
        executor.set_base_dir_permissions(mode=args.perm_mode)

    # 2. 发现用例
    test_cases = executor.discover_test_cases(pattern=args.pattern)
    if not test_cases:
        print("[错误] 未发现可执行用例，退出")
        sys.exit(1)

    # 3. 按模块过滤
    if args.modules:
        safe_modules = [sanitize_all(m) for m in args.modules]
        filtered = [c for c in test_cases if sanitize_all(c.parent.name) in safe_modules]
        if not filtered:
            print(f"[错误] 指定模块 {safe_modules} 无可用用例，退出")
            sys.exit(1)
        test_cases = filtered
        print(f"[过滤] 按模块筛选后剩余 {len(test_cases)} 个用例")

    # 4. 执行用例
    if args.parallel:
        all_passed = executor.execute_in_parallel(test_cases)
    else:
        all_passed = executor.execute_sequentially(test_cases)

    # 5. 退出（0=成功，1=失败）
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
