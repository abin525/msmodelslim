#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
msmodelslim.utils.security.shell 模块的单元测试
"""
import os
import signal
import subprocess
from unittest.mock import MagicMock, Mock, patch

import pytest

from msmodelslim.utils.exception import SecurityError
from msmodelslim.utils.security import shell as shell_module


class TestValidateSafeIdentifier:
    def test_validate_safe_identifier_raise_security_error_when_empty(self):
        with pytest.raises(SecurityError, match="cannot be empty"):
            shell_module.validate_safe_identifier("", "binary")

    def test_validate_safe_identifier_raise_security_error_when_invalid_chars(self):
        with pytest.raises(SecurityError, match="invalid characters"):
            shell_module.validate_safe_identifier("foo;rm", "binary")

    def test_validate_safe_identifier_return_value_when_valid(self):
        assert shell_module.validate_safe_identifier("my-binary_v1", "binary") == "my-binary_v1"


class TestSanitizeExtraArgs:
    def test_sanitize_extra_args_return_empty_when_none(self):
        assert shell_module.sanitize_extra_args(None) == []

    def test_sanitize_extra_args_return_list_when_string(self):
        result = shell_module.sanitize_extra_args('--foo bar')
        assert result == ["--foo", "bar"]

    def test_sanitize_extra_args_return_list_when_list_input(self):
        result = shell_module.sanitize_extra_args(["--opt", "value"])
        assert result == ["--opt", "value"]

    def test_sanitize_extra_args_skip_empty_parts_when_string_has_spaces(self):
        result = shell_module.sanitize_extra_args('  ')
        assert result == []


class TestBuildSafeCommand:
    def test_build_safe_command_return_parts_when_valid(self):
        cmd = shell_module.build_safe_command("python", "script.py", extra_args=["--flag"])
        assert cmd == ["python", "script.py", "--flag"]

    def test_build_safe_command_raise_security_error_when_binary_invalid(self):
        with pytest.raises(SecurityError):
            shell_module.build_safe_command("bad|cmd")


class TestBuildSafeCommandWithOptions:
    def test_build_safe_command_with_options_return_parts_when_valid(self):
        cmd = shell_module.build_safe_command_with_options(
            "run.sh", {"--models": "model_a"}, extra_args="--verbose"
        )
        assert cmd == ["run.sh", "--models", "model_a", "--verbose"]

    def test_build_safe_command_with_options_raise_security_error_when_option_name_empty(self):
        with pytest.raises(SecurityError, match="option_name cannot be empty"):
            shell_module.build_safe_command_with_options("bin", {"": "v"})

    def test_build_safe_command_with_options_raise_security_error_when_option_name_invalid(self):
        with pytest.raises(SecurityError, match="option_name contains invalid"):
            shell_module.build_safe_command_with_options("bin", {"--bad name": "v"})

    def test_build_safe_command_with_options_skip_value_when_none(self):
        cmd = shell_module.build_safe_command_with_options("bin", {"-v": None})
        assert cmd == ["bin", "-v"]


class TestShellRunner:
    def test_shell_runner_return_success_when_command_ok(self):
        mock_result = MagicMock(returncode=0, stdout="ok", stderr="")
        with patch("subprocess.run", return_value=mock_result):
            ok, out, err = shell_module.ShellRunner.run_safe_cmd("echo", options={"-n": "1"})
        assert ok is True
        assert out == "ok"
        assert err == ""

    def test_shell_runner_return_failure_when_nonzero_exit(self):
        mock_result = MagicMock(returncode=1, stdout="", stderr="fail")
        with patch("subprocess.run", return_value=mock_result):
            ok, out, err = shell_module.ShellRunner.run_safe_cmd("false")
        assert ok is False
        assert err == "fail"

    def test_shell_runner_return_timeout_when_expired(self):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("cmd", 1)):
            ok, out, err = shell_module.ShellRunner.run_safe_cmd("sleep", timeout=1)
        assert ok is False
        assert err == "Timeout"

    def test_shell_runner_use_plain_command_when_no_options(self):
        with patch.object(shell_module, "build_safe_command", return_value=["bin"]) as mock_build:
            with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="", stderr="")):
                shell_module.ShellRunner.run_safe_cmd("bin")
        mock_build.assert_called_once()


class TestAsyncProcess:
    def test_async_process_start_popen_when_called(self, tmp_path):
        log_file = str(tmp_path / "svc.log")
        proc = shell_module.AsyncProcess("server", log_file, options={"--port": "8000"})
        mock_popen = MagicMock()
        mock_popen.pid = 12345
        with patch("subprocess.Popen", return_value=mock_popen) as mock_pop:
            proc.start()
        mock_pop.assert_called_once()
        assert proc.process is mock_popen

    def test_async_process_merge_env_when_env_provided(self, tmp_path):
        log_file = str(tmp_path / "svc.log")
        proc = shell_module.AsyncProcess("server", log_file, env={"EXTRA": 42})
        with patch("subprocess.Popen") as mock_pop:
            proc.start()
        env_passed = mock_pop.call_args[1]["env"]
        assert env_passed["EXTRA"] == "42"

    def test_async_process_stop_killpg_when_running(self, tmp_path):
        log_file = str(tmp_path / "svc.log")
        proc = shell_module.AsyncProcess("server", log_file)
        proc.process = MagicMock()
        proc.process.pid = 999
        proc.process.wait = Mock()
        with patch("os.getpgid", return_value=999):
            with patch("os.killpg") as mock_kill:
                proc.stop()
        mock_kill.assert_called_with(999, signal.SIGTERM)

    def test_async_process_stop_force_kill_when_term_fails(self, tmp_path):
        log_file = str(tmp_path / "svc.log")
        proc = shell_module.AsyncProcess("server", log_file)
        proc.process = MagicMock()
        proc.process.pid = 1000
        proc.process.wait = Mock(side_effect=Exception("wait failed"))
        with patch("os.getpgid", return_value=1000):
            with patch("os.killpg") as mock_kill:
                proc.stop()
        assert mock_kill.call_count >= 2
        assert mock_kill.call_args_list[-1][0][1] == signal.SIGKILL
