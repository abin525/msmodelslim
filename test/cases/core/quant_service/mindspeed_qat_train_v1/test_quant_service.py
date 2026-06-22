#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from msmodelslim.core.quant_service.interface import BaseQuantConfig
from msmodelslim.core.quant_service.mindspeed_qat_train_v1.quant_config import (
    MindSpeedQATTrainQuantConfig,
    cli_args_dict_to_list,
    load_specific_config,
)
from msmodelslim.core.quant_service.mindspeed_qat_train_v1.quant_service import (
    MindSpeedQATTrainQuantService,
    MindSpeedQATTrainQuantServiceConfig,
    get_plugin,
)


class TestMindSpeedQATTrainQuantService:
    @pytest.fixture
    def service(self):
        return MindSpeedQATTrainQuantService(
            quant_service_config=MindSpeedQATTrainQuantServiceConfig(apiversion="mindspeed_qat_train_v1"),
            dataset_loader=MagicMock(),
        )

    def _base_config(self):
        return BaseQuantConfig(
            apiversion="mindspeed_qat_train_v1",
            spec={
                "training_script": "posttrain_gpt.py",
                "distributed": {
                    "nproc_per_node": 8,
                    "nnodes": 1,
                    "node_rank": 0,
                    "master_addr": "localhost",
                    "master_port": 6000,
                },
                "gpt_args": ["--bf16"],
                "data_args": ["--data-path", "/tmp/data"],
                "output_args": [],
                "tune_args": [],
                "qat_args": ["--qat-scheme", "paretoq-w4"],
                "extra_args": [],
                "load": "/tmp/ckpt_load",
                "save": "/tmp/ckpt_save",
                "distributed_backend": "nccl",
            },
        )

    def test_build_command_contains_torchrun_and_launcher(self, service):
        model = MagicMock()
        model.model_path = Path("/tmp/model")
        cfg = self._base_config()
        command = service._build_torchrun_command(  # pylint: disable=protected-access
            MindSpeedQATTrainQuantConfig.from_base(cfg),
            model,
            Path("/tmp/save"),
        )
        assert command[0] == "torchrun"
        assert "--posttrain-script" in command
        assert "posttrain_gpt.py" in command
        assert "--qat-scheme" in command

    @patch("msmodelslim.core.quant_service.mindspeed_qat_train_v1.quant_service.subprocess.run")
    def test_quant_process_calls_subprocess_with_success(self, mock_run, service, tmp_path: Path):
        mock_run.return_value = MagicMock(returncode=0)
        model = MagicMock()
        model.model_path = tmp_path / "model"
        cfg = self._base_config()
        service.quantize(cfg, model, save_path=tmp_path)
        mock_run.assert_called_once()

    @patch("msmodelslim.core.quant_service.mindspeed_qat_train_v1.quant_service.subprocess.run")
    def test_quant_process_raises_when_subprocess_failed(self, mock_run, service, tmp_path: Path):
        mock_run.return_value = MagicMock(returncode=1)
        model = MagicMock()
        model.model_path = tmp_path / "model"
        cfg = self._base_config()
        with pytest.raises(Exception, match="MindSpeed QAT training failed"):
            service.quantize(cfg, model, save_path=tmp_path)


def test_get_plugin_returns_expected_classes():
    cfg_cls, svc_cls = get_plugin()
    assert cfg_cls is MindSpeedQATTrainQuantServiceConfig
    assert svc_cls is MindSpeedQATTrainQuantService


def test_cli_args_dict_to_list():
    assert cli_args_dict_to_list(
        {
            "use-mcore-models": True,
            "spec": ["mindspeed_llm.tasks.models.spec.qwen3_spec", "layer_spec"],
            "kv-channels": "128",
            "qk-layernorm": True,
        }
    ) == [
        "--use-mcore-models",
        "--spec",
        "mindspeed_llm.tasks.models.spec.qwen3_spec",
        "layer_spec",
        "--kv-channels",
        "128",
        "--qk-layernorm",
    ]


def test_cli_args_dict_to_list_bool_false_skipped():
    assert cli_args_dict_to_list({"use-mcore-models": False}) == []


def test_cli_args_dict_to_list_no_flag_and_true_flags():
    assert cli_args_dict_to_list(
        {
            "use-mcore-models": True,
            "no-load-optim": True,
        }
    ) == ["--use-mcore-models", "--no-load-optim"]


def test_load_specific_config_accepts_dict_style_cli_args():
    spec = load_specific_config(
        {
            "gpt_args": {
                "bf16": True,
                "kv-channels": "128",
            },
            "data_args": {
                "data-path": "/tmp/data",
            },
        }
    )
    assert spec.gpt_args == ["--bf16", "--kv-channels", "128"]
    assert spec.data_args == ["--data-path", "/tmp/data"]

