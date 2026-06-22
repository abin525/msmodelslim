#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

from msmodelslim.core.quant_service.interface import BaseQuantConfig

_CLI_ARG_GROUPS = ("gpt_args", "data_args", "output_args", "tune_args", "qat_args", "extra_args")


def cli_args_dict_to_list(args_dict: Dict[str, Any]) -> List[str]:
    """Convert a key-value CLI args dict to a flat argv list.

    Matches MindSpeed-LLM shell script flag passing (e.g. ``GPT_ARGS``):
    - ``True`` appends only the flag (e.g. ``--use-mcore-models``).
    - ``False`` is skipped, equivalent to omitting the flag in shell.
    - To disable a feature, use MindSpeed-LLM ``no-*`` / ``disable-*`` flags.
    """
    result: List[str] = []
    for key, value in args_dict.items():
        if value is None:
            continue
        flag = f"--{key}"
        if isinstance(value, bool):
            if value:
                result.append(flag)
            continue
        if isinstance(value, (list, tuple)):
            result.append(flag)
            result.extend(str(item) for item in value)
            continue
        result.extend([flag, str(value)])
    return result


def normalize_spec_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    env = data.get("env")
    if isinstance(env, dict):
        data["env"] = {key: str(value) for key, value in env.items()}
    for field in _CLI_ARG_GROUPS:
        value = data.get(field)
        if isinstance(value, dict):
            data[field] = cli_args_dict_to_list(value)
    return data


class TorchRunDistributedConfig(BaseModel):
    nproc_per_node: int = 1
    nnodes: int = 1
    node_rank: int = 0
    master_addr: str = "localhost"
    master_port: int = 6000


class MindSpeedQATTrainServiceSpec(BaseModel):
    # process-level env vars, e.g. CUDA_DEVICE_MAX_CONNECTIONS
    env: Dict[str, str] = Field(default_factory=dict)
    # optional training workdir; if None, uses current process cwd
    working_directory: Optional[str] = None
    # torchrun executable name/path
    torchrun_executable: str = "torchrun"
    # actual training entry script, e.g. posttrain_gpt.py
    training_script: str = "posttrain_gpt.py"

    distributed: TorchRunDistributedConfig = Field(default_factory=TorchRunDistributedConfig)

    # MindSpeed training argument groups
    gpt_args: List[str] = Field(default_factory=list)
    data_args: List[str] = Field(default_factory=list)
    output_args: List[str] = Field(default_factory=list)
    tune_args: List[str] = Field(default_factory=list)
    qat_args: List[str] = Field(default_factory=list)
    extra_args: List[str] = Field(default_factory=list)

    # Commonly used terminal args
    distributed_backend: str = "nccl"
    load: Optional[str] = None
    save: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_cli_arg_groups(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        return normalize_spec_dict(data)


class MindSpeedQATTrainQuantConfig(BaseQuantConfig):
    spec: MindSpeedQATTrainServiceSpec

    @classmethod
    def from_base(cls, quant_config: BaseQuantConfig) -> Self:
        return cls(
            apiversion=quant_config.apiversion,
            spec=load_specific_config(quant_config.spec),
        )


def load_specific_config(yaml_spec: object) -> MindSpeedQATTrainServiceSpec:
    if isinstance(yaml_spec, MindSpeedQATTrainServiceSpec):
        return yaml_spec
    if not isinstance(yaml_spec, dict):
        raise ValueError("task spec must be dict")
    normalized = normalize_spec_dict(dict(yaml_spec))
    return MindSpeedQATTrainServiceSpec.model_validate(normalized)

