#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import copy
import os
import re
from enum import Enum, unique
from typing import Any, Dict, List, Literal

import torch
from torch import nn

import msmodelslim.ir as qir
from msmodelslim.ir.qal import QDType, QParam, QScope, QScheme
from msmodelslim.format.interface import QuantFormatConfig
from msmodelslim.format.quant_format import QuantFormat
from msmodelslim.model import IModel
from msmodelslim.utils.logging import logger
from msmodelslim.utils.security import (
    get_valid_read_path,
    get_valid_write_path,
    json_safe_dump,
    json_safe_load,
    safe_copy_file,
)

# 与 compressed-tensors.base / ModelCompressor.update_config 对齐
_QUANTIZATION_CONFIG_NAME = "quantization_config"
_SPARSITY_CONFIG_NAME = "sparsity_config"
_TRANSFORM_CONFIG_NAME = "transform_config"
_COMPRESSION_VERSION_NAME = "version"
_QUANTIZATION_METHOD_NAME = "quant_method"
_QUANTIZATION_METHOD_VALUE = "compressed-tensors"
_HF_COPY_SUFFIXES = (".json", ".py", ".txt", ".jinja")
_HF_SKIP_SUFFIXES = ("index.json",)


@unique
class CompressionFormat(str, Enum):
    dense = "dense"
    sparse_bitmask = "sparse-bitmask"  # legacy format
    sparse_24_bitmask = "sparse-24-bitmask"  # legacy format
    int_quantized = "int-quantized"
    float_quantized = "float-quantized"
    naive_quantized = "naive-quantized"
    pack_quantized = "pack-quantized"
    marlin_24 = "marlin-24"  # legacy format
    mixed_precision = "mixed-precision"
    nvfp4_pack_quantized = "nvfp4-pack-quantized"
    mxfp4_pack_quantized = "mxfp4-pack-quantized"
    mxfp8_quantized = "mxfp8-quantized"


class CompressedTensorsQuantFormatConfig(QuantFormatConfig):
    type: Literal["compressed_tensors"] = "compressed_tensors"
    part_file_size: int = 4


# QDType → compressed-tensors 顶层/分组 ``format`` 字段（与 ``CompressionFormat`` 枚举值对齐）。
# 新增量化 dtype 时在此表补充映射，勿再在业务代码中写死 group format。
_COMPRESSION_FORMAT_BY_QDTYPE: Dict[QDType, CompressionFormat] = {
    QDType.INT8: CompressionFormat.int_quantized,
    QDType.INT4: CompressionFormat.pack_quantized,
    QDType.FLOAT: CompressionFormat.float_quantized,
    QDType.FP8_E4M3: CompressionFormat.float_quantized,
    QDType.MXFP8: CompressionFormat.mxfp8_quantized,
    QDType.MXFP4: CompressionFormat.mxfp4_pack_quantized,
}


def _compression_format_for_qdtype(weight_dtype: QDType, input_dtype: QDType) -> CompressionFormat:
    """优先按权重量化 dtype 选 CompressionFormat，未命中时再按激活 dtype。"""
    if weight_dtype in _COMPRESSION_FORMAT_BY_QDTYPE:
        return _COMPRESSION_FORMAT_BY_QDTYPE[weight_dtype]
    if input_dtype in _COMPRESSION_FORMAT_BY_QDTYPE:
        return _COMPRESSION_FORMAT_BY_QDTYPE[input_dtype]
    raise ValueError(
        "No CompressionFormat mapping for weight_dtype=%r / input_dtype=%r; "
        "extend _COMPRESSION_FORMAT_BY_QDTYPE in compressed_tensors.py"
        % (weight_dtype, input_dtype)
    )


# todo： 混合量化
# todo：支持回退，指定层名量化
class CompressedTensorsQuantFormat(QuantFormat):
    """
    导出与 compressed-tensors / HF 兼容的布局（对齐 ModelCompressor 落盘形态）：

    - 分片：``model-00001-of-0000N.safetensors`` + ``model.safetensors.index.json``
      （由 :class:`BufferedSafetensorsWriter` 实现，与分片 safetensors 惯例一致）
    - 单文件：``part_file_size <= 0`` 时写 ``model.safetensors``（无 index）
    - ``config.json`` 内 ``quantization_config``：结构同 ``ModelCompressor.update_config``
    """

    _CT_COMPRESSION_VERSION: str = "0.13.0"
    _CT_ROOT_FORMAT: CompressionFormat = CompressionFormat.int_quantized
    _CT_TARGETS: List[str] = ["Linear"]
    _CT_IGNORE: List[str] = ["lm_head"]
    _EXPORT_EXTRA_DEBUG_TENSORS: bool = False

    def __init__(
        self,
        model: nn.Module,
        config: CompressedTensorsQuantFormatConfig,
        adapter: object,
        **kwargs: Dict[str, Any],
    ):
        super().__init__(model, config, adapter, **kwargs)
        self.config = config
        self.adapter: IModel = adapter
        self.save_directory = getattr(config, "save_directory", ".")
        self._config_groups: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # IFormat lifecycle (abstract contract)
    # -------------------------------------------------------------------------
    def support_distributed(self) -> bool:
        return False

    def post_run(self, model: nn.Module) -> None:
        logger.info(
            "compressed_tensors post_run: closing safetensors under %s",
            self.save_directory,
        )
        self.safetensors_writer.close()
        self._copy_hf_files(self.adapter.model_path, self.save_directory)
        self._update_config_json(model)

    # -------------------------------------------------------------------------
    # QuantFormat: QIR handlers implemented for this format
    # -------------------------------------------------------------------------
    def on_w8a8_static(self, prefix: str, module: qir.W8A8StaticFakeQuantLinear):
        with torch.device(module.weight.device):
            weight = getattr(module, "weight")
            weight_scale = getattr(module, "weight_scale", None)
            weight_offset = getattr(module, "weight_offset", None)
            if weight_scale is None:
                raise ValueError(
                    "compressed_tensors export: module=%r prefix=%r: missing weight_scale"
                    % (type(module).__name__, prefix)
                )

            self.write_tensor(prefix + ".weight", weight.to(torch.int8))
            self.write_tensor(prefix + ".weight_scale", weight_scale.unsqueeze(1))
            if weight_offset is not None and torch.any(weight_offset != 0):
                self.write_tensor(
                    prefix + ".weight_zero_point",
                    self._normalize_channel_scale(weight_offset),
                )

            if getattr(module, "bias", None) is not None:
                self.write_tensor(prefix + ".bias", module.bias)

            input_scale = getattr(module, "input_scale", None)
            input_offset = getattr(module, "input_offset", None)
            if input_scale is not None:
                self.write_tensor(prefix + ".input_scale", input_scale.to(torch.float32))
            if input_offset is not None and torch.any(input_offset != 0):
                self.write_tensor(
                    prefix + ".input_zero_point",
                    input_offset,
                )

    def on_w8a8_dynamic_per_channel(self, prefix: str, module: qir.W8A8DynamicPerChannelFakeQuantLinear):
        with torch.device(module.weight.device):
            weight = getattr(module, "weight")
            weight_scale = getattr(module, "weight_scale", None)
            weight_offset = getattr(module, "weight_offset", None)
            if weight_scale is None:
                raise ValueError(
                    "compressed_tensors export: module=%r prefix=%r: missing weight_scale"
                    % (type(module).__name__, prefix)
                )

            # vLLM ChannelQuantScaleParameter expects per-channel scales as (N, 1), not (N,).
            ws = weight_scale
            if ws.dim() == 1:
                ws = ws.unsqueeze(-1)

            self.write_tensor(prefix + ".weight", weight.to(torch.int8))
            self.write_tensor(prefix + ".weight_scale", ws)
            if weight_offset is not None and torch.any(weight_offset != 0):
                self.write_tensor(
                    prefix + ".weight_zero_point",
                    weight_offset,
                )

            if getattr(module, "bias", None) is not None:
                self.write_tensor(prefix + ".bias", module.bias)

    def on_float_linear(self, prefix: str, module: nn.Linear):
        return self.on_float_module(prefix, module)

    def on_float_module(self, prefix: str, module: nn.Module):
        for name, param in module.named_parameters(recurse=False, prefix=prefix):
            self.write_tensor(name, param.detach())

    # -------------------------------------------------------------------------
    # Writer helpers (used by QIR handlers)
    # -------------------------------------------------------------------------
    def write_tensor(self, key: str, tensor: torch.Tensor):
        self.safetensors_writer.write(key, tensor)

    def _normalize_channel_scale(self, t: torch.Tensor) -> torch.Tensor:
        """Per-channel tensors as (N, 1) where exporters expect 2D layout."""
        if t.dim() == 1:
            return t.unsqueeze(-1)
        return t

    @staticmethod
    def _tensor_key(prefix: str, suffix: str) -> str:
        return f"{prefix}.{suffix}"

    # -------------------------------------------------------------------------
    # HF-side files & config.json (post_run)
    # -------------------------------------------------------------------------
    def _copy_hf_files(self, input_path, output_path):
        for file in os.listdir(input_path):
            if not any(file.endswith(subfix) for subfix in _HF_COPY_SUFFIXES):
                continue

            if any(file.endswith(subfix) for subfix in _HF_SKIP_SUFFIXES):
                continue

            ori_file = os.path.join(input_path, file)
            dest_file = os.path.join(output_path, file)
            safe_copy_file(src_path=ori_file, dest_path=dest_file)
            os.chmod(dest_file, int("600", 8))

    def _ensure_config_json_exists(self, config_path: str) -> bool:
        if os.path.exists(config_path):
            return True

        src_model_path = getattr(self.adapter, "model_path", None)
        if isinstance(src_model_path, str):
            src_config_path = os.path.join(src_model_path, "config.json")
            if os.path.exists(src_config_path):
                safe_copy_file(src_path=src_config_path, dest_path=config_path)

        return os.path.exists(config_path)

    def _update_config_json(self, model: nn.Module):
        config_path = os.path.join(self.save_directory, "config.json")
        if not self._ensure_config_json_exists(config_path):
            raise FileNotFoundError(f"config.json not found under {self.save_directory}")

        config_path = get_valid_read_path(config_path)
        config_data = json_safe_load(config_path)
        if not isinstance(config_data, dict):
            raise ValueError("Invalid config.json content, expected dict")
        config_data[_QUANTIZATION_CONFIG_NAME] = self._build_quantization_config(model)

        write_path = get_valid_write_path(config_path, extensions=[".json"])
        json_safe_dump(config_data, write_path, indent=2)
        logger.info("Updated compressed-tensors quantization_config in %s", write_path)

    # -------------------------------------------------------------------------
    # quantization_config payload (ignore / config_groups / …)
    # -------------------------------------------------------------------------
    @staticmethod
    def _to_qscheme(q: QParam | QScheme) -> QScheme:
        return q.scheme if isinstance(q, QParam) else q

    @staticmethod
    def _extract_module_qparams(module: nn.Module) -> tuple[QParam, QParam] | None:
        """
        Generic extractor for quantized linear-like modules.
        """
        candidates = (
            ("w_q_param", "x_q_param"),
        )
        for w_attr, x_attr in candidates:
            if hasattr(module, w_attr) and hasattr(module, x_attr):
                return getattr(module, w_attr), getattr(module, x_attr)
        return None

    @staticmethod
    def _module_prefix_from_tensor_key(tensor_key: str) -> str | None:
        # Prefer explicit weight key to avoid matching scales/aux tensors first.
        if tensor_key.endswith(".weight"):
            return tensor_key[: -len(".weight")]
        if "." not in tensor_key:
            return None
        return tensor_key.rsplit(".", 1)[0]

    @staticmethod
    def _compress_module_targets_to_regex(module_names: List[str]) -> List[str]:
        """
        将具体模块名压缩为正则字符串，供 vLLM / compressed-tensors ``ignore`` / targets 使用。

        设计目标：
        1. 通过前缀树保留层级依赖，避免无效交叉组合；
        2. 同一前缀下出现的 **数字层索引仅枚举实际层号**（如 ``(?:1|2|6|7)``），
           **不使用** ``\\d+``，以免把未量化的层错误扩大到全部层；
        3. 输出整行锚定正则；带 ``re:`` 前缀以符合 vLLM 对正则类 ignore 的解析约定。
        """
        cleaned_names = sorted({name.strip() for name in module_names if isinstance(name, str) and name.strip()})
        if not cleaned_names:
            return []

        trie: Dict[str, Any] = {}
        for name in cleaned_names:
            node = trie
            for token in name.split("."):
                node = node.setdefault(token, {})

        def _signature(node: Dict[str, Any]) -> str:
            if not node:
                return "#"
            items = []
            for token in sorted(node.keys()):
                items.append(f"{token}:{_signature(node[token])}")
            return "|".join(items)

        def _token_pattern(tokens: List[str]) -> str:
            # 数字层索引：严格枚举 msmodelslim 实际保留为 FP 的层，避免 \\d+ 误匹配其它层。
            if all(token.isdigit() for token in tokens):
                nums = sorted({int(t) for t in tokens})
                alt = "|".join(str(n) for n in nums)
                return f"(?:{alt})"
            escaped = [re.escape(token) for token in sorted(tokens)]
            if len(escaped) == 1:
                return escaped[0]
            return f"(?:{'|'.join(escaped)})"

        def _emit(node: Dict[str, Any]) -> str:
            if not node:
                return ""

            groups: Dict[str, List[str]] = {}
            child_by_signature: Dict[str, Dict[str, Any]] = {}
            for token, child in node.items():
                sig = _signature(child)
                groups.setdefault(sig, []).append(token)
                child_by_signature[sig] = child

            parts: List[str] = []
            for sig, tokens in groups.items():
                token_part = _token_pattern(tokens)
                child = child_by_signature[sig]
                suffix = _emit(child)
                if suffix:
                    parts.append(f"{token_part}\\.{suffix}")
                else:
                    parts.append(token_part)

            if len(parts) == 1:
                return parts[0]
            return f"(?:{'|'.join(sorted(parts))})"

        regex_body = _emit(trie)
        if not regex_body:
            return []
        # vLLM：仅当 ignore 项以 ``re:`` 开头时才按正则匹配（见 compressed_tensors/utils.py）。
        return [f"re:^{regex_body}$"]

    @staticmethod
    def _unquantized_linear_module_names(model: nn.Module) -> List[str]:
        names: List[str] = []
        for name, m in model.named_modules():
            if not name:
                continue
            if isinstance(m, nn.Linear) and not isinstance(m, qir.AutoFakeQuantLinear):
                names.append(name)
        return names

    def _find_first_quant_qparams(self, model: nn.Module) -> tuple[QParam, QParam] | None:
        for _, sub_module in model.named_modules():
            if isinstance(sub_module, qir.AutoFakeQuantLinear):
                qparams = self._extract_module_qparams(sub_module)
                if qparams is not None:
                    return qparams
        return None

    def _build_default_group_config(self, model: nn.Module) -> Dict[str, Any] | None:
        qparams = self._find_first_quant_qparams(model)
        if qparams is None:
            return None

        weight_q, input_q = qparams
        weight_scheme = self._to_qscheme(weight_q)
        group_size = None
        if weight_scheme.scope == QScope.PER_GROUP:
            ext = getattr(weight_q, "ext", None)
            if isinstance(ext, dict):
                group_size = ext.get("group_size")

        weights = self._build_default_weights(weight_q, group_size=group_size)
        input_activations = self._build_default_input_activations(input_q)
        w_dtype = weight_scheme.dtype
        in_dtype = self._to_qscheme(input_q).dtype
        group_fmt = _compression_format_for_qdtype(w_dtype, in_dtype)
        return {
            "group_0": {
                "format": group_fmt,
                "targets": list(self._CT_TARGETS),
                "weights": weights,
                "input_activations": input_activations,
                "output_activations": None,
            }
        }

    def _quantization_config_body(self, model: nn.Module) -> Dict[str, Any]:
        # 目前仅支持单一量化格式，混合量化格式不支持
        ignore_names = sorted(set(self._CT_IGNORE) | set(self._unquantized_linear_module_names(model)))
        ignore = self._compress_module_targets_to_regex(ignore_names)
        if not self._config_groups:
            default_groups = self._build_default_group_config(model)
            if default_groups is not None:
                self._config_groups = default_groups

        g0 = self._config_groups.get("group_0") if self._config_groups else None
        if not isinstance(g0, dict) or "format" not in g0:
            raise ValueError(
                "compressed_tensors: no quantization config groups found; "
                "ensure the model contains at least one quantizable linear with w_q_param and x_q_param "
                "or call update_config_group before export"
            )

        return {
            "format": g0["format"],
            "quantization_status": "compressed",
            "global_compression_ratio": None,
            "kv_cache_scheme": None,
            "ignore": ignore,  
            "config_groups": self._config_groups,
        }
    

    def _build_quantization_config(self, model: nn.Module) -> Dict[str, Any]:
        qconfig_data = self._quantization_config_body(model)
        return {
            _COMPRESSION_VERSION_NAME: self._CT_COMPRESSION_VERSION,
            _QUANTIZATION_METHOD_NAME: _QUANTIZATION_METHOD_VALUE,
            _SPARSITY_CONFIG_NAME: {},
            _TRANSFORM_CONFIG_NAME: {},
            **qconfig_data,
        }

    def update_config_group(
        self,
        *,
        group_format: str,
        targets: List[str],
        weights: Dict[str, Any],
        input_activations: Dict[str, Any],
        output_activations: Any,
    ) -> None:
        if not self._config_groups:
            self._config_groups = self._build_default_config_groups(
                group_format=group_format,
                targets=targets,
                weights=weights,
                input_activations=input_activations,
                output_activations=output_activations,
            )
            return

        for group in self._config_groups.values():
            if not isinstance(group, dict):
                continue
            group["format"] = group_format
            group["targets"] = copy.deepcopy(targets)
            group["weights"] = copy.deepcopy(weights)
            group["input_activations"] = copy.deepcopy(input_activations)
            group["output_activations"] = copy.deepcopy(output_activations)

    def _build_default_config_groups(
        self,
        *,
        group_format: str,
        targets: List[str],
        weights: Dict[str, Any],
        input_activations: Dict[str, Any],
        output_activations: Any,
    ) -> Dict[str, Any]:
        return {
            "group_0": {
                "format": group_format,
                "targets": copy.deepcopy(targets),
                "weights": copy.deepcopy(weights),
                "input_activations": copy.deepcopy(input_activations),
                "output_activations": copy.deepcopy(output_activations),
            }
        }

    # -------------------------------------------------------------------------
    # QParam / QScheme → compressed-tensors schema
    # -------------------------------------------------------------------------
    @staticmethod
    def _qdtype_to_ct_num_bits_and_type(dtype: QDType) -> tuple[int, str]:
        """QDType → compressed-tensors QuantizationArgs 的 num_bits 与 type（int/float），权重/激活共用。"""
        if dtype == QDType.INT8:
            return 8, "int"
        if dtype == QDType.INT4:
            return 4, "int"
        if dtype == QDType.FLOAT:
            return 16, "float"
        if dtype == QDType.FP8_E4M3:
            return 8, "float"
        if dtype in (QDType.MXFP8, QDType.MXFP4):
            return 8, "float"
        if dtype == QDType.PLACEHOLDER:
            raise ValueError("QDType.PLACEHOLDER cannot be exported to compressed-tensors")
        raise ValueError("Unsupported QDType for compressed-tensors: %s" % (dtype,))

    @staticmethod
    def _qscope_to_ct_strategy(scope: QScope) -> str:
        mapping = {
            QScope.PER_TENSOR: "tensor",
            QScope.PER_CHANNEL: "channel",
            QScope.PER_GROUP: "group",
            QScope.PER_BLOCK: "block",
            QScope.PER_TOKEN: "token",
            QScope.PER_HEAD: "attn_head",
        }
        if scope not in mapping:
            raise ValueError("Unsupported QScope for compressed-tensors strategy: %s" % (scope,))
        return mapping[scope]

    @staticmethod
    def _qscope_to_ct_input_activation_dynamic(scope: QScope) -> bool:
        mapping = {
            QScope.PER_TENSOR: False,
            QScope.PER_CHANNEL: False,
            QScope.PER_GROUP: False,
            QScope.PER_BLOCK: True,
            QScope.PER_TOKEN: True,
            QScope.PER_HEAD: False,
        }
        if scope not in mapping:
            raise ValueError(
                "Unsupported QScope for compressed-tensors input activation dynamic: %s" % (scope,)
            )
        return mapping[scope]

    def _build_default_weights(
        self,
        weight_q_param: QParam,
        *,
        group_size: int | None = None,
        dynamic: bool = False,
    ) -> Dict[str, Any]:
        """
        symmetric / strategy / num_bits / type 来自 qparam；权重多为per-channel量化，dynamic 恒为 False
        """
        scheme = self._to_qscheme(weight_q_param)
        num_bits, type_str = self._qdtype_to_ct_num_bits_and_type(scheme.dtype)
        strategy = self._qscope_to_ct_strategy(scheme.scope)
        gs = group_size if scheme.scope == QScope.PER_GROUP else None
        return {
            "num_bits": num_bits,
            "type": type_str,
            "symmetric": scheme.symmetric,
            "strategy": strategy,
            "dynamic": dynamic,
            "group_size": None if gs is None else gs,
            "actorder": None,
            "block_structure": None,
            "observer": "mse",
            "observer_kwargs": {},
        }

    def _build_default_input_activations(
        self,
        input_q_param: QParam,
        *,
        group_size: int | None = None,
    ) -> Dict[str, Any]:
        scheme = self._to_qscheme(input_q_param)
        num_bits, type_str = self._qdtype_to_ct_num_bits_and_type(scheme.dtype)
        strategy = self._qscope_to_ct_strategy(scheme.scope)
        dynamic = self._qscope_to_ct_input_activation_dynamic(scheme.scope)
        gs = group_size if scheme.scope == QScope.PER_GROUP else None
        return {
            "num_bits": num_bits,
            "type": type_str,
            "symmetric": scheme.symmetric,
            "strategy": strategy,
            "dynamic": dynamic,
            "group_size": None if gs is None else gs,
            "actorder": None,
            "block_structure": None,
            "observer": None,
            "observer_kwargs": {},
        }


__all__ = [
    "CompressedTensorsQuantFormatConfig",
    "CompressedTensorsQuantFormat",
]
