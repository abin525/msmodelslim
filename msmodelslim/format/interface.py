#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, Type

from torch import nn


class IFormat(ABC):
    """
    量化模型落盘格式协议。

    保存会话按固定生命周期驱动（参见
    :class:`~msmodelslim.processor.save.processor.QuantSaveProcessor`）：

    1. ``prepare_export`` — 遍历前调用一次（``pre_run``）
    2. ``process_module_tensors`` — 每访问一棵子树调用一次（``postprocess``）
    3. ``finalize_export`` — 遍历结束后调用一次（``post_run``）
    4. ``merge_ranks`` — 可选，仅当 ``support_distributed()`` 为真时执行

    实现类应将 **逐模块张量 I/O**（步骤 2，及步骤 3 前半段）与
    **全模型元数据**（步骤 3 后半段）分离。全局描述（如
    ``quantization_config``）不得在步骤 2 中写入。
    """

    def prepare_export(self) -> None:
        """
        导出开始前的单次初始化。

        典型职责：打开 safetensors/JSON writer、重置 ``processed_modules``、
        构建模块处理映射表（通常通过调用 :meth:`build_module_handler_map`）。
        不得在此遍历模型或写入 checkpoint 张量。

        由保存处理器的 ``pre_run`` 钩子调用。
        """
        ...

    @abstractmethod
    def build_module_handler_map(
            self,
    ) -> Dict[Type[nn.Module], Callable[[str, nn.Module], None]]:
        """
        构建从具体 ``nn.Module`` 类型到写入函数的派发映射表。

        每个处理函数接收 ``(prefix, module)``：``prefix`` 为模块在模型树中的
        点分名称，负责将该叶子节点的张量（及格式相关的侧车字段）写入
        :meth:`prepare_export` 中打开的 writer。

        查找顺序：先精确匹配 ``type(module)``，再回退到以 ``nn.Module`` 为键的
        默认项（若存在）。未映射的类型将被跳过。

        通常在 :meth:`prepare_export` 中调用；若映射表需重建可再次调用。
        """
        ...

    @abstractmethod
    def support_distributed(self) -> bool:
        """
        该格式是否支持分布式训练下的导出及分片合并。

        若为 ``True``，且进程组已初始化，保存处理器会在 :meth:`finalize_export`
        之后调用 :meth:`merge_ranks`。若为 ``False``，则假定每个 rank 产出完整、
        可独立加载的制品（或不支持分布式导出）。
        """
        ...

    @abstractmethod
    def process_module_tensors(self, prefix: str, module: nn.Module) -> None:
        """
        导出以 ``module`` 为根的一棵子树内的张量。

        ``prefix`` 为本次访问的点分模块名（例如 ``"model.layers.0"``）。
        实现通常通过 :class:`~msmodelslim.format.base.QuantFormatBase` 遍历
        子模块，并对量化 QIR 叶子、Wrapper 及回退的浮点模块调用对应 handler。

        **职责范围：** 逐模块的 weight、scale、zero_point 等张量侧车数据。
        **不在此处理：** 全模型元数据（例如 ``config.json`` 中的
        ``quantization_config``、索引清单、rank 合并逻辑等），这些属于
        :meth:`finalize_export` 或 :meth:`merge_ranks`。

        由保存处理器的 ``postprocess`` 钩子反复调用。
        """
        ...

    @abstractmethod
    def finalize_export(self, model: nn.Module) -> None:
        """
        所有子树处理完成后的收尾导出。

        典型职责：刷新并关闭 :meth:`prepare_export` 中打开的 writer；从
        ``ExportContext.source_model_path`` 拷贝 Hugging Face 伴生文件；写入或
        补丁全模型描述文件（例如 ``config.json``、``quantization_config``）。

        子类重写时应先通过 ``super().finalize_export(model)`` 关闭 I/O 资源，
        再写入元数据。

        ``model`` 为完整的量化 ``nn.Module``；当描述信息需从运行时状态反推
        （而非单个叶子 handler）时使用。

        由保存处理器的 ``post_run`` 钩子调用一次。
        """
        ...

    def merge_ranks(self) -> None:
        """
        将各 rank 的导出制品合并为单一可加载 checkpoint。

        仅当 :meth:`support_distributed` 返回 ``True`` 且分布式已初始化时调用。
        实现可汇总 ``ExportContext.save_directory`` 下的 safetensors 分片、
        JSON 描述文件或其他 rank 本地文件。

        默认为空操作；不支持多 rank 导出的格式可保持不实现。
        """
        ...


__all__ = ["IFormat"]
