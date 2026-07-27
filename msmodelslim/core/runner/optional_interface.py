# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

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

from abc import ABC
from typing import Any, Sequence


class LayerWiseOffloadOptionalInterface(ABC):
    """
    Optional interface for customizing offload device in layer-wise runner.
    """

    def get_layer_wise_offload_device(self):
        """
        Return preferred offload device for layer-wise runner.

        Default implementation does nothing.
        """
        pass


class HeterogeneousScheduleOptionalInterface(ABC):
    """
    Optional interface for cross-sample heterogeneous target scheduling.

    Default GeneratedRunner behavior requires every calibration sample to reach
    the same TargetId at each barrier. Adapters that opt in may allow samples to
    pause on different next targets; RunGroup then cohorts lanes that share one
    target and picks the next cohort using a coarse phase order.
    """

    def allow_heterogeneous_schedule(self) -> bool:
        """Return True to enable same-target cohorting across divergent samples."""
        return False

    def get_target_phase_order(self) -> Sequence[str]:
        """
        Return coarse phase patterns (fnmatch against TargetId.path), earliest first.

        Required when :meth:`allow_heterogeneous_schedule` is True. Example::

            ("audio_tower", "visual", "model.layers.*")
        """
        raise NotImplementedError


class OutputPropagateOptionalInterface(ABC):
    """
    Optional per-target control of processor output propagation into ReplaceOutput.

    Default GeneratedRunner behavior replaces the paused block's native output with
    processor-forward results (``propagate=True``). Adapters may:

    - return False from :meth:`should_propagate_output` to Continue instead; or
    - reshape/filter values via :meth:`adapt_propagated_outputs` before replace.
    """

    def should_propagate_output(self, name: str) -> bool:
        """Return False to Continue (keep native worker forward) for ``name``."""
        _ = name
        return True

    def adapt_propagated_outputs(self, name: str, outputs: Sequence[Any]) -> Sequence[Any]:
        """Optionally rewrite processor outputs before ReplaceOutput."""
        _ = name
        return outputs
