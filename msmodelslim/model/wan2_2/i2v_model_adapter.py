#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.
Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.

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

import logging
from typing import Dict, List, Literal

import torch.nn as nn
from pydantic import BaseModel, ConfigDict, ValidationError

from msmodelslim.core.const import DeviceType
from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VlmCalibSample
from msmodelslim.utils.exception import SchemaValidateError

from .base_model_adapter import Wan2_2BaseModelAdapter


class Wan2_2I2VModelAdapter(Wan2_2BaseModelAdapter):
    """Wan2.2 image-to-video model adapter (Wan2.2-I2V-A14B)."""

    scene_task = "i2v-A14B"

    class Wan2_2I2VInferenceConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")
        size: str | None = "1280*720"
        frame_num: int | None = 81
        sample_shift: float | None = 5.0
        sample_solver: Literal["unipc", "dpm++"] | None = "unipc"
        sample_steps: int | None = 40
        sample_guide_scale: float | tuple[float, float] | None = (3.5, 3.5)
        base_seed: int | None = None
        offload_model: bool | None = None
        task: str | None = "i2v-A14B"
        convert_model_dtype: bool | None = None

    def validate_calib_samples(self, samples: List[VlmCalibSample]) -> List[VlmCalibSample]:
        for idx, sample in enumerate(samples):
            if not isinstance(sample.text, str) or not sample.text.strip():
                raise SchemaValidateError(
                    f"wan2_2 i2v sample[{idx}] requires non-empty text",
                    action="Provide text in dataset entries.",
                )
            if not isinstance(sample.image, str) or not sample.image.strip():
                raise SchemaValidateError(
                    f"wan2_2 i2v sample[{idx}] requires image",
                    action="Provide image path in dataset entries for I2V calibration.",
                )
        return samples

    def build_inference_config(self, raw_config: object) -> Wan2_2I2VInferenceConfig:
        raw = raw_config or {}
        if not isinstance(raw, dict):
            raise SchemaValidateError(f"inference_config must be dict, got {type(raw)}")
        if "task" in raw and raw["task"] != self.scene_task:
            raise SchemaValidateError(
                f"task {raw['task']!r} does not match this adapter "
                f"(expected {self.scene_task!r}). "
                "Use model_type Wan2.2-I2V-A14B instead of setting task in YAML.",
            )
        try:
            return self.Wan2_2I2VInferenceConfig.model_validate(raw)
        except ValidationError as e:
            raise SchemaValidateError(
                f"invalid inference_config for {self.model_type}: {e}",
            ) from e

    def init_model(self, device: DeviceType = DeviceType.NPU) -> Dict[str, nn.Module]:
        _ = device
        self._load_pipeline()
        experts = {
            "low_noise_model": self.low_noise_model,
            "high_noise_model": self.high_noise_model,
        }
        self._bind_expert_sub_adapters(experts)
        return experts

    def quantization_context(self):
        return self._quantization_context_with_no_sync(self.low_noise_model, self.high_noise_model)

    def _generate_video(self, prompt, image_path, inference_config) -> None:
        from wan.configs import MAX_AREA_CONFIGS
        from PIL import Image

        # I2V 由数据集提供图像输入；空值会在 validate_calib_samples 阶段被拦截。
        img = Image.open(image_path).convert("RGB")
        self.wan_i2v.generate(
            prompt,
            img,
            max_area=MAX_AREA_CONFIGS[self._runtime_value(inference_config, "size")],
            frame_num=self._runtime_value(inference_config, "frame_num"),
            shift=self._runtime_value(inference_config, "sample_shift"),
            sample_solver=self._runtime_value(inference_config, "sample_solver"),
            sampling_steps=self._runtime_value(inference_config, "sample_steps"),
            guide_scale=self._runtime_value(inference_config, "sample_guide_scale"),
            seed=self._runtime_value(inference_config, "base_seed"),
            offload_model=self._runtime_value(inference_config, "offload_model"),
        )

    def _build_wan_pipeline(self, args, cfg, device, rank) -> None:
        import wan

        logging.info("Creating WanI2V pipeline.")
        self.wan_i2v = wan.WanI2V(
            config=cfg,
            checkpoint_dir=args.ckpt_dir,
            quant_dit_path=args.quant_dit_path,
            device_id=device,
            rank=rank,
            t5_cpu=args.t5_cpu,
            convert_model_dtype=args.convert_model_dtype,
        )

        self.low_noise_model = self.wan_i2v.low_noise_model
        self.high_noise_model = self.wan_i2v.high_noise_model
        self._setup_wan_dit_runtime(
            args,
            self.low_noise_model,
            self.high_noise_model,
            dual_i2v=True,
        )
