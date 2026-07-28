#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Diagnose Qwen3-Omni visual ReplaceOutput shapes under PausableForward."""

from pathlib import Path

import torch

from msmodelslim.core.const import DeviceType
from msmodelslim.core.runner.generated_run import (
    ForwardInvocation,
    GeneratedForwardBridge,
    TargetPlan,
)
from msmodelslim.model.qwen3_omni_moe.model_adapter import Qwen3OmniMoeThinkerModelAdapter
from msmodelslim.utils.memory import register_device_alignment_hook, unregister_device_alignment_hook


class _Sample:
    def __init__(self):
        self.text = "What are the elements can you see and hear in these medias."
        self.image = None
        self.audio = None
        self.video = None
        calib_root = Path("/home/hongchuan/msmodelslim/msmodelslim/lab_calib/calibVideos")
        for path in sorted(calib_root.rglob("*")):
            suffix = path.suffix.lower()
            if suffix == ".mp4":
                self.video = str(path)
                break
            if suffix == ".wav":
                self.audio = str(path)
            elif suffix in {".jpg", ".png", ".jpeg"}:
                self.image = str(path)
        print("sample media", self.video or self.audio or self.image)


def _summarize(obj, prefix="out"):
    if torch.is_tensor(obj):
        print(f"  {prefix}: Tensor {tuple(obj.shape)} {obj.dtype} {obj.device}")
        return
    if isinstance(obj, (tuple, list)):
        print(f"  {prefix}: {type(obj).__name__} len={len(obj)}")
        for idx, item in enumerate(obj):
            _summarize(item, f"{prefix}[{idx}]")
        return
    print(f"  {prefix}: {type(obj).__name__}")
    if hasattr(obj, "last_hidden_state"):
        _summarize(obj.last_hidden_state, prefix + ".last_hidden_state")


def main():
    adapter = Qwen3OmniMoeThinkerModelAdapter(
        "Qwen3-Omni-30B-A3B-Instruct",
        "/home/hongchuan/models/Qwen3-Omni-30B-A3B-Instruct-L6",
        trust_remote_code=True,
    )
    datas = adapter.handle_dataset([_Sample()], device=DeviceType.CPU)
    sample = datas[0]
    for key, value in sample.items():
        if torch.is_tensor(value):
            print(f"  {key}: {tuple(value.shape)} {value.dtype}")

    model = adapter.init_model(device=DeviceType.CPU)
    adapter._ensure_full_placeholder_layers(model)
    adapter._short_circuit_native_forward_tail(model)

    dtype = adapter.get_global_model_torch_dtype()
    keep = (
        "input_ids",
        "input_features",
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "attention_mask",
        "feature_attention_mask",
        "audio_feature_lengths",
        "position_ids",
        "use_audio_in_video",
        "video_second_per_grid",
    )
    fwd = {key: sample[key] for key in keep if key in sample and sample[key] is not None}
    fwd["use_cache"] = False
    for key, value in list(fwd.items()):
        if torch.is_tensor(value) and value.is_floating_point() and value.dtype != dtype:
            fwd[key] = value.to(dtype)

    dev = torch.device("npu:0")
    model.get_input_embeddings().to(dev)
    if hasattr(model, "audio_tower"):
        model.audio_tower.to(dev)
    model.visual.to(dev)
    for key, value in list(fwd.items()):
        if torch.is_tensor(value):
            fwd[key] = value.to(dev)

    bridge = GeneratedForwardBridge(
        ForwardInvocation(module=model, forward_kwargs=fwd),
        TargetPlan(
            stage="process",
            pause_at=["audio_tower", "visual"],
            branch="multimodal",
            wait_timeout_s=180.0,
            join_timeout_s=60.0,
        ),
    )
    iterator = iter(bridge)
    step = 0
    try:
        request = next(iterator)
        while True:
            name = request.name
            print(f"\n=== pause {step} {name} ===")
            args, kwargs = request.args, request.kwargs
            for idx, arg in enumerate(args):
                if torch.is_tensor(arg):
                    print(f"  arg{idx}: {tuple(arg.shape)} {arg.dtype} {arg.device}")
            for key, value in kwargs.items():
                if torch.is_tensor(value):
                    print(f"  {key}: {tuple(value.shape)} {value.dtype} {value.device}")

            request.module.to(dev)
            register_device_alignment_hook(
                request.module, with_kwargs=True, name=name, post_offload=True
            )
            with torch.no_grad():
                output = request.module(*args, **kwargs)
            _summarize(output)
            unregister_device_alignment_hook(request.module, name=name)
            request.module.to("cpu")
            request.module.to(dev)
            step += 1
            request = iterator.send(output)
    except StopIteration:
        print("\nFORWARD COMPLETED OK")
    except Exception as exc:  # noqa: BLE001 - diagnostic
        print(f"\nFORWARD FAILED: {type(exc).__name__}: {exc}")
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
