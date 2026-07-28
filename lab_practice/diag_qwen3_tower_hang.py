#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Diagnose Qwen3-Omni tower pause / Continue vs ReplaceOutput / device state."""

from __future__ import annotations

import sys
import threading
import time
import traceback
from pathlib import Path

import torch

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.runner.generated_run import ForwardInvocation, GeneratedForwardBridge, TargetPlan
from msmodelslim.core.runner.run_protocol import Continue, ReplaceOutput
from msmodelslim.model.qwen3_omni_moe.model_adapter import Qwen3OmniMoeThinkerModelAdapter
from msmodelslim.processor import LoadProcessorConfig
from msmodelslim.processor.memory.load import LoadProcessor
from msmodelslim.processor.quant.linear import LinearProcessorConfig, LinearQuantProcessor
from msmodelslim.utils.memory import register_device_alignment_hook, unregister_device_alignment_hook


class _Sample:
    def __init__(self, video_only: bool = False):
        self.text = "Describe the media."
        self.image = None
        self.audio = None
        self.video = None
        root = Path("/home/hongchuan/msmodelslim/msmodelslim/lab_calib/calibVideos")
        for path in sorted(root.rglob("*")):
            suf = path.suffix.lower()
            if video_only and suf == ".mp4":
                self.video = str(path)
                break
            if not video_only:
                if suf == ".mp4":
                    self.video = str(path)
                elif suf == ".wav":
                    self.audio = str(path)
                elif suf in {".jpg", ".png", ".jpeg"}:
                    self.image = str(path)


def _device_tag(module: torch.nn.Module) -> str:
    try:
        return str(next(module.parameters()).device)
    except StopIteration:
        return "no-param"


def _summarize_output(obj, prefix="out") -> None:
    if torch.is_tensor(obj):
        print(f"  {prefix}: Tensor{tuple(obj.shape)} {obj.dtype} {obj.device}")
    elif isinstance(obj, (tuple, list)):
        print(f"  {prefix}: {type(obj).__name__}[{len(obj)}]")
        for i, x in enumerate(obj):
            _summarize_output(x, f"{prefix}[{i}]")
    elif hasattr(obj, "last_hidden_state"):
        _summarize_output(obj.last_hidden_state, prefix + ".last_hidden_state")
    else:
        print(f"  {prefix}: {type(obj).__name__}")


def _simulate_layer_wise_processors(model, name: str, module, args, kwargs, device: str):
    """Mirror LayerWiseRunner: load -> linear(data-free) -> offload."""
    print(f"  [proc] simulate layer-wise for {name!r} module={_device_tag(module)}")

    load_npu = LoadProcessor(model, LoadProcessorConfig(device=device, mode="load", post_offload=True))
    load_cpu = LoadProcessor(model, LoadProcessorConfig(device="cpu", mode="offload", cleanup=False))
    lq = LinearQuantProcessor(
        model,
        LinearProcessorConfig(
            qconfig={
                "act": {"scope": "per_tensor", "dtype": "int8", "symmetric": True, "method": "minmax"},
                "weight": {"scope": "per_channel", "dtype": "int8", "symmetric": True, "method": "minmax"},
            },
            include=["*"],
            exclude=["*audio_tower*", "*visual*", "*experts*", "*mlp.gate*"],
        ),
    )
    req = BatchProcessRequest(name=name, module=module, datas=[(args, dict(kwargs))], outputs=None)
    for proc in (load_npu, lq, load_cpu):
        proc.preprocess(req)
        proc.process(req)
        proc.postprocess(req)
    print(f"  [proc] after chain module={_device_tag(module)} outputs={req.outputs!r}")
    return req


def _worker_forward_after_continue(
    module,
    args,
    kwargs,
    *,
    label: str,
    reload_npu: bool,
    device: torch.device,
) -> None:
    if reload_npu:
        module.to(device)
    print(f"  [{label}] before worker fwd module={_device_tag(module)}")
    t0 = time.monotonic()
    try:
        with torch.no_grad():
            out = module(*args, **kwargs)
        dt = time.monotonic() - t0
        print(f"  [{label}] worker fwd OK in {dt:.2f}s")
        _summarize_output(out)
    except Exception as exc:  # noqa: BLE001
        dt = time.monotonic() - t0
        print(f"  [{label}] worker fwd FAIL in {dt:.2f}s: {type(exc).__name__}: {exc}")


def run_bridge_scenario(
    *,
    scenario: str,
    pause_at,
    video_only: bool,
    decision_mode: str,
    join_timeout_s: float = 180.0,
) -> None:
    print(f"\n{'=' * 72}\nSCENARIO: {scenario}\n{'=' * 72}")
    adapter = Qwen3OmniMoeThinkerModelAdapter(
        "Qwen3-Omni-30B-A3B-Instruct",
        "/home/hongchuan/models/Qwen3-Omni-30B-A3B-Instruct-L6",
        trust_remote_code=True,
    )
    sample = _Sample(video_only=video_only)
    datas = adapter.handle_dataset([sample], device=DeviceType.CPU)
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
    fwd = {k: datas[0][k] for k in keep if k in datas[0] and datas[0][k] is not None}
    fwd["use_cache"] = False
    for k, v in list(fwd.items()):
        if torch.is_tensor(v) and v.is_floating_point() and v.dtype != dtype:
            fwd[k] = v.to(dtype)

    dev = torch.device("npu:0")
    model.get_input_embeddings().to(dev)
    if hasattr(model, "audio_tower"):
        model.audio_tower.to(dev)
    model.visual.to(dev)
    for k, v in list(fwd.items()):
        if torch.is_tensor(v):
            fwd[k] = v.to(dev)

    bridge = GeneratedForwardBridge(
        ForwardInvocation(module=model, forward_kwargs=fwd),
        TargetPlan(
            stage="process",
            pause_at=pause_at,
            branch="multimodal",
            wait_timeout_s=180.0,
            join_timeout_s=join_timeout_s,
        ),
    )
    it = iter(bridge)
    step = 0
    t_start = time.monotonic()
    try:
        req = next(it)
        while True:
            name = req.name
            elapsed = time.monotonic() - t_start
            print(f"\n--- pause #{step} {name} (+{elapsed:.1f}s) module={_device_tag(req.module)} ---")
            args, kwargs = req.args, req.kwargs
            for i, a in enumerate(args):
                if torch.is_tensor(a):
                    print(f"  arg{i}: {tuple(a.shape)} {a.dtype} {a.device}")

            proc_req = _simulate_layer_wise_processors(model, name, req.module, args, kwargs, "npu:0")

            if decision_mode == "continue":
                decision = Continue()
                main_out = None
            elif decision_mode == "replace_if_outputs":
                if proc_req.outputs is None:
                    decision = Continue()
                    main_out = None
                    print("  [runner] outputs is None -> Continue (same as GeneratedRunner propagate=True)")
                else:
                    decision = ReplaceOutput(proc_req.outputs[0])
                    main_out = proc_req.outputs[0]
            elif decision_mode == "replace_main_forward":
                req.module.to(dev)
                register_device_alignment_hook(req.module, with_kwargs=True, name=name, post_offload=True)
                with torch.no_grad():
                    main_out = req.module(*args, **kwargs)
                unregister_device_alignment_hook(req.module, name=name)
                req.module.to("cpu")
                decision = ReplaceOutput(main_out)
                _summarize_output(main_out, "main_fwd")
            else:
                raise ValueError(decision_mode)

            if isinstance(decision, Continue):
                # what worker will do after Continue when module was offloaded
                _worker_forward_after_continue(
                    req.module, args, kwargs, label="post-Continue", reload_npu=False, device=dev
                )
                _worker_forward_after_continue(
                    req.module, args, kwargs, label="post-Continue+reload", reload_npu=True, device=dev
                )

            step += 1
            t0 = time.monotonic()
            req = bridge.send_decision(decision)
            print(f"  resumed next pause in {time.monotonic() - t0:.2f}s")
    except StopIteration:
        print(f"\nFORWARD COMPLETED in {time.monotonic() - t_start:.1f}s")
    except Exception as exc:  # noqa: BLE001
        print(f"\nFORWARD FAILED after {time.monotonic() - t_start:.1f}s")
        print(f"  {type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        t0 = time.monotonic()
        bridge.close()
        print(f"bridge.close() in {time.monotonic() - t0:.2f}s")


def main() -> None:
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeThinkerTextDecoderLayer,
    )

    run_bridge_scenario(
        scenario="A: tower pause + runner-equivalent Continue (outputs None)",
        pause_at=["audio_tower", "visual"],
        video_only=False,
        decision_mode="replace_if_outputs",
    )
    run_bridge_scenario(
        scenario="B: tower pause + explicit ReplaceOutput(main forward)",
        pause_at=["audio_tower", "visual"],
        video_only=False,
        decision_mode="replace_main_forward",
    )
    run_bridge_scenario(
        scenario="C: decoder-only pause (towers unpaused in worker)",
        pause_at=[Qwen3OmniMoeThinkerTextDecoderLayer],
        video_only=False,
        decision_mode="replace_if_outputs",
        join_timeout_s=300.0,
    )
    if "--quick" not in sys.argv:
        run_bridge_scenario(
            scenario="D: video-only calib + ReplaceOutput(main forward)",
            pause_at=["audio_tower", "visual"],
            video_only=True,
            decision_mode="replace_main_forward",
        )


if __name__ == "__main__":
    main()
