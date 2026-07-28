#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
最小 VLM 推理 + 可暂停 forward 示例。

用法（worktree 根目录）:
  PYTHONPATH=. python lab_practice/pausable_forward_vlm_minimal.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from msmodelslim.core.runner.pausable_forward import pausable_forward  # noqa: E402


class FakeVisionBlock(nn.Module):
    def forward(self, pixel_values, grid_thw=None):
        batch = pixel_values.shape[0]
        return torch.ones(batch, 4, 8), [torch.zeros(batch, 8)]


class FakeDecoderLayer(nn.Module):
    def forward(self, hidden_states, **kwargs):
        return hidden_states + 0.1


class FakeLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([FakeDecoderLayer(), FakeDecoderLayer()])

    def forward(self, inputs_embeds, **kwargs):
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden, **kwargs)
        return hidden


class FakeQwen3VLModel(nn.Module):
    """结构类似 Qwen3-VL：visual + language_model，forward 接受 batch kwargs。"""

    def __init__(self):
        super().__init__()
        self.visual = FakeVisionBlock()
        self.language_model = FakeLanguageModel()
        self.embed = nn.Embedding(128, 8)

    def get_image_features(self, pixel_values, image_grid_thw):
        embeds, deepstack = self.visual(pixel_values, grid_thw=image_grid_thw)
        return type("VisionOut", (), {"pooler_output": embeds, "deepstack_features": deepstack})()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        pixel_values=None,
        image_grid_thw=None,
        use_cache=False,
        **kwargs,
    ):
        inputs_embeds = self.embed(input_ids)
        if pixel_values is not None:
            vision = self.get_image_features(pixel_values, image_grid_thw)
            inputs_embeds = inputs_embeds + vision.pooler_output.mean()
        return self.language_model(inputs_embeds=inputs_embeds, use_cache=use_cache)


def main() -> None:
    model = FakeQwen3VLModel()
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "attention_mask": torch.ones(1, 4),
        "pixel_values": torch.randn(1, 3, 8, 8),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "use_cache": False,
    }

    names: list[str] = []

    gen = pausable_forward(model, forward_kwargs=batch, pause_at=["visual", FakeDecoderLayer])
    try:
        while True:
            req = next(gen)
            names.append(req.name)
            out = req.module(*req.args, **req.kwargs)
            gen.send(out)
    except StopIteration:
        pass

    print("pause points:", names)
    if names[0] != "visual":
        raise SystemExit(f"expected first pause at visual, got {names[0]!r}")
    if not any(n.startswith("language_model.layers.") for n in names):
        raise SystemExit(f"expected language_model.layers.* pause, got {names!r}")
    print("OK — native model.forward ran in background with pauses")


if __name__ == "__main__":
    main()
