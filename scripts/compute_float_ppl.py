#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
计算浮点模型的 PPL 基线。

用法:
    python scripts/compute_float_ppl.py --model_path /home/data/Qwen3-32B \
        --model_type Qwen3-32B --dataset mix_calib.jsonl --save_dir /path/to/float_ppl
"""

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from msmodelslim.utils.logging import get_logger


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Compute float model PPL baseline")
    parser.add_argument("--model_path", required=True, help="Model path")
    parser.add_argument("--model_type", required=True, help="Model type (e.g. Qwen3-32B)")
    parser.add_argument("--dataset", required=True, help="Calibration dataset (jsonl)")
    parser.add_argument("--save_dir", default="./float_ppl", help="Output directory")
    parser.add_argument("--device", default="npu:4", help="Device for computation")
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    logits_dir = save_dir / "logits"
    logits_dir.mkdir(parents=True, exist_ok=True)

    # Load model adapter via PluginModelFactory (same as CLI)
    from msmodelslim.model import PluginModelFactory
    from msmodelslim.core.runner.pipeline_interface import PipelineInterface as PIPipeline
    from msmodelslim.core.const import DeviceType

    # Parse device indices: "npu:4,5,6,7" -> [4, 5, 6, 7]
    dev_parts = args.device.split(":")
    dev_type_str = dev_parts[0]
    dev_type = DeviceType.NPU if dev_type_str == "npu" else DeviceType.CPU

    if dev_type == DeviceType.NPU and len(dev_parts) > 1:
        device_indices = [int(i) for i in dev_parts[1].split(",")]
        # Set visible devices so device_map="auto" only uses specified NPUs.
        # After this, physical 4,5,6,7 are remapped to logical 0,1,2,3.
        import os
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(i) for i in device_indices)
        primary_device = "npu:0"
    else:
        primary_device = args.device if dev_type == DeviceType.NPU else "cpu"
        device_indices = None

    if dev_type == DeviceType.NPU:
        torch.npu.set_device(primary_device)

    model_factory = PluginModelFactory()
    adapter: PIPipeline = model_factory.create(
        model_type=args.model_type,
        model_path=Path(args.model_path),
        trust_remote_code=True,
    )
    # init_model uses device_map="auto", now it only sees user-specified NPUs
    model = adapter.init_model(device=dev_type)
    model.eval()
    model_device = next(model.parameters()).device
    get_logger().info("Model loaded, primary params on %s", model_device)

    # Load and tokenize calibration data
    calib_list = []
    with open(args.dataset) as f:
        for line in f:
            item = json.loads(line)
            # Support common JSONL keys for text input
            for key in ("inputs_pretokenized", "text", "input", "content", "prompt"):
                if key in item:
                    calib_list.append(item[key])
                    break
            else:
                # Fallback: use the first string value found
                for v in item.values():
                    if isinstance(v, str):
                        calib_list.append(v)
                        break

    tokenized_data = adapter.handle_dataset(calib_list, device=dev_type)
    get_logger().info("Loaded %d calibration samples", len(tokenized_data))

    # Determine the actual device the model is on
    model_device = next(model.parameters()).device
    get_logger().info("Model is on device: %s", model_device)

    # Run forward and compute PPL directly
    total_loss = 0.0
    total_tokens = 0
    loss_fct = torch.nn.CrossEntropyLoss()

    for idx, item in enumerate(tqdm(tokenized_data, desc="Forward")):
        if isinstance(item, (tuple, list)):
            input_ids, attention_mask = item[0], item[1] if len(item) > 1 else None
        elif isinstance(item, dict):
            input_ids = item.get("input_ids")
            attention_mask = item.get("attention_mask")
        else:
            input_ids = item
            attention_mask = None

        # Move inputs to the model's device
        input_ids = input_ids.to(model_device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(model_device)
        # Forward pass
        kwargs = {"input_ids": input_ids}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        outputs = model(**kwargs)
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]

        # Shift labels: predict next token
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()

        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        num_tokens = shift_labels.numel()
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens

        print(f"  sample {idx}: loss={loss.item():.4f}, tokens={num_tokens}")

    avg_loss = total_loss / total_tokens
    ppl = torch.exp(torch.tensor(avg_loss)).item()
    print(f"\n  ========================================")
    print(f"  [Float PPL] 平均 loss = {avg_loss:.4f}")
    print(f"  [Float PPL] PPL = {ppl:.4f}")
    print(f"  ========================================")


if __name__ == "__main__":
    main()
