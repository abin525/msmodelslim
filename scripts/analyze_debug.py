#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
分析量化 debug 数据：可视化权重/激活值的分布范围，输出绝对值最大的前十层，
并计算模型前向 logits 的 PPL（困惑度）。

用法:
    python analyze_debug.py /path/to/debug_info.json [--no-plot]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors import safe_open


def load_data(filepath: str) -> dict:
    with open(filepath) as f:
        raw = json.load(f)
    qd = raw.get("quant_debug", {})
    return {
        "layer_weights": qd.get("layer_weights", []),
        "layer_activations": qd.get("layer_activations", []),
    }


def _compute_max_abs(fd: dict) -> float:
    """返回 float/quant 分布中的最大绝对值 max(|min|, |max|)。"""
    return max(abs(fd.get("min", 0)), abs(fd.get("max", 0)))


def print_top10(layers: list, tag: str) -> None:
    """按 max(abs(float_value)) 排序，输出前 10 层。"""
    items = []
    for entry in layers:
        fd = entry.get("float_distribution", {})
        qd = entry.get("quant_distribution", {})
        if not fd or not qd:
            continue
        f_max = _compute_max_abs(fd)
        q_max = _compute_max_abs(qd)
        items.append({
            "name": entry["name"],
            "idx": _extract_idx(entry["name"]),
            "float_min": fd["min"],
            "float_max": fd["max"],
            "float_max_abs": f_max,
            "quant_min": qd["min"],
            "quant_max": qd["max"],
            "quant_max_abs": q_max,
        })

    items.sort(key=lambda x: x["float_max_abs"], reverse=True)
    print(f"\n  {tag} 绝对值最大的前 10 层:")
    print(f"  {'Rank':>4s}  {'Layer':>52s}  {'Float [min, max]':>24s}  {'|max|(float)':>12s}  "
          f"{'Quant [min, max]':>24s}  {'|max|(quant)':>12s}")
    print(f"  {'-'*4}  {'-'*52}  {'-'*24}  {'-'*12}  {'-'*24}  {'-'*12}")
    for rank, item in enumerate(items[:10], 1):
        short = item["name"].split("language_model.")[-1] if "language_model" in item["name"] else item["name"]
        print(f"  {rank:>4d}  {short:>52s}  [{item['float_min']:>9.4f}, {item['float_max']:>9.4f}]  "
              f"{item['float_max_abs']:>12.4f}  "
              f"[{item['quant_min']:>9.4f}, {item['quant_max']:>9.4f}]  "
              f"{item['quant_max_abs']:>12.4f}")

    print(f"\n  总计 {len(items)} 层")
    avg_f = np.mean([i["float_max_abs"] for i in items])
    avg_q = np.mean([i["quant_max_abs"] for i in items])
    print(f"  平均 |max|(float)={avg_f:.4f}  |max|(quant)={avg_q:.4f}")


def _extract_idx(name: str) -> int:
    for part in name.split("."):
        try:
            return int(part)
        except ValueError:
            continue
    return -1


def _merge_duplicates(layers: list) -> list:
    """将同名层的分布统计数据取平均值合并。"""
    grouped = defaultdict(list)
    for entry in layers:
        grouped[entry["name"]].append(entry)

    merged = []
    for name, entries in grouped.items():
        if len(entries) == 1:
            merged.append(entries[0])
            continue
        # 对同名层的 float_distribution 和 quant_distribution 取平均
        fds = [e["float_distribution"] for e in entries if e.get("float_distribution")]
        qds = [e["quant_distribution"] for e in entries if e.get("quant_distribution")]
        if not fds or not qds:
            continue

        def _avg_dist(dists):
            return {
                "min": np.mean([d["min"] for d in dists]),
                "max": np.mean([d["max"] for d in dists]),
                "mean": np.mean([d["mean"] for d in dists]),
                "std": np.mean([d["std"] for d in dists]),
                "histogram_bins": dists[0]["histogram_bins"],
                "histogram_counts": [int(round(s)) for s in
                                     np.mean([d["histogram_counts"] for d in dists], axis=0).tolist()],
            }

        merged.append({
            "name": name,
            "float_distribution": _avg_dist(fds),
            "quant_distribution": _avg_dist(qds),
        })

    print(f"  (合并前 {len(layers)} 条 → 合并后 {len(merged)} 层)")
    return merged


def plot_range(layers: list, save_dir: str, tag: str) -> None:
    """绘制每层 float/quant 的 min~max 范围填充图。"""
    sorted_layers = sorted(layers, key=lambda e: _extract_idx(e["name"]))
    names, fmins, fmaxs, qmins, qmaxs = [], [], [], [], []
    for entry in sorted_layers:
        fd = entry.get("float_distribution", {})
        qd = entry.get("quant_distribution", {})
        if not fd or not qd:
            continue
        short = entry["name"].split("language_model.")[-1] if "language_model" in entry["name"] else entry["name"]
        names.append(short)
        fmins.append(fd["min"])
        fmaxs.append(fd["max"])
        qmins.append(qd["min"])
        qmaxs.append(qd["max"])

    fig, ax = plt.subplots(figsize=(16, 6))
    x = range(len(names))
    ax.fill_between(x, fmins, fmaxs, alpha=0.35, label="Float range", color="steelblue")
    ax.fill_between(x, qmins, qmaxs, alpha=0.35, label="Quant range", color="darkorange")
    ax.plot(x, fmins, "-", lw=0.5, color="steelblue", alpha=0.6)
    ax.plot(x, fmaxs, "-", lw=0.5, color="steelblue", alpha=0.6)
    ax.axhline(y=0, color="gray", ls="--", lw=0.5)
    step = max(len(names) // 32, 1)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(names[::step], rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("Value Range")
    ax.set_title(f"Per-Layer {tag.title()} Value Range: Float vs Quant")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = Path(save_dir) / f"range_{tag}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  [图表] {tag} 值域范围 → {path}")
    plt.close()


# ------------------------------------------------------------------
# PPL 计算
# ------------------------------------------------------------------

def _apply_rms_norm(hidden: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply RMS Norm."""
    dtype = hidden.dtype
    hidden = hidden.float()
    variance = hidden.pow(2).mean(-1, keepdim=True)
    hidden = hidden * torch.rsqrt(variance + eps)
    return (weight.float() * hidden).to(dtype)


def _apply_layer_norm(hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor = None,
                      eps: float = 1e-6) -> torch.Tensor:
    """Apply Layer Norm."""
    dtype = hidden.dtype
    hidden = hidden.float()
    mean = hidden.mean(-1, keepdim=True)
    variance = hidden.var(-1, keepdim=True, unbiased=False)
    hidden = (hidden - mean) * torch.rsqrt(variance + eps)
    hidden = hidden * weight.float()
    if bias is not None:
        hidden = hidden + bias.float()
    return hidden.to(dtype)


def compute_ppl(debug_dir: str) -> None:
    """Compute PPL from saved hidden states, model head weights and input data.

    Reads hidden safetensors (last layer output), model_head.safetensors (lm_head + norm),
    and input safetensors (input_ids), then computes cross-entropy PPL on GPU if available.
    """
    logits_dir = Path(debug_dir) / "logits"
    if not logits_dir.exists():
        return

    # Load model head weights
    head_path = logits_dir / "model_head.safetensors"
    if not head_path.exists():
        print(f"  [PPL] 未找到 model_head.safetensors (跳过 PPL 计算)")
        return

    model_head = {}
    with safe_open(str(head_path), framework="pt") as sf:
        for key in sf.keys():
            model_head[key] = sf.get_tensor(key)

    if "lm_head.weight" not in model_head:
        print(f"  [PPL] lm_head.weight 未找到 (跳过 PPL 计算)")
        return

    norm_weight = model_head.get("model.norm.weight", None)
    norm_bias = model_head.get("model.norm.bias", None)
    if hasattr(torch, 'npu') and torch.npu.is_available():
        device = torch.device("npu:4")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Move model head to device
    lm_head_weight = model_head["lm_head.weight"].to(device)
    if norm_weight is not None:
        norm_weight = norm_weight.to(device)
    if norm_bias is not None:
        norm_bias = norm_bias.to(device)

    # Load inputs
    input_files = sorted(logits_dir.glob("input_*.safetensors"),
                         key=lambda p: int(''.join(filter(str.isdigit, p.stem.split('_')[-1]))))
    if not input_files:
        print(f"  [PPL] 未找到输入数据文件 (跳过 PPL 计算)")
        return

    # Load hidden states
    hidden_files = sorted(logits_dir.glob("hidden_*.safetensors"),
                          key=lambda p: int(''.join(filter(str.isdigit, p.stem.split('_')[-1]))))
    if not hidden_files:
        print(f"  [PPL] 未找到 hidden 文件 (跳过 PPL 计算)")
        return

    total_loss = 0.0
    total_tokens = 0

    print(f"  [PPL] 计算设备: {device}")
    print(f"  [PPL] 加载模型头部: lm_head ({lm_head_weight.shape})"
          + (f", norm ({norm_weight.shape})" if norm_weight is not None else ""))

    for input_file in input_files:
        # Load input data
        with safe_open(str(input_file), framework="pt") as sf:
            input_data = {k: sf.get_tensor(k) for k in sf.keys()}

        # Find corresponding hidden file (same index)
        idx_str = input_file.stem.split('_')[-1]
        matching_hidden = [f for f in hidden_files if f.stem.endswith(f"_{idx_str}") or
                           f.stem.endswith(f"_{idx_str}_sub_0")]
        if not matching_hidden:
            print(f"  [PPL] 未找到与 input_{idx_str} 匹配的 hidden 文件")
            continue

        with safe_open(str(matching_hidden[0]), framework="pt") as sf:
            hidden = sf.get_tensor("hidden").to(device)

        # Get input_ids from input data
        input_ids = None
        for key in ["input_ids", "labels", "input", "input_0"]:
            if key in input_data:
                input_ids = input_data[key]
                break
        if input_ids is None:
            print(f"  [PPL] input_{idx_str}: 未找到 input_ids/labels (可用 keys: {list(input_data.keys())})")
            continue

        # Ensure 2D [batch, seq_len]
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if hidden.dim() == 2:
            hidden = hidden.unsqueeze(0)

        batch_size = min(hidden.size(0), input_ids.size(0))
        seq_len = min(hidden.size(1), input_ids.size(1) - 1)  # shift labels by 1

        if seq_len <= 0:
            continue

        h = hidden[:batch_size, :seq_len, :]
        labels = input_ids[:batch_size, 1:seq_len + 1].to(device)

        # Apply norm if available
        if norm_weight is not None:
            if norm_bias is not None:
                h = _apply_layer_norm(h, norm_weight, norm_bias)
            else:
                h = _apply_rms_norm(h, norm_weight)

        # Apply lm_head to get logits over vocabulary
        logits = h @ lm_head_weight.T  # [batch, seq_len, vocab_size]

        # Compute cross-entropy loss
        vocab_size = lm_head_weight.size(0)
        loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(logits.reshape(-1, vocab_size), labels.reshape(-1))

        num_tokens = labels.numel()
        total_loss += loss.item() * num_tokens
        total_tokens += num_tokens

        print(f"  [PPL] sample_{idx_str}: loss={loss.item():.4f}, tokens={num_tokens}")

    if total_tokens > 0:
        avg_loss = total_loss / total_tokens
        ppl = np.exp(avg_loss)
        print(f"\n  ========================================")
        print(f"  [PPL] 平均 loss = {avg_loss:.4f}")
        print(f"  [PPL] PPL = {ppl:.4f}")
        print(f"  ========================================")
    else:
        print(f"  [PPL] 无有效数据")


def main():
    if len(sys.argv) < 2:
        print("用法: python analyze_debug.py <debug_info.json> [--no-plot]")
        sys.exit(1)

    fp = sys.argv[1]
    no_plot = "--no-plot" in sys.argv

    if not Path(fp).exists():
        print(f"错误: 文件不存在: {fp}")
        sys.exit(1)

    print(f"加载: {fp}")
    data = load_data(fp)

    # Compute PPL from logits
    debug_dir = str(Path(fp).parent)
    compute_ppl(debug_dir)

    w = data["layer_weights"]
    a = data["layer_activations"]

    if w:
        w = _merge_duplicates(w)
    if a:
        a = _merge_duplicates(a)

    if not w and not a:
        print("无数据")
        sys.exit(0)

    if w:
        print(f"\n权重分布: {len(w)} 层")
        print_top10(w, "Weight")

    if a:
        print(f"\n激活值分布: {len(a)} 层")
        print_top10(a, "Activation")

    if no_plot:
        return

    sd = str(Path(fp).parent)
    print(f"\n生成图表 → {sd}")
    if w:
        plot_range(w, sd, "weight")
    if a:
        plot_range(a, sd, "activation")


if __name__ == "__main__":
    main()
