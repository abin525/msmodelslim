#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Qwen3-30B-A3B 多卡量化推理精度对比（NPU）

加载原始 float 模型与量化模型（ascendv1 格式，反量化权重替换），
对比同一输入下的 logits 相似度与生成文本。

用法:
  python3 infer_compare_npu.py \
      --model_path ~/enjun/models/Qwen3-30B-A3B \
      --quant_path ~/enjun/models/out/qwen3-30b-gptq-only-w8a8-4card \
      --device npu:0,1,2,3 \
      --max_new_tokens 32

说明:
  - 30B MoE 模型 FP16 权重 ~60GB，单卡放不下，需多卡（device_map="auto" 自动分片）
  - 两份模型顺序加载（先原始后量化），避免同时占两份显存
  - 反量化公式: dequant = (q - offset) * scale
"""
import os
import json
import argparse
import time
import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_quant_state_dict(quant_dir: str, dtype=torch.float16) -> dict:
    """从 ascendv1 产物加载完整 state_dict：量化权重反量化，float 权重直接取。"""
    from safetensors.torch import load_file

    index_path = os.path.join(quant_dir, "quant_model_weights.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    files = sorted(set(weight_map.values()))
    tensors = {}
    for fn in files:
        tensors.update(load_file(os.path.join(quant_dir, fn)))

    state = {}
    for name, t in tensors.items():
        if name.endswith("_scale") or name.endswith("_offset"):
            continue
        scale = tensors.get(name + "_scale")
        if scale is not None:
            offset = tensors.get(name + "_offset", torch.zeros_like(scale))
            dequant = (t.to(torch.float32) - offset) * scale
            state[name] = dequant.to(dtype)
        else:
            state[name] = t
    return state


def get_prompts():
    return [
        "what is deep learning?",
        "The capital of France is",
        "1+1=",
        "Translate to Chinese: hello world",
    ]


def run_forward_and_generate(model, tokenizer, inputs, max_new_tokens):
    """前向 + 生成，返回 (logits_last_token, generated_text)。"""
    with torch.no_grad():
        logits = model(**inputs).logits
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return logits[:, -1, :].float().cpu(), tokenizer.decode(out[0], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="NPU 多卡量化推理精度对比")
    parser.add_argument("--model_path", type=str, required=True, help="原始 float 模型路径")
    parser.add_argument("--quant_path", type=str, required=True, help="量化产物目录（ascendv1）")
    parser.add_argument("--device", type=str, default="npu:0,1,2,3", help="NPU 设备列表")
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--only_quant", action="store_true", help="仅推理量化模型，不做对比")
    args = parser.parse_args()

    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

    device_list = args.device.split(",")
    if device_list[0].startswith("npu"):
        torch.npu.set_device(device_list[0])
        device_map = "auto" if len(device_list) > 1 else device_list[0]
    else:
        device_map = "auto"

    torch.manual_seed(42)
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    prompts = get_prompts()

    # ---------- 第一步：原始模型 ----------
    results = {}
    if not args.only_quant:
        t0 = time.time()
        print(f"[原始] 加载模型 ...", flush=True)
        model_orig = AutoModelForCausalLM.from_pretrained(
            args.model_path, config=config, trust_remote_code=True,
            torch_dtype=torch.float16, device_map=device_map,
        ).eval()
        print(f"[原始] 加载完成 {time.time()-t0:.1f}s", flush=True)

        print("[原始] 前向 + 生成 ...", flush=True)
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt")
            logits, gen = run_forward_and_generate(model_orig, tokenizer, inputs, args.max_new_tokens)
            results[prompt] = {"orig_logits": logits, "orig_gen": gen}
            print(f"  生成: {gen[:80]}", flush=True)

        del model_orig
        torch.npu.empty_cache()

    # ---------- 第二步：量化模型 ----------
    t0 = time.time()
    print(f"[量化] 加载量化权重并反量化 ...", flush=True)
    quant_state = load_quant_state_dict(args.quant_path)

    print("[量化] 加载模型 ...", flush=True)
    model_quant = AutoModelForCausalLM.from_pretrained(
        args.model_path, config=config, trust_remote_code=True,
        torch_dtype=torch.float16, device_map=device_map,
    ).eval()
    missing, unexpected = model_quant.load_state_dict(quant_state, strict=False)
    print(f"[量化] 加载完成 {time.time()-t0:.1f}s, missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    if missing:
        print("  missing:", list(missing)[:10])
    if unexpected:
        print("  unexpected:", list(unexpected)[:10])

    # ---------- 第三步：对比 ----------
    print("\n" + "=" * 78)
    print(f"{'Prompt':<42}{'cosine':<12}{'max_diff':<12}{'生成一致':<10}")
    print("=" * 78)
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt")
        q_logits, q_gen = run_forward_and_generate(model_quant, tokenizer, inputs, args.max_new_tokens)

        if args.only_quant:
            print(f"量化生成: {q_gen}")
            continue

        o_logits = results[prompt]["orig_logits"]
        o_gen = results[prompt]["orig_gen"]
        cos = torch.nn.functional.cosine_similarity(o_logits, q_logits, dim=-1).item()
        max_diff = (o_logits - q_logits).abs().max().item()
        same = o_gen == q_gen
        print(f"{prompt[:40]:<42}{cos:<12.6f}{max_diff:<12.4f}{'✅' if same else '❌':<10}")
        print(f"  原始: {o_gen}")
        print(f"  量化: {q_gen}")
        if not same:
            # 找第一个不一致的位置
            o_tokens = tokenizer(o_gen, return_tensors="pt").input_ids[0]
            q_tokens = tokenizer(q_gen, return_tensors="pt").input_ids[0]
            n = min(len(o_tokens), len(q_tokens))
            for i in range(n):
                if o_tokens[i] != q_tokens[i]:
                    print(f"  首个分歧位置 token {i}: 原始={tokenizer.decode(o_tokens[i])!r} 量化={tokenizer.decode(q_tokens[i])!r}")
                    break

    print("=" * 78)


if __name__ == "__main__":
    main()
