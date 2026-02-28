#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
验证流程步骤1：生成测试模型（随机权重）

支持：
- LLM（Decoder-only语言模型）
- VLM（视觉语言模型，仅生成LLM部分）

不支持：
- 多模态生成模型（如图像生成、视频生成、语音生成等）
- 非transformers架构的模型
"""

import os
import sys
import json
import shutil
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch


def check_model_type(model_path: str) -> Dict[str, any]:
    """
    检查模型类型，判断是否支持自动适配
    
    Returns:
        Dict: {
            "supported": bool,
            "model_type": str,  # "llm" | "vlm" | "multimodal_gen" | "unknown"
            "reason": str
        }
    """
    config_path = os.path.join(model_path, "config.json")
    if not os.path.exists(config_path):
        return {
            "supported": False,
            "model_type": "unknown",
            "reason": "找不到config.json"
        }
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    architectures = [str(a).lower() for a in config.get("architectures", [])]
    arch_text = " ".join(architectures)
    model_type = str(config.get("model_type", "")).lower()

    # VLM: 需要有明确视觉信号，或具有 text_config 的典型 VLM 模型。
    vlm_model_type_keywords = ("llava", "qwen2_5_vl", "qwen3_vl", "internvl", "mllama")
    has_vlm_signal = any(key in config for key in ("vision_config", "visual", "vision_tower"))
    has_text_config = "text_config" in config
    is_vlm = (
        has_vlm_signal
        or any(k in model_type for k in vlm_model_type_keywords)
        or ("vision" in arch_text and has_text_config)
    )

    # 仅拦截“生成类”多模态模型，避免误伤 GPT/T5/BART 等文本模型。
    multimodal_gen_keywords = (
        "diffusion", "stable-diffusion", "diffusers", "flux", "wan", "cogvideo",
        "hunyuanvideo", "pixart", "kandinsky", "audioldm", "musicgen"
    )
    is_multimodal_gen = any(k in model_type or k in arch_text for k in multimodal_gen_keywords)

    if is_multimodal_gen:
        return {
            "supported": False,
            "model_type": "multimodal_gen",
            "reason": "检测到多模态生成模型（图像/视频/语音生成）。此类模型需要专门的多模态适配器，本工具仅支持LLM和VLM。"
        }
    
    if is_vlm:
        return {
            "supported": True,
            "model_type": "vlm",
            "reason": "检测到VLM模型，将仅生成LLM部分的测试模型"
        }
    
    # 检查是否为Decoder-only LLM
    is_decoder_only = any([
        "llama" in arch_text,
        "qwen" in model_type,
        "mistral" in model_type,
        "mixtral" in model_type,
        "gemma" in model_type,
        "phi" in model_type,
        "deepseek" in model_type,
        "glm" in model_type,
        "baichuan" in model_type,
        "minimax" in model_type,
    ])
    
    if is_decoder_only:
        return {
            "supported": True,
            "model_type": "llm",
            "reason": "检测到Decoder-only LLM模型"
        }

    # 其余模型直接拒绝，避免进入后续步骤才在建模阶段失败。
    return {
        "supported": False,
        "model_type": "unknown",
        "reason": (
            "未识别为受支持的 LLM/VLM。"
            f" model_type={config.get('model_type', '')}, architectures={config.get('architectures', [])}"
        )
    }


def copy_non_safetensor_files(src_dir: str, dst_dir: str) -> List[str]:
    """复制所有非safetensors文件"""
    copied_files = []
    
    for item in os.listdir(src_dir):
        src_path = os.path.join(src_dir, item)
        dst_path = os.path.join(dst_dir, item)
        
        # 跳过safetensors权重文件
        if item.endswith('.safetensors'):
            continue
        
        # 跳过目录
        if os.path.isdir(src_path):
            continue
        
        # 复制文件
        shutil.copy2(src_path, dst_path)
        copied_files.append(item)
    
    return copied_files


def shrink_config_for_test(original_config: Dict, num_layers: int = 2) -> Dict:
    """
    缩小模型配置用于测试
    
    对于VLM模型，只处理text_config部分
    """
    config = original_config.copy()
    
    # 处理VLM的text_config
    if "text_config" in config:
        print("[INFO] 检测到VLM模型，处理text_config...")
        text_config = config["text_config"]
        text_config["num_hidden_layers"] = num_layers
        
        if "hidden_size" in text_config:
            original = text_config["hidden_size"]
            text_config["hidden_size"] = max(512, min(1024, original // 4))
        
        if "num_attention_heads" in text_config:
            head_dim = text_config["hidden_size"] // text_config["num_attention_heads"]
            text_config["num_attention_heads"] = max(4, text_config["hidden_size"] // head_dim)
        
        if "intermediate_size" in text_config:
            original = text_config["intermediate_size"]
            text_config["intermediate_size"] = max(1024, min(4096, original // 4))
        
        config["text_config"] = text_config
        return config
    
    # 处理普通LLM
    config["num_hidden_layers"] = num_layers
    
    if "hidden_size" in config:
        original = config["hidden_size"]
        config["hidden_size"] = max(512, min(1024, original // 4))
    
    if "num_attention_heads" in config and "hidden_size" in config:
        head_dim = config["hidden_size"] // config["num_attention_heads"]
        config["num_attention_heads"] = max(4, config["hidden_size"] // head_dim)
    
    if "num_key_value_heads" in config:
        config["num_key_value_heads"] = min(
            config["num_key_value_heads"],
            config.get("num_attention_heads", 8)
        )
    
    if "intermediate_size" in config:
        original = config["intermediate_size"]
        config["intermediate_size"] = max(1024, min(4096, original // 4))
    
    # 特定模型参数
    for key in ["qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"]:
        if key in config:
            config[key] = min(64, config.get(key, 128))
    
    for key in ["kv_lora_rank", "q_lora_rank"]:
        if key in config:
            config[key] = min(256, config.get(key, 512))
    
    return config


def generate_test_model(
    original_model_path: str,
    test_model_path: str,
    num_layers: int = 2,
    device: str = "cpu"
) -> bool:
    """
    生成测试模型（随机权重）
    
    Args:
        original_model_path: 原始模型路径
        test_model_path: 测试模型保存路径
        num_layers: LLM层数
        device: 设备类型
        
    Returns:
        bool: 是否成功
    """
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
        
        print("=" * 60)
        print("步骤1: 生成测试模型（随机权重）")
        print("=" * 60)
        print(f"[INFO] 原始模型: {original_model_path}")
        print(f"[INFO] 测试模型: {test_model_path}")
        print(f"[INFO] LLM层数: {num_layers}")
        print(f"[INFO] 设备: {device}")
        
        # Step 1: 检查模型类型
        print("\n[STEP 1/4] 检查模型类型...")
        type_check = check_model_type(original_model_path)
        
        if not type_check["supported"]:
            print(f"[ERROR] 不支持自动适配: {type_check['reason']}")
            return False
        
        print(f"[OK] 模型类型: {type_check['model_type']}")
        print(f"[OK] {type_check['reason']}")
        
        # Step 2: 复制非权重文件
        print("\n[STEP 2/4] 复制配置文件...")
        os.makedirs(test_model_path, exist_ok=True)
        copied = copy_non_safetensor_files(original_model_path, test_model_path)
        print(f"[OK] 复制了 {len(copied)} 个文件")
        
        # Step 3: 修改配置
        print("\n[STEP 3/4] 修改模型配置...")
        config_path = os.path.join(original_model_path, "config.json")
        test_config_path = os.path.join(test_model_path, "config.json")
        
        with open(config_path, 'r') as f:
            original_config = json.load(f)
        
        test_config = shrink_config_for_test(original_config, num_layers)
        
        with open(test_config_path, 'w') as f:
            json.dump(test_config, f, indent=2)
        
        # 显示修改
        if "text_config" in test_config:
            text_cfg = test_config["text_config"]
            print(f"[INFO] text_config修改:")
            print(f"  num_hidden_layers: {num_layers}")
            print(f"  hidden_size: {text_cfg.get('hidden_size')}")
            print(f"  num_attention_heads: {text_cfg.get('num_attention_heads')}")
        else:
            print(f"[INFO] 配置修改:")
            print(f"  num_hidden_layers: {num_layers}")
            print(f"  hidden_size: {test_config.get('hidden_size')}")
            print(f"  num_attention_heads: {test_config.get('num_attention_heads')}")
        
        # Step 4: 创建随机权重模型
        print("\n[STEP 4/4] 创建随机权重模型...")
        config = AutoConfig.from_pretrained(test_model_path, trust_remote_code=True)
        
        model = AutoModelForCausalLM.from_config(
            config,
            trust_remote_code=True,
            torch_dtype=torch.float32
        )
        model = model.to(device)
        model.eval()
        
        # 保存权重
        model.save_pretrained(test_model_path)
        
        # 计算参数量
        total_params = sum(p.numel() for p in model.parameters())
        print(f"[INFO] 测试模型参数量: {total_params:,} ({total_params/1e6:.1f}M)")
        
        print(f"\n[OK] 测试模型生成成功!")
        print(f"[OK] 位置: {test_model_path}")
        return True
        
    except Exception as e:
        print(f"\n[ERROR] 生成测试模型失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="步骤1: 生成测试模型（随机权重）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
支持模型类型:
  - LLM: Decoder-only语言模型（Llama、Qwen、Mistral等）
  - VLM: 视觉语言模型（仅生成LLM部分）

不支持模型类型:
  - 多模态生成模型: 图像生成（Stable Diffusion、Flux等）
  - 多模态生成模型: 视频生成（Wan、CogVideoX等）
  - 多模态生成模型: 语音生成（AudioLDM、MusicGen等）
  - Encoder-only模型: BERT等（需要专门适配器）
        """
    )
    parser.add_argument("--model-path", required=True, help="原始模型路径")
    parser.add_argument("--output-path", required=True, help="测试模型输出路径")
    parser.add_argument("--num-layers", type=int, default=2, help="LLM层数，默认2")
    parser.add_argument("--device", default="cpu", help="设备类型，默认cpu")
    
    args = parser.parse_args()
    
    success = generate_test_model(
        original_model_path=args.model_path,
        test_model_path=args.output_path,
        num_layers=args.num_layers,
        device=args.device
    )
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
