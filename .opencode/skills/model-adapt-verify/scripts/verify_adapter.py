#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
模型适配器验证脚本
验证模型适配器是否能正确跑通msModelSlim量化流程
"""

import os
import sys
import json
import glob
import torch
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, List
import argparse


def copy_non_safetensor_files(src_dir: str, dst_dir: str) -> List[str]:
    """
    复制所有非safetensors文件到目标目录
    
    Args:
        src_dir: 源目录
        dst_dir: 目标目录
        
    Returns:
        List[str]: 复制的文件列表
    """
    copied_files = []
    
    for item in os.listdir(src_dir):
        src_path = os.path.join(src_dir, item)
        dst_path = os.path.join(dst_dir, item)
        
        # 跳过safetensors权重文件
        if item.endswith('.safetensors'):
            continue
        
        # 跳过目录（除了可能需要的目录）
        if os.path.isdir(src_path):
            if item in ['tokenizer']:  # 可能需要复制的目录
                shutil.copytree(src_path, dst_path, ignore=shutil.ignore_patterns('*.safetensors'))
                copied_files.append(item)
            continue
        
        # 复制文件
        shutil.copy2(src_path, dst_path)
        copied_files.append(item)
    
    return copied_files


def shrink_config_for_test(original_config_path: str, test_config_path: str, num_layers: int = 2) -> Dict:
    """
    缩小模型配置用于测试
    
    修改关键参数：
    - num_hidden_layers: 2
    - hidden_size: 缩小但保持合理（如从8192->768）
    - num_attention_heads: 相应缩小
    - intermediate_size: 相应缩小
    - vocab_size: 保持不变（避免embedding问题）
    
    Args:
        original_config_path: 原始config.json路径
        test_config_path: 测试config.json保存路径
        num_layers: 层数，默认2
        
    Returns:
        Dict: 修改后的配置
    """
    with open(original_config_path, 'r') as f:
        config = json.load(f)
    
    # 保存原始值用于显示
    orig_hidden_size = config.get('hidden_size', 'N/A')
    orig_num_heads = config.get('num_attention_heads', 'N/A')
    orig_intermediate = config.get('intermediate_size', 'N/A')
    
    # 修改关键参数
    config['num_hidden_layers'] = num_layers
    
    # 缩小hidden_size，但不要太小（至少512）
    if 'hidden_size' in config:
        original = config['hidden_size']
        # 缩小到1/4，但不小于512，不大于1024
        new_size = max(512, min(1024, original // 4))
        config['hidden_size'] = new_size
    
    # 相应调整num_attention_heads（确保能整除）
    if 'num_attention_heads' in config and 'hidden_size' in config:
        head_dim = config['hidden_size'] // config['num_attention_heads']
        # 保持head_dim不变，调整heads数量
        config['num_attention_heads'] = config['hidden_size'] // head_dim
        if config['num_attention_heads'] < 4:
            config['num_attention_heads'] = 4
            config['hidden_size'] = config['num_attention_heads'] * head_dim
    
    # 调整num_key_value_heads（GQA）
    if 'num_key_value_heads' in config:
        # 确保不超过num_attention_heads
        config['num_key_value_heads'] = min(
            config['num_key_value_heads'],
            config.get('num_attention_heads', 8)
        )
    
    # 缩小intermediate_size
    if 'intermediate_size' in config:
        original = config['intermediate_size']
        new_size = max(1024, min(4096, original // 4))
        config['intermediate_size'] = new_size
    
    # 调整一些特定模型的参数
    if 'qk_nope_head_dim' in config:
        config['qk_nope_head_dim'] = min(64, config.get('qk_nope_head_dim', 128))
    if 'qk_rope_head_dim' in config:
        config['qk_rope_head_dim'] = min(64, config.get('qk_rope_head_dim', 128))
    if 'v_head_dim' in config:
        config['v_head_dim'] = min(64, config.get('v_head_dim', 128))
    if 'kv_lora_rank' in config:
        config['kv_lora_rank'] = min(256, config.get('kv_lora_rank', 512))
    if 'q_lora_rank' in config:
        config['q_lora_rank'] = min(256, config.get('q_lora_rank', 512))
    
    # 保存修改后的配置
    with open(test_config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"[INFO] 配置修改:")
    print(f"  num_hidden_layers: {num_layers}")
    print(f"  hidden_size: {orig_hidden_size} -> {config.get('hidden_size', 'N/A')}")
    print(f"  num_attention_heads: {orig_num_heads} -> {config.get('num_attention_heads', 'N/A')}")
    print(f"  intermediate_size: {orig_intermediate} -> {config.get('intermediate_size', 'N/A')}")
    
    return config


def create_random_weight_model(
    original_model_path: str,
    test_model_path: str,
    num_layers: int = 2,
    device: str = "cpu"
) -> bool:
    """
    创建随机权重的测试模型
    
    流程：
    1. 复制所有非safetensors文件
    2. 修改config.json缩小模型
    3. 使用transformers加载并初始化随机权重
    4. 保存为safetensors格式
    
    Args:
        original_model_path: 原始模型路径
        test_model_path: 测试模型保存路径
        num_layers: Decoder层数，默认2层
        device: 设备类型，默认cpu
        
    Returns:
        bool: 是否成功
    """
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
        
        print(f"[INFO] 创建随机权重测试模型")
        print(f"[INFO] 原始模型: {original_model_path}")
        print(f"[INFO] 测试模型: {test_model_path}")
        
        # 创建测试模型目录
        os.makedirs(test_model_path, exist_ok=True)
        
        # Step 1: 复制非safetensors文件
        print(f"[INFO] 复制非权重文件...")
        copied_files = copy_non_safetensor_files(original_model_path, test_model_path)
        print(f"[INFO] 复制了 {len(copied_files)} 个文件: {', '.join(copied_files[:5])}...")
        
        # Step 2: 修改config.json
        print(f"[INFO] 修改模型配置...")
        original_config_path = os.path.join(original_model_path, "config.json")
        test_config_path = os.path.join(test_model_path, "config.json")
        
        if not os.path.exists(original_config_path):
            print(f"[ERROR] 找不到原始config.json: {original_config_path}")
            return False
        
        shrink_config_for_test(original_config_path, test_config_path, num_layers)
        
        # Step 3: 加载修改后的配置并创建随机权重模型
        print(f"[INFO] 创建随机权重模型...")
        print(f"[INFO] 使用设备: {device}")
        
        config = AutoConfig.from_pretrained(test_model_path, trust_remote_code=True)
        
        # 在CPU上创建模型（确保不依赖NPU）
        model = AutoModelForCausalLM.from_config(
            config,
            trust_remote_code=True,
            torch_dtype=torch.float32
        )
        model = model.to(device)
        model.eval()
        
        # Step 4: 保存模型权重
        print(f"[INFO] 保存随机权重...")
        model.save_pretrained(test_model_path)

        # 显示模型大小
        total_params = sum(p.numel() for p in model.parameters())
        print(f"[INFO] 测试模型参数量: {total_params:,} ({total_params/1e6:.1f}M)")
        
        print(f"[OK] 随机权重测试模型创建成功: {test_model_path}")
        return True
        
    except Exception as e:
        print(f"[ERROR] 创建随机权重模型失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def create_test_model_from_config(config_path: str, test_model_path: str, device: str = "cpu") -> bool:
    """
    从配置文件直接创建随机权重模型（用于没有原始模型的情况）
    
    Args:
        config_path: 配置文件路径或目录
        test_model_path: 测试模型保存路径
        device: 设备类型
        
    Returns:
        bool: 是否成功
    """
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
        
        print(f"[INFO] 从配置创建测试模型")
        
        # 如果传入的是目录，找config.json
        if os.path.isdir(config_path):
            config_file = os.path.join(config_path, "config.json")
        else:
            config_file = config_path
        
        # 复制配置文件
        os.makedirs(test_model_path, exist_ok=True)
        test_config_file = os.path.join(test_model_path, "config.json")
        shutil.copy2(config_file, test_config_file)
        
        # 加载配置并创建模型
        config = AutoConfig.from_pretrained(test_model_path, trust_remote_code=True)
        
        # 修改配置缩小模型
        config.num_hidden_layers = min(2, getattr(config, 'num_hidden_layers', 2))
        config.hidden_size = min(768, getattr(config, 'hidden_size', 768))
        config.num_attention_heads = min(8, getattr(config, 'num_attention_heads', 8))
        config.intermediate_size = min(2048, getattr(config, 'intermediate_size', 2048))
        
        # 保存修改后的配置
        with open(test_config_file, 'w') as f:
            json.dump(config.to_dict(), f, indent=2)
        
        # 创建并保存模型
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
        model = model.to(device)
        model.save_pretrained(test_model_path)
        
        total_params = sum(p.numel() for p in model.parameters())
        print(f"[INFO] 测试模型参数量: {total_params:,} ({total_params/1e6:.1f}M)")
        print(f"[OK] 测试模型创建成功: {test_model_path}")
        return True
        
    except Exception as e:
        print(f"[ERROR] 创建测试模型失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def create_fallback_config(config_path: str) -> bool:
    """
    创建全回退的量化配置
    """
    config_content = """apiversion: modelslim_v1
spec:
  process:
    - type: "linear_quant"
      qconfig:
        act:
          scope: "per_token"
          dtype: "int8"
          symmetric: True
          method: "minmax"
        weight:
          scope: "per_channel"
          dtype: "int8"
          symmetric: True
          method: "minmax"
      include: ["*"]
      exclude: ["*"]
  save:
    - type: "ascendv1_saver"
      part_file_size: 4
"""
    
    try:
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w') as f:
            f.write(config_content)
        print(f"[OK] 量化配置创建成功: {config_path}")
        return True
    except Exception as e:
        print(f"[ERROR] 量化配置创建失败: {e}")
        return False


def run_quantization(
    model_path: str,
    save_path: str,
    model_type: str,
    config_path: str,
    device: str = "cpu"
) -> bool:
    """
    执行量化
    """
    try:
        print(f"[INFO] 开始执行量化...")
        print(f"[INFO] 模型路径: {model_path}")
        print(f"[INFO] 保存路径: {save_path}")
        print(f"[INFO] 模型类型: {model_type}")
        
        import subprocess
        
        cmd = [
            sys.executable, "-m", "msmodelslim",
            "quant",
            "--model_path", model_path,
            "--save_path", save_path,
            "--device", device,
            "--model_type", model_type,
            "--config_path", config_path,
            "--trust_remote_code", "True"
        ]
        
        print(f"[INFO] 执行命令: {' '.join(cmd)}")
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600
        )
        
        if result.returncode != 0:
            print(f"[ERROR] 量化执行失败")
            print(f"[ERROR] stdout: {result.stdout}")
            print(f"[ERROR] stderr: {result.stderr}")
            return False
        
        print(f"[OK] 量化执行成功")
        return True
        
    except subprocess.TimeoutExpired:
        print(f"[ERROR] 量化执行超时")
        return False
    except Exception as e:
        print(f"[ERROR] 量化执行异常: {e}")
        import traceback
        traceback.print_exc()
        return False


def load_weights(model_path: str) -> Dict[str, torch.Tensor]:
    """
    加载模型权重
    """
    weights = {}
    
    try:
        from safetensors.torch import load_file
        safetensor_files = glob.glob(os.path.join(model_path, "*.safetensors"))
        if safetensor_files:
            for file in safetensor_files:
                file_weights = load_file(file)
                weights.update(file_weights)
            return weights
    except Exception as e:
        print(f"[WARNING] 加载safetensors失败: {e}")
    
    try:
        pytorch_file = os.path.join(model_path, "pytorch_model.bin")
        if os.path.exists(pytorch_file):
            weights = torch.load(pytorch_file, map_location="cpu")
            return weights
    except Exception as e:
        print(f"[WARNING] 加载pytorch_model.bin失败: {e}")
    
    return weights


def compare_weights(
    original_weights: Dict[str, torch.Tensor],
    quantized_weights: Dict[str, torch.Tensor],
    tolerance: float = 1e-5
) -> Dict[str, Any]:
    """
    比较两组权重
    """
    result = {
        "success": True,
        "max_diff": 0.0,
        "mean_diff": 0.0,
        "diff_layers": [],
        "missing_in_quantized": [],
        "missing_in_original": []
    }
    
    original_keys = set(original_weights.keys())
    quantized_keys = set(quantized_weights.keys())
    
    result["missing_in_quantized"] = list(original_keys - quantized_keys)
    result["missing_in_original"] = list(quantized_keys - original_keys)
    
    if result["missing_in_quantized"]:
        print(f"[WARNING] 量化后缺失的权重: {result['missing_in_quantized']}")
        result["success"] = False
    
    common_keys = original_keys & quantized_keys
    
    total_diff = 0.0
    total_elements = 0
    
    for key in common_keys:
        orig_tensor = original_weights[key]
        quant_tensor = quantized_weights[key]
        
        if orig_tensor.shape != quant_tensor.shape:
            print(f"[ERROR] 权重形状不匹配: {key}")
            result["success"] = False
            result["diff_layers"].append({
                "key": key,
                "error": "shape_mismatch"
            })
            continue
        
        diff = torch.abs(orig_tensor.float() - quant_tensor.float())
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        
        if max_diff > result["max_diff"]:
            result["max_diff"] = max_diff
        
        total_diff += diff.sum().item()
        total_elements += diff.numel()
        
        if max_diff > tolerance:
            result["success"] = False
            result["diff_layers"].append({
                "key": key,
                "max_diff": max_diff,
                "mean_diff": mean_diff
            })
    
    if total_elements > 0:
        result["mean_diff"] = total_diff / total_elements
    
    return result


def verify_adapter(
    model_type: str,
    model_path: str,
    num_layers: int = 2,
    cleanup: bool = True,
    device: str = "cpu",
    use_random_weights: bool = True
) -> Dict[str, Any]:
    """
    验证模型适配器
    
    Args:
        model_type: 模型类型
        model_path: 原始模型路径
        num_layers: 测试模型层数
        cleanup: 是否清理临时文件
        device: 设备类型（默认cpu）
        use_random_weights: 是否使用随机权重（推荐True）
        
    Returns:
        Dict: 验证结果
    """
    result = {
        "success": False,
        "stage": "",
        "error": None,
        "details": {}
    }
    
    temp_dir = tempfile.mkdtemp(prefix="model_verify_")
    print(f"[INFO] 临时目录: {temp_dir}")
    
    try:
        test_model_path = os.path.join(temp_dir, "test_model")
        config_path = os.path.join(temp_dir, "fallback_config.yaml")
        quantized_path = os.path.join(temp_dir, "quantized_model")
        
        # Step 1: 创建测试模型
        result["stage"] = "create_test_model"
        if use_random_weights:
            # 使用随机权重方式（推荐）
            if not create_random_weight_model(model_path, test_model_path, num_layers, device):
                result["error"] = "创建随机权重测试模型失败"
                return result
        else:
            # 使用from_config方式（旧方式）
            if not create_test_model_from_config(model_path, test_model_path, device):
                result["error"] = "创建测试模型失败"
                return result
        
        # Step 2: 创建配置
        result["stage"] = "create_config"
        if not create_fallback_config(config_path):
            result["error"] = "创建量化配置失败"
            return result
        
        # Step 3: 执行量化
        result["stage"] = "run_quantization"
        if not run_quantization(test_model_path, quantized_path, model_type, config_path, device):
            result["error"] = "量化执行失败"
            return result
        
        # Step 4: 加载权重
        result["stage"] = "load_weights"
        original_weights = load_weights(test_model_path)
        quantized_weights = load_weights(quantized_path)
        
        if not original_weights or not quantized_weights:
            result["error"] = "加载权重失败"
            return result
        
        # Step 5: 比较
        result["stage"] = "compare_weights"
        compare_result = compare_weights(original_weights, quantized_weights)
        result["details"] = compare_result
        
        if compare_result["success"]:
            result["success"] = True
            print(f"[OK] 适配器验证通过！")
            print(f"[INFO] 最大差异: {compare_result['max_diff']:.2e}")
        else:
            result["error"] = "权重比对失败"
            print(f"[ERROR] 验证失败！")
        
        return result
        
    except Exception as e:
        result["error"] = f"验证异常: {str(e)}"
        import traceback
        traceback.print_exc()
        return result
        
    finally:
        if cleanup and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="验证模型适配器")
    parser.add_argument("--model-type", required=True, help="模型类型")
    parser.add_argument("--model-path", required=True, help="原始模型路径")
    parser.add_argument("--num-layers", type=int, default=2, help="层数")
    parser.add_argument("--device", default="cpu", help="设备类型（默认cpu）")
    parser.add_argument("--no-cleanup", action="store_true", help="不清理临时文件")
    parser.add_argument("--no-random-weights", action="store_true", help="不使用随机权重")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("模型适配器验证工具")
    print("=" * 60)
    print()
    
    result = verify_adapter(
        model_type=args.model_type,
        model_path=args.model_path,
        num_layers=args.num_layers,
        device=args.device,
        cleanup=not args.no_cleanup,
        use_random_weights=not args.no_random_weights
    )
    
    print()
    print("=" * 60)
    if result["success"]:
        print("[OK] 验证通过")
    else:
        print(f"[FAILED] 验证失败: {result['error']}")
    print("=" * 60)
    
    return 0 if result["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
