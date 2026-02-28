#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
验证流程步骤3：验证权重一致性

比较量化前后的权重，检查是否完全一致（全回退配置下应该一致）。
"""

import os
import sys
import glob
import argparse
from typing import Dict, Any
import torch


def load_weights(model_path: str) -> Dict[str, torch.Tensor]:
    """加载模型权重"""
    weights = {}
    
    # 尝试加载safetensors格式
    try:
        from safetensors.torch import load_file
        safetensor_files = glob.glob(os.path.join(model_path, "*.safetensors"))
        if safetensor_files:
            for file in sorted(safetensor_files):
                file_weights = load_file(file)
                weights.update(file_weights)
            return weights
    except Exception as e:
        print(f"[WARNING] 加载safetensors失败: {e}")
    
    # 尝试加载pytorch格式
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
    
    Returns:
        Dict: 包含success、max_diff、diff_layers等
    """
    result = {
        "success": True,
        "max_diff": 0.0,
        "mean_diff": 0.0,
        "diff_count": 0,
        "total_count": 0,
        "diff_layers": [],
        "missing_in_quantized": [],
        "missing_in_original": []
    }
    
    original_keys = set(original_weights.keys())
    quantized_keys = set(quantized_weights.keys())
    
    # 检查缺失
    result["missing_in_quantized"] = sorted(list(original_keys - quantized_keys))
    result["missing_in_original"] = sorted(list(quantized_keys - original_keys))
    
    if result["missing_in_quantized"]:
        print(f"[WARNING] 量化后缺失的权重（{len(result['missing_in_quantized'])}个）:")
        for key in result["missing_in_quantized"][:5]:
            print(f"  - {key}")
        if len(result["missing_in_quantized"]) > 5:
            print(f"  ... 还有 {len(result['missing_in_quantized']) - 5} 个")
        result["success"] = False

    if result["missing_in_original"]:
        print(f"[WARNING] 量化后新增的权重（{len(result['missing_in_original'])}个）:")
        for key in result["missing_in_original"][:5]:
            print(f"  - {key}")
        if len(result["missing_in_original"]) > 5:
            print(f"  ... 还有 {len(result['missing_in_original']) - 5} 个")
        result["success"] = False
    
    # 比较共同存在的
    common_keys = sorted(list(original_keys & quantized_keys))
    result["total_count"] = len(common_keys)
    
    if not common_keys:
        print(f"[ERROR] 没有共同的权重可以比较")
        result["success"] = False
        return result
    
    print(f"[INFO] 比较 {len(common_keys)} 个权重...")
    
    total_diff = 0.0
    total_elements = 0
    
    for i, key in enumerate(common_keys):
        orig_tensor = original_weights[key]
        quant_tensor = quantized_weights[key]
        
        # 检查形状
        if orig_tensor.shape != quant_tensor.shape:
            print(f"[ERROR] [{i+1}/{len(common_keys)}] 形状不匹配: {key}")
            print(f"    原始: {list(orig_tensor.shape)}")
            print(f"    量化: {list(quant_tensor.shape)}")
            result["success"] = False
            result["diff_layers"].append({
                "key": key,
                "error": "shape_mismatch",
                "orig_shape": list(orig_tensor.shape),
                "quant_shape": list(quant_tensor.shape)
            })
            continue
        
        # 计算差异
        diff = torch.abs(orig_tensor.float() - quant_tensor.float())
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        
        if max_diff > result["max_diff"]:
            result["max_diff"] = max_diff
        
        total_diff += diff.sum().item()
        total_elements += diff.numel()
        
        if max_diff > tolerance:
            result["diff_count"] += 1
            result["success"] = False
            result["diff_layers"].append({
                "key": key,
                "max_diff": max_diff,
                "mean_diff": mean_diff
            })
            print(f"[DIFF] [{i+1}/{len(common_keys)}] {key}: max_diff={max_diff:.2e}")
    
    if total_elements > 0:
        result["mean_diff"] = total_diff / total_elements
    
    return result


def unpack_packed_moe_weights(packed_weights: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    将常见 MoE packed 3D 权重展开为逐 expert 的线性层权重键。

    支持的 packed 模式（示例）：
    - *.experts.gate_up_proj: [num_experts, 2*intermediate, hidden] 或 [num_experts, hidden, 2*intermediate]
    - *.experts.down_proj:    [num_experts, hidden, intermediate]（按常见实现直接展开）
    """
    unpacked = dict(packed_weights)
    generated = 0

    for key, tensor in packed_weights.items():
        if not isinstance(tensor, torch.Tensor) or tensor.dim() != 3:
            continue

        # 常见 fused gate/up: experts.gate_up_proj
        if key.endswith("experts.gate_up_proj"):
            num_experts = tensor.shape[0]
            prefix_flat = key.replace("experts.gate_up_proj", "experts.")
            prefix_nested = key.replace("experts.gate_up_proj", "experts.experts.")

            split_dim = None
            if tensor.shape[1] % 2 == 0:
                split_dim = 1
            elif tensor.shape[2] % 2 == 0:
                split_dim = 2

            if split_dim is None:
                print(f"[WARNING] 跳过无法拆分的 packed gate_up 权重: {key}, shape={list(tensor.shape)}")
                continue

            for expert_idx in range(num_experts):
                expert_weight = tensor[expert_idx]
                if split_dim == 1:
                    gate_weight, up_weight = expert_weight.chunk(2, dim=0)
                else:
                    # 若 packed 在最后一维拼接，转置为线性层常见 [out_features, in_features]
                    gate_weight, up_weight = expert_weight.chunk(2, dim=1)
                    gate_weight = gate_weight.transpose(0, 1).contiguous()
                    up_weight = up_weight.transpose(0, 1).contiguous()

                gate_flat = f"{prefix_flat}{expert_idx}.gate_proj.weight"
                up_flat = f"{prefix_flat}{expert_idx}.up_proj.weight"
                gate_nested = f"{prefix_nested}{expert_idx}.gate_proj.weight"
                up_nested = f"{prefix_nested}{expert_idx}.up_proj.weight"

                unpacked[gate_flat] = gate_weight
                unpacked[up_flat] = up_weight
                unpacked[gate_nested] = gate_weight
                unpacked[up_nested] = up_weight
                generated += 4

        # 常见 fused down: experts.down_proj
        elif key.endswith("experts.down_proj"):
            num_experts = tensor.shape[0]
            prefix_flat = key.replace("experts.down_proj", "experts.")
            prefix_nested = key.replace("experts.down_proj", "experts.experts.")

            for expert_idx in range(num_experts):
                down_weight = tensor[expert_idx]
                down_flat = f"{prefix_flat}{expert_idx}.down_proj.weight"
                down_nested = f"{prefix_nested}{expert_idx}.down_proj.weight"
                unpacked[down_flat] = down_weight
                unpacked[down_nested] = down_weight
                generated += 2

    print(f"[INFO] packed->unpacked 生成键数: {generated}")
    return unpacked


def compare_common_weights(
    left_weights: Dict[str, torch.Tensor],
    right_weights: Dict[str, torch.Tensor],
    tolerance: float = 1e-5,
    label: str = ""
) -> Dict[str, Any]:
    """仅比较共同键，不把缺失键作为失败条件。"""
    common_keys = sorted(list(set(left_weights.keys()) & set(right_weights.keys())))
    result = {
        "success": True,
        "label": label,
        "total_count": len(common_keys),
        "diff_count": 0,
        "max_diff": 0.0,
    }

    if not common_keys:
        result["success"] = False
        print(f"[ERROR] {label} 没有共同权重可比较")
        return result

    for key in common_keys:
        left = left_weights[key]
        right = right_weights[key]
        if left.shape != right.shape:
            result["success"] = False
            result["diff_count"] += 1
            continue
        diff = torch.abs(left.float() - right.float())
        max_diff = diff.max().item()
        if max_diff > result["max_diff"]:
            result["max_diff"] = max_diff
        if max_diff > tolerance:
            result["success"] = False
            result["diff_count"] += 1

    status = "通过" if result["success"] else "失败"
    print(
        f"[INFO] {label} 一致性检查{status}: "
        f"common={result['total_count']}, diff={result['diff_count']}, max_diff={result['max_diff']:.2e}"
    )
    return result


def verify_weights(
    original_model_path: str,
    quantized_model_path: str,
    tolerance: float = 1e-5,
    packed_model_path: str = None
) -> bool:
    """
    验证量化前后的权重一致性
    
    Args:
        original_model_path: 原始测试模型路径
        quantized_model_path: 量化后模型路径
        tolerance: 容差
        
    Returns:
        bool: 是否通过验证
    """
    print("=" * 60)
    print("步骤3: 验证权重一致性")
    print("=" * 60)
    print(f"[INFO] 原始模型: {original_model_path}")
    print(f"[INFO] 量化模型: {quantized_model_path}")
    if packed_model_path:
        print(f"[INFO] packed模型: {packed_model_path}")
    print(f"[INFO] 容差: {tolerance}")
    
    # 检查路径
    if not os.path.exists(original_model_path):
        print(f"[ERROR] 原始模型不存在: {original_model_path}")
        return False
    
    if not os.path.exists(quantized_model_path):
        print(f"[ERROR] 量化模型不存在: {quantized_model_path}")
        return False
    
    # 加载权重
    print("\n[STEP 1/2] 加载权重...")
    
    print(f"[INFO] 加载原始权重...")
    original_weights = load_weights(original_model_path)
    if not original_weights:
        print(f"[ERROR] 无法加载原始权重")
        return False
    print(f"[OK] 原始权重: {len(original_weights)} 个")
    
    print(f"[INFO] 加载量化权重...")
    quantized_weights = load_weights(quantized_model_path)
    if not quantized_weights:
        print(f"[ERROR] 无法加载量化权重")
        return False
    print(f"[OK] 量化权重: {len(quantized_weights)} 个")
    
    # 比较权重
    print("\n[STEP 2/2] 比较权重...")
    result = compare_weights(original_weights, quantized_weights, tolerance)
    packed_check_results = []

    # 可选：检查 packed -> unpacked 与原始/量化权重一致性
    if packed_model_path:
        if not os.path.exists(packed_model_path):
            print(f"[ERROR] packed模型不存在: {packed_model_path}")
            return False
        print("\n[EXTRA] 执行 packed->unpacked 一致性检查...")
        packed_weights = load_weights(packed_model_path)
        if not packed_weights:
            print(f"[ERROR] 无法加载packed权重: {packed_model_path}")
            return False
        print(f"[OK] packed权重: {len(packed_weights)} 个")

        unpacked_from_packed = unpack_packed_moe_weights(packed_weights)
        packed_check_results.append(
            compare_common_weights(
                unpacked_from_packed,
                original_weights,
                tolerance=tolerance,
                label="packed->unpacked vs original",
            )
        )
        packed_check_results.append(
            compare_common_weights(
                unpacked_from_packed,
                quantized_weights,
                tolerance=tolerance,
                label="packed->unpacked vs quantized",
            )
        )
    
    # 输出结果
    print("\n" + "=" * 60)
    print("验证结果")
    print("=" * 60)
    
    packed_checks_success = all(item["success"] for item in packed_check_results) if packed_check_results else True
    if result["success"] and packed_checks_success:
        print(f"[OK] 验证通过!")
        print(f"[OK] 所有权重一致")
        print(f"[INFO] 总权重数: {result['total_count']}")
        print(f"[INFO] 最大差异: {result['max_diff']:.2e}")
        print(f"[INFO] 平均差异: {result['mean_diff']:.2e}")
        if packed_check_results:
            print(f"[OK] packed->unpacked 一致性检查通过")
        return True
    else:
        print(f"[FAILED] 验证失败!")
        print(f"[INFO] 总权重数: {result['total_count']}")
        print(f"[INFO] 差异权重数: {result['diff_count']}")
        print(f"[INFO] 最大差异: {result['max_diff']:.2e}")
        print(f"[INFO] 平均差异: {result['mean_diff']:.2e}")
        
        if result["diff_layers"]:
            print(f"\n[DETAIL] 差异详情（前10个）:")
            for i, diff_info in enumerate(result["diff_layers"][:10]):
                if "error" in diff_info:
                    print(f"  {i+1}. {diff_info['key']}: {diff_info['error']}")
                else:
                    print(f"  {i+1}. {diff_info['key']}: max_diff={diff_info['max_diff']:.2e}")

        if packed_check_results:
            print(f"\n[DETAIL] packed->unpacked 检查:")
            for item in packed_check_results:
                print(
                    f"  - {item['label']}: "
                    f"common={item['total_count']}, diff={item['diff_count']}, max_diff={item['max_diff']:.2e}"
                )
        
        print(f"\n[DIAGNOSIS] 可能原因:")
        print(f"  1. generate_model_visit 和 generate_model_forward 不一致")
        print(f"  2. 模型保存/加载逻辑有问题")
        print(f"  3. 适配器接口实现有误")
        if result["missing_in_quantized"]:
            print(f"  4. 若主要是缺失键，可能部分权重是 buffer，未进入保存/比对集合")
            print(f"     建议在模型适配器中将关键 buffer 改为 parameter，或显式持久化后重试")
        
        return False


def main():
    parser = argparse.ArgumentParser(
        description="步骤3: 验证权重一致性",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
说明:
  在全回退配置下，量化后的权重应该与原始权重完全一致。
  如果不一致，说明适配器的 generate_model_visit 或 
  generate_model_forward 实现有问题。
        """
    )
    parser.add_argument("--original-path", required=True, help="原始测试模型路径")
    parser.add_argument("--quantized-path", required=True, help="量化后模型路径")
    parser.add_argument(
        "--packed-path",
        default=None,
        help="可选：packed权重模型路径。提供后会额外检查packed->unpacked前后一致性",
    )
    parser.add_argument("--tolerance", type=float, default=1e-5, help="容差，默认1e-5")
    
    args = parser.parse_args()
    
    success = verify_weights(
        original_model_path=args.original_path,
        quantized_model_path=args.quantized_path,
        tolerance=args.tolerance,
        packed_model_path=args.packed_path,
    )
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
