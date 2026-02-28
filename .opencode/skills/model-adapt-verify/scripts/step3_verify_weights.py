#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
验证流程步骤3：验证权重一致性

比较量化前后的权重，检查是否完全一致（全回退配置下应该一致）。
"""

import os
import sys
import glob
import json
import argparse
from typing import Dict, Any, List, Optional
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


def get_default_unpack_rules() -> List[Dict[str, Any]]:
    """默认 unpack 规则：兼容常见 MoE packed 命名。"""
    return [
        {
            "name": "default_gate_up_split",
            "source_suffix": "experts.gate_up_proj",
            "mode": "split2",
            "expert_dim": 0,
            "split_dim": "auto",
            "transpose_if_split_dim_1": True,
            "target_templates_part0": [
                "{base_key}experts.{expert_idx}.gate_proj.weight",
                "{base_key}experts.experts.{expert_idx}.gate_proj.weight",
            ],
            "target_templates_part1": [
                "{base_key}experts.{expert_idx}.up_proj.weight",
                "{base_key}experts.experts.{expert_idx}.up_proj.weight",
            ],
        },
        {
            "name": "default_down_copy",
            "source_suffix": "experts.down_proj",
            "mode": "copy",
            "expert_dim": 0,
            "target_templates": [
                "{base_key}experts.{expert_idx}.down_proj.weight",
                "{base_key}experts.experts.{expert_idx}.down_proj.weight",
            ],
        },
    ]


def load_unpack_rules(rule_file: Optional[str]) -> List[Dict[str, Any]]:
    """
    加载自定义 unpack 规则（JSON）。

    JSON 结构：
    {
      "rules": [
        {
          "name": "my_rule",
          "source_suffix": "experts.gate_up_proj",
          "mode": "split2",
          "expert_dim": 0,
          "split_dim": "auto",
          "transpose_if_split_dim_1": true,
          "target_templates_part0": ["{base_key}experts.{expert_idx}.gate_proj.weight"],
          "target_templates_part1": ["{base_key}experts.{expert_idx}.up_proj.weight"]
        }
      ]
    }
    """
    if not rule_file:
        return get_default_unpack_rules()

    if not os.path.exists(rule_file):
        raise FileNotFoundError(f"unpack规则文件不存在: {rule_file}")

    with open(rule_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    rules = data.get("rules")
    if not isinstance(rules, list) or not rules:
        raise ValueError("unpack规则文件格式错误：需要非空 rules 列表")
    return rules


def _resolve_split_dim(expert_tensor: torch.Tensor, split_dim_cfg: Any) -> Optional[int]:
    if isinstance(split_dim_cfg, int):
        return split_dim_cfg
    if split_dim_cfg != "auto":
        return None
    for candidate in (0, 1):
        if expert_tensor.shape[candidate] % 2 == 0:
            return candidate
    return None


def _render_key(template: str, source_key: str, base_key: str, expert_idx: int) -> str:
    return template.format(
        source_key=source_key,
        base_key=base_key,
        expert_idx=expert_idx,
    )


def unpack_packed_moe_weights(
    packed_weights: Dict[str, torch.Tensor],
    unpack_rules: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, torch.Tensor]:
    """
    根据规则将 packed 权重展开为 unpacked 权重。

    支持模式：
    - copy:   每个 expert 直接复制一个 2D tensor 到目标键
    - split2: 每个 expert 的 2D tensor 沿某维一分为二（如 gate/up）
    """
    rules = unpack_rules or get_default_unpack_rules()
    unpacked = dict(packed_weights)
    generated = 0
    matched_source = 0

    for key, tensor in packed_weights.items():
        if not isinstance(tensor, torch.Tensor) or tensor.dim() != 3:
            continue

        for rule in rules:
            source_suffix = rule.get("source_suffix")
            if not source_suffix or not key.endswith(source_suffix):
                continue

            mode = rule.get("mode", "copy")
            expert_dim = int(rule.get("expert_dim", 0))
            if expert_dim < 0 or expert_dim >= tensor.dim():
                print(f"[WARNING] 规则 {rule.get('name', '<unnamed>')} expert_dim 越界，跳过: {key}")
                continue

            if expert_dim != 0:
                tensor_view = tensor.movedim(expert_dim, 0)
            else:
                tensor_view = tensor

            num_experts = tensor_view.shape[0]
            base_key = key[: -len(source_suffix)]
            matched_source += 1

            if mode == "copy":
                templates = rule.get("target_templates", [])
                for expert_idx in range(num_experts):
                    value = tensor_view[expert_idx]
                    for tpl in templates:
                        target_key = _render_key(tpl, key, base_key, expert_idx)
                        unpacked[target_key] = value
                        generated += 1
                continue

            if mode == "split2":
                templates0 = rule.get("target_templates_part0", [])
                templates1 = rule.get("target_templates_part1", [])
                split_dim = _resolve_split_dim(tensor_view[0], rule.get("split_dim", "auto"))
                if split_dim is None:
                    print(f"[WARNING] 规则 {rule.get('name', '<unnamed>')} 无法确定 split_dim，跳过: {key}")
                    continue

                do_transpose = bool(rule.get("transpose_if_split_dim_1", False)) and split_dim == 1
                for expert_idx in range(num_experts):
                    part0, part1 = tensor_view[expert_idx].chunk(2, dim=split_dim)
                    if do_transpose:
                        part0 = part0.transpose(0, 1).contiguous()
                        part1 = part1.transpose(0, 1).contiguous()
                    for tpl in templates0:
                        target_key = _render_key(tpl, key, base_key, expert_idx)
                        unpacked[target_key] = part0
                        generated += 1
                    for tpl in templates1:
                        target_key = _render_key(tpl, key, base_key, expert_idx)
                        unpacked[target_key] = part1
                        generated += 1
                continue

            print(f"[WARNING] 未知规则 mode={mode}，跳过: {rule.get('name', '<unnamed>')}")

    print(f"[INFO] packed->unpacked 匹配源权重数: {matched_source}, 生成键数: {generated}")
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
    packed_model_path: str = None,
    unpack_rule_file: str = None,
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
    if unpack_rule_file:
        print(f"[INFO] unpack规则文件: {unpack_rule_file}")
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

        unpack_rules = load_unpack_rules(unpack_rule_file)
        print(f"[INFO] unpack规则数量: {len(unpack_rules)}")
        unpacked_from_packed = unpack_packed_moe_weights(packed_weights, unpack_rules=unpack_rules)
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
    parser.add_argument(
        "--unpack-rule-file",
        default=None,
        help="可选：packed->unpacked 的JSON规则文件；不提供则使用内置默认规则",
    )
    parser.add_argument("--tolerance", type=float, default=1e-5, help="容差，默认1e-5")
    
    args = parser.parse_args()
    
    success = verify_weights(
        original_model_path=args.original_path,
        quantized_model_path=args.quantized_path,
        tolerance=args.tolerance,
        packed_model_path=args.packed_path,
        unpack_rule_file=args.unpack_rule_file,
    )
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
