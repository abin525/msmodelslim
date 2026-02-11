#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
模型适配器验证示例脚本
展示如何使用随机权重生成功能验证适配器
"""

import os
import sys

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.verify_adapter import (
    verify_adapter,
    create_random_weight_model,
    copy_non_safetensor_files,
    shrink_config_for_test
)


def example_basic_verify():
    """基础验证示例"""
    print("=" * 60)
    print("示例1: 基础验证")
    print("=" * 60)
    
    result = verify_adapter(
        model_type="qwen2_5",
        model_path="/path/to/Qwen2.5-7B-Instruct",
        num_layers=2,
        device="cpu",
        cleanup=True
    )
    
    if result["success"]:
        print("✅ 验证通过！")
        print(f"最大差异: {result['details']['max_diff']:.2e}")
        print(f"平均差异: {result['details']['mean_diff']:.2e}")
    else:
        print(f"❌ 验证失败: {result['error']}")
        print(f"失败阶段: {result['stage']}")


def example_debug_mode():
    """调试模式示例"""
    print("\n" + "=" * 60)
    print("示例2: 调试模式（保留临时文件）")
    print("=" * 60)
    
    result = verify_adapter(
        model_type="deepseek_v3",
        model_path="/path/to/DeepSeek-V3",
        num_layers=2,
        device="cpu",
        cleanup=False  # 保留临时文件
    )
    
    if not result["success"]:
        print("\n调试信息：")
        print("临时文件已保留，请检查：")
        print("- test_model/: 测试模型结构")
        print("- quantized_model/: 量化后模型")
        print("- fallback_config.yaml: 量化配置")


def example_generate_only():
    """仅生成测试模型示例"""
    print("\n" + "=" * 60)
    print("示例3: 仅生成测试模型")
    print("=" * 60)
    
    original_model = "/path/to/Llama-3-70B"
    test_model = "/tmp/test_llama3"
    
    success = create_random_weight_model(
        original_model_path=original_model,
        test_model_path=test_model,
        num_layers=2,
        device="cpu"
    )
    
    if success:
        print(f"\n✅ 测试模型已生成: {test_model}")
        print("可用于：")
        print("1. 手动测试适配器")
        print("2. 调试模型结构")
        print("3. 验证tokenizer")


def example_step_by_step():
    """分步生成示例"""
    print("\n" + "=" * 60)
    print("示例4: 分步生成测试模型")
    print("=" * 60)
    
    import os
    
    original_model = "/path/to/Qwen2.5-72B"
    test_model = "/tmp/test_qwen_step_by_step"
    
    # Step 1: 复制非权重文件
    print("\nStep 1: 复制非权重文件...")
    os.makedirs(test_model, exist_ok=True)
    copied = copy_non_safetensor_files(original_model, test_model)
    print(f"复制了 {len(copied)} 个文件")
    
    # Step 2: 缩小配置
    print("\nStep 2: 修改config.json...")
    config = shrink_config_for_test(
        os.path.join(original_model, "config.json"),
        os.path.join(test_model, "config.json"),
        num_layers=2
    )
    print(f"最终配置:")
    print(f"  - hidden_size: {config.get('hidden_size')}")
    print(f"  - num_attention_heads: {config.get('num_attention_heads')}")
    print(f"  - intermediate_size: {config.get('intermediate_size')}")
    
    # Step 3: 生成随机权重
    print("\nStep 3: 生成随机权重...")
    success = create_random_weight_model(
        original_model_path=original_model,
        test_model_path=test_model,
        num_layers=2,
        device="cpu"
    )
    
    if success:
        print(f"\n✅ 测试模型生成完成！")
        print(f"位置: {test_model}")
        print(f"\n可以使用以下命令手动验证:")
        print(f"  python -m msmodelslim quant \\")
        print(f"    --model_path {test_model} \\")
        print(f"    --model_type YOUR_MODEL_TYPE \\")
        print(f"    --config_path fallback_config.yaml")


def example_batch_verify():
    """批量验证示例"""
    print("\n" + "=" * 60)
    print("示例5: 批量验证多个模型")
    print("=" * 60)
    
    models = [
        {"type": "qwen2_5", "path": "/models/Qwen2.5-7B"},
        {"type": "qwen3", "path": "/models/Qwen3-8B"},
        {"type": "deepseek_v3", "path": "/models/DeepSeek-V3"},
    ]
    
    results = []
    for model_info in models:
        print(f"\n验证 {model_info['type']}...")
        result = verify_adapter(
            model_type=model_info['type'],
            model_path=model_info['path'],
            num_layers=2,
            device="cpu"
        )
        results.append((model_info['type'], result))
    
    print("\n" + "=" * 60)
    print("批量验证结果汇总")
    print("=" * 60)
    for model_type, result in results:
        status = "✅ 通过" if result["success"] else "❌ 失败"
        print(f"{model_type:20s} {status}")


if __name__ == "__main__":
    print("模型适配器验证示例")
    print("请根据实际情况修改 model_path 后运行")
    print()
    
    # 取消注释要运行的示例
    # example_basic_verify()
    # example_debug_mode()
    # example_generate_only()
    # example_step_by_step()
    # example_batch_verify()
    
    print("\n提示: 请编辑此文件，取消注释要运行的示例函数")
