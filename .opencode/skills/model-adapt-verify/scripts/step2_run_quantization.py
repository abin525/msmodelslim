#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
验证流程步骤2：执行全回退量化

使用全回退配置执行量化，验证适配器的量化流程是否能跑通。
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path


FALLBACK_CONFIG = """apiversion: modelslim_v1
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


def create_fallback_config(config_path: str) -> bool:
    """创建全回退量化配置"""
    try:
        os.makedirs(os.path.dirname(config_path) or ".", exist_ok=True)
        with open(config_path, 'w') as f:
            f.write(FALLBACK_CONFIG)
        print(f"[OK] 量化配置已创建: {config_path}")
        return True
    except Exception as e:
        print(f"[ERROR] 创建量化配置失败: {e}")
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
    
    Args:
        model_path: 测试模型路径
        save_path: 量化结果保存路径
        model_type: 模型类型
        config_path: 量化配置文件路径
        device: 设备类型
        
    Returns:
        bool: 是否成功
    """
    print("=" * 60)
    print("步骤2: 执行全回退量化")
    print("=" * 60)
    print(f"[INFO] 输入模型: {model_path}")
    print(f"[INFO] 输出路径: {save_path}")
    print(f"[INFO] 模型类型: {model_type}")
    print(f"[INFO] 设备: {device}")
    print(f"[INFO] 量化配置: {config_path}")
    
    # 检查输入
    if not os.path.exists(model_path):
        print(f"[ERROR] 输入模型不存在: {model_path}")
        return False
    
    if not os.path.exists(config_path):
        print(f"[ERROR] 量化配置不存在: {config_path}")
        return False
    
    # 创建输出目录
    os.makedirs(save_path, exist_ok=True)
    
    # 构建命令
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
    
    print(f"\n[CMD] {' '.join(cmd)}")
    print()
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600  # 10分钟超时
        )
        
        if result.returncode != 0:
            print(f"[ERROR] 量化执行失败")
            print(f"\n[STDOUT]\n{result.stdout}")
            print(f"\n[STDERR]\n{result.stderr}")
            return False
        
        # 检查输出
        output_files = list(Path(save_path).glob("*.safetensors"))
        if not output_files:
            print(f"[WARNING] 未检测到输出权重文件")
        else:
            print(f"[OK] 检测到 {len(output_files)} 个输出权重文件")
        
        print(f"\n[OK] 量化执行成功!")
        print(f"[OK] 输出位置: {save_path}")
        return True
        
    except subprocess.TimeoutExpired:
        print(f"[ERROR] 量化执行超时（超过10分钟）")
        return False
    except Exception as e:
        print(f"[ERROR] 量化执行异常: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="步骤2: 执行全回退量化",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-path", required=True, help="测试模型路径")
    parser.add_argument("--output-path", required=True, help="量化结果保存路径")
    parser.add_argument("--model-type", required=True, help="模型类型")
    parser.add_argument("--config-path", help="量化配置文件路径（可选，默认自动生成）")
    parser.add_argument("--device", default="cpu", help="设备类型，默认cpu")
    
    args = parser.parse_args()
    
    # 如果没有指定配置，创建临时配置
    config_path = args.config_path
    if not config_path:
        config_path = os.path.join(args.output_path, "fallback_config.yaml")
        if not create_fallback_config(config_path):
            return 1
    
    success = run_quantization(
        model_path=args.model_path,
        save_path=args.output_path,
        model_type=args.model_type,
        config_path=config_path,
        device=args.device
    )
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
