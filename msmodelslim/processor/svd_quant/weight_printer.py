#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import torch
from typing import Any


class LayerWeightPrinter:
    """简化的权重打印器，仅获取模块并打印其权重信息"""

    def __init__(self, config=None):
        """初始化打印器（保留config参数以兼容原有调用方式）"""
        self.config = config

    def print_layer_weights(self, request):
        """获取request.module并打印其权重信息"""
        # 获取目标模块
        module = request.module
        if module is None:
            print(f"【{request.name}】模块为空，无权重可打印")
            return

        print(f"\n========== 【{request.name}】模块权重信息 ==========")

        # 遍历模块的所有参数（权重）并打印
        for name, param in module.named_parameters():
            # 只打印权重（weight），偏置（bias）可根据需要选择是否保留
            if "weight" in name.lower():
                print(f"\n参数名: {name}")
                print(f"形状: {param.shape}")
                print(f"数据类型: {param.dtype}")
                print(f"设备: {param.device}")
                # 打印前5个元素（避免权重过大刷屏）
                print(f"前5个元素值: {param.flatten()[:5].cpu().numpy()}")
                print(f"参数总数: {param.numel()}")
                print("-" * 60)

        # 打印模块的基本信息
        print(f"\n【{request.name}】模块类型: {type(module).__name__}")
        print(f"模块可训练参数总数: {sum(p.numel() for p in module.parameters() if p.requires_grad)}")
        print("=" * 70 + "\n")


# # # ------------------- 测试示例（可直接运行） -------------------
# if __name__ == "__main__":
#     # 模拟request对象（仅用于测试）
#     class MockRequest:
#         def __init__(self, name, module):
#             self.name = name
#             self.module = module
# 
# 
#     # 创建测试模块（线性层）
#     test_module = torch.nn.Linear(10, 5)
#     # 模拟request
#     mock_request = MockRequest(name="test_linear_layer", module=test_module)
# 
#     # 实例化并调用打印函数
#     printer = LayerWeightPrinter()
#     printer.print_layer_weights(mock_request)