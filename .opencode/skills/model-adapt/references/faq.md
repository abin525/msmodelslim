# 常见问题 (FAQ)

## 基础问题

### Q: 什么情况下需要创建模型适配器？

A: 当你要将一个新的HuggingFace Transformers模型接入msModelSlim量化流程时，需要创建模型适配器。如果模型结构与已有适配器支持的模型相似（如基于Llama架构），可以尝试复用现有适配器。

### Q: 最简单的模型适配器需要实现哪些方法？

A: 最少需要实现`ModelSlimPipelineInterfaceV1`的5个方法：
1. `handle_dataset` - 处理校准数据
2. `init_model` - 初始化模型
3. `generate_model_visit` - 模型分段访问
4. `generate_model_forward` - 模型前向分段
5. `enable_kv_cache` - 启用/禁用KV Cache

### Q: 如何确定模型架构是否与现有适配器兼容？

A: 检查以下几点：
1. 模型的`config.json`中`architectures`字段
2. DecoderLayer类的名称（通常包含"DecoderLayer"）
3. 注意力层和MLP层的命名模式
4. 归一化层的位置（Pre-LN或Post-LN）

## 实现问题

### Q: `generate_model_visit`和`generate_model_forward`的区别？

A:
- `generate_model_visit`: 用于模型修改（如插入量化模块），按模块yield
- `generate_model_forward`: 用于模型校准（如收集激活值），按前向步骤yield
- 两者yield的顺序必须一致！

### Q: 如何处理非标准Decoder架构？

A: 如果模型不使用标准的`DecoderLayer`命名，可以自定义`generate_model_visit`：

```python
def generate_model_visit(self, model):
    # 自定义查找逻辑
    blocks = [
        (name, module)
        for name, module in model.named_modules()
        if 'MyCustomBlock' in module.__class__.__name__
    ]
    for name, block in blocks:
        yield ProcessRequest(name, block, tuple(), {})
```

### Q: 模型加载时出现`trust_remote_code`问题？

A: 在config.ini中注册模型时，通过`--trust_remote_code`参数控制。在适配器中通过`self.trust_remote_code`访问。

### Q: 如何处理视觉语言模型(VLM)？

A: VLM需要继承`VLMBaseModelAdapter`而不是`TransformersModel`，并实现`MultimodalSDPipelineInterface`。

## 配置问题

### Q: 如何在config.ini中注册多个相关模型？

A: 使用逗号分隔模型名称：
```ini
[ModelAdapter]
my_model = MyModel-7B, MyModel-13B, MyModel-70B-Instruct
```

### Q: 如何指定transformers版本依赖？

A: 在`[ModelAdapterDependencies]`部分添加：
```ini
[ModelAdapterDependencies]
my_model = {"transformers": ">=4.40.0"}
```

### Q: 修改config.ini后需要重新安装吗？

A: 是的，config.ini在setup.py中被读取并转换为entry_points。修改后需要重新安装：
```bash
pip install -e .
```

## 调试问题

### Q: 如何调试适配器？

A:
1. 使用默认适配器测试：`--model_type default`
2. 添加日志：`get_logger().info("message")`
3. 使用小模型快速验证

### Q: 出现`InvalidModelError`错误？

A: 检查：
1. 模型路径是否正确
2. config.json是否完整
3. 必要的字段（hidden_size, num_attention_heads等）是否存在

### Q: 量化后精度下降严重？

A: 可能原因：
1. 适配器的模型分段不正确
2. 缺少SmoothQuant等算法的配置
3. 校准数据不足或不合适
4. 敏感层未排除

## 高级问题

### Q: 如何实现SmoothQuant？

A: 继承`SmoothQuantInterface`并实现：
```python
def get_adapter_config_for_subgraph(self):
    configs = []
    for layer_idx in range(self.config.num_hidden_layers):
        # Norm-Linear配置
        norm_linear = MappingConfig(
            source=f"model.layers.{layer_idx}.input_layernorm",
            targets=[f"model.layers.{layer_idx}.self_attn.q_proj",
                    f"model.layers.{layer_idx}.self_attn.k_proj",
                    f"model.layers.{layer_idx}.self_attn.v_proj"]
        )
        configs.append(AdapterConfig(
            subgraph_type="norm-linear",
            mapping=norm_linear
        ))
    return configs
```

### Q: 如何处理MoE模型？

A: MoE模型需要特殊处理：
1. 在`generate_model_visit`中处理Expert层
2. 可能需要自定义`load_model`逻辑
3. 参考`DeepSeekV3ModelAdapter`的实现

### Q: 如何处理多模态生成模型（如FLUX）？

A: 需要：
1. 继承`BaseModelAdapter`（不是TransformersModel）
2. 实现`MultimodalSDPipelineInterface`
3. 使用`diffusers`库加载pipeline
4. 自定义推理流程

## 最佳实践

### Q: 创建适配器的推荐步骤？

A:
1. 找到最相似的现有适配器作为参考
2. 复制简单适配器模板
3. 实现基础5个方法，测试W8A8量化
4. 根据需要添加高级算法接口
5. 在config.ini中注册
6. 使用实际模型完整测试

### Q: 如何验证适配器是否正确？

A: 检查清单：
- [ ] 模型能正常加载
- [ ] 校准数据能正常处理
- [ ] generate_model_visit和generate_model_forward的yield顺序一致
- [ ] W8A8量化能正常完成
- [ ] 量化后模型能正常推理

### Q: 适配器性能优化建议？

A:
1. 使用`@logger_setter()`装饰器统一管理日志
2. 复用TransformersModel的方法避免重复代码
3. 合理使用异常处理（`exception_handler`）
4. 对于大模型，考虑延迟加载策略
