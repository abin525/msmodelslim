# Release Notes

## Version Mapping

### Product Version

| Product Name       | Version           | Version type.|
|-------------|----------------|------|
| msModelSlim | 26.0.0.alpha02 | Internal test version|
| msModelSlim | 26.0.0.alpha01 | Internal test version|
| msModelSlim | 8.3.0          | Official version|

### Related Product Versions

| msModelSlim version| CANN Version| PyTorch Version         | torch_npu version   | Python version        | Transformers version|
|---------------|--------|-------------------|----------------|------------------|----------------|
| 26.0.0.alpha02         | No dependency on specific versions| It is related to the specific model. For details, see the related model documentation.| It is related to the specific model. For details, see the related model documentation.| Python 3.10, 3.11| It is related to the specific model. For details, see the case description of the corresponding model in the [example](https://gitcode.com/Ascend/msmodelslim/tree/master/example) directory.|
| 26.0.0.alpha01         | No dependency on specific versions| It is related to the specific model. For details, see the related model documentation.| It is related to the specific model. For details, see the related model documentation.| Python 3.10, 3.11| It is related to the specific model. For details, see the case description of the corresponding model in the [example](https://gitcode.com/Ascend/msmodelslim/tree/master/example) directory.|
| 8.3.0         | 8.2.RC1 or later| It is related to the specific model. For details, see the related model documentation.| It is related to the specific model. For details, see the related model documentation.| Python 3.10, 3.11| It is related to the specific model. For details, see the case description of the corresponding model in the [example](https://gitcode.com/Ascend/msmodelslim/tree/master/example) directory.|

### Obtaining the .whl package

|       Version       |     Download Link          |        Checksum                |
|:--------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------:|:----------------------------------------------------------------:|
| 26.0.0-alpha.2 | [msmodelslim-26.0.0a2-py3-none-any.whl](https://gitcode.com/Ascend/msmodelslim/releases/download/tag_mindstudio_26.0.0.alpha02/msmodelslim-26.0.0a2-py3-none-any.whl) | 4711edb30c4354fcb99fb69a2e0351561b013bb1298d6f54a0ee409bf979a264 |
| 26.0.0-alpha.1 | [msmodelslim-26.0.0a1-py3-none-any.whl](https://gitcode.com/Ascend/msmodelslim/releases/download/tag_MindStudio_26.0.0-alpha.1/msmodelslim-26.0.0a1-py3-none-any.whl) | 60383c42bf103cf2f78304b3b974e2dac0190f0f20706a5ef347e55855048f42 |

For details, see [release](https://gitcode.com/Ascend/msmodelslim/releases?presetConfig={%22tags%22:32,%22release%22:2).

## Version Compatibility

None

## Feature Updates

### 26.0.0.alpha02

1. The custom practice directory can be introduced through the entry point to build the foundation of the model_adapter plugin capability.
2. The automatic tuning function is optimized.
3. The W4A8 quantization of the Qwen3-Coder-480B model and the W8A8 quantization of the Qwen3.5 MOE model are supported.
4. The W8A8 quantization of the GLM-4.7 model and the W4A8 quantization of the GLM-5 model are supported.
5. The W8A8 quantization of the Qwen2.5-Omni-7B model and the W8A8 quantization of the Qwen3-Omni-30B-A3B model are supported.

### 26.0.0.alpha01

1. Qwen3-VL-32B-Instruct W8A8 quantization is supported.
2. Automatic tuning based on quantization accuracy feedback is supported. The optimal quantization configuration can be automatically searched for based on accuracy requirements.
3. The multi-modal understanding model can be quantized independently, and the quantization access of the multi-modal understanding model is supported.
4. One-click quantization supports multi-card quantization and distributed layer-wise quantization, improving the quantization efficiency of large models.
5. DeepSeek-V3.2 W8A8 quantization is supported, and can be performed with 64 GB GPU memory and 100 GB memory on a single card.
6. DeepSeek-V3.2-Exp W4A8 quantization is supported, and can be performed with 64 GB GPU memory and 100 GB memory on a single card.
7. Qwen3-VL-235B-A22B W8A8 quantization is supported.

### 8.3.0

1. W8A8 quantization of the DeepSeek-V3.2-Exp model
2. W8A8C8 quantization of the DeepSeek-V3.1 model
3. W8A8C8 quantization of the Qwen3-32B model
4. W8A8 quantization of the Qwen3-Next-80B model
5. W4A8C8 quantization of the DeepSeek-R1-0528 model
