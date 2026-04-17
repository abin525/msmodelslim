# Release Notes
## Version Mapping
### Product Version


| Product Name       | Version           | Version type.|
|-------------|----------------|------|
| msModelSlim | 26.0.0.alpha01 | Internal test version|
| msModelSlim | 8.3.0          | Official version|

### Related Product Versions

| msModelSlim version| CANN Version| PyTorch Version         | torch_npu version   | Python version        | Transformers version|
|---------------|--------|-------------------|----------------|------------------|----------------|
| 26.0.0.alpha01         | No longer required  | Depending on the specific model. For details, see the related model documentation.| Depending on the specific model. For details, see the related model documentation.| Python 3.10, 3.11| Depending on the specific model. For details, see the case description of the corresponding model in the [example](../../example) directory.|
| 8.3.0         | 8.2.RC1 or later| Depending on the specific model. For details, see the related model documentation.| Depending on the specific model. For details, see the related model documentation.| Python 3.10, 3.11| Depending on the specific model. For details, see the case description of the corresponding model in the [example](../../example) directory.|

## Version Compatibility

None

## Feature Updates

### 26.0.0.alpha01
1. Qwen3-VL-32B-Instruct W8A8 quantization is supported.
2. Automatic tuning of quantization accuracy feedback is supported. The optimal quantization configuration can be automatically searched based on the accuracy requirements.
3. The multi-modal understanding model can be quantized and accessed independently.
4. One-click quantization supports multi-card quantization and distributed layer-wise quantization, improving the quantization efficiency of large models.
5. DeepSeek-V3.2 W8A8 quantization is supported. It can be executed with 64 GB GPU memory and 100 GB memory on a single card.
6. DeepSeek-V3.2-Exp W4A8 quantization is supported. It can be executed with 64 GB GPU memory and 100 GB memory on a single card.
7. Qwen3-VL-235B-A22B W8A8 quantization is supported.

### 8.3.0

1. W8A8 quantization of the DeepSeek-V3.2-Exp model
2. W8A8C8 quantization of the DeepSeek-V3.1 model
3. W8A8C8 quantization of the Qwen3-32B model
4. W8A8 quantization of the Qwen3-Next-80B model
5. W4A8C8 quantization of the DeepSeek-R1-0528 model
