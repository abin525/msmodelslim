# TransformersModel 方法参考

TransformersModel位于`msmodelslim/model/common/transformers.py`，为基于HuggingFace Transformers的模型提供通用实现。

## 属性

### config
```python
self.config: PretrainedConfig
```
从模型路径加载的配置对象，包含模型的所有配置参数（hidden_size, num_hidden_layers, num_attention_heads等）。

### tokenizer
```python
self.tokenizer: PreTrainedTokenizerBase
```
从模型路径加载的分词器。

### model_pedigree
```python
self.model_pedigree: str
```
模型的家族类型（如qwen3, llama等），从model_type提取的前缀。

### model_type
```python
self.model_type: str
```
模型类型标识。

## 核心方法

### _load_config
```python
def _load_config(self, trust_remote_code=False) -> PretrainedConfig
```
加载模型配置。

**使用场景**: 需要访问模型配置时自动调用。

### _load_tokenizer
```python
def _load_tokenizer(self, trust_remote_code=False) -> PreTrainedTokenizerBase
```
加载分词器。

**默认行为**:
- use_fast=False
- legacy=False
- 支持远程代码

### _load_model
```python
def _load_model(self, device: DeviceType) -> PreTrainedModel
```
加载模型到指定设备。

**参数**:
- device: DeviceType.NPU 或 DeviceType.CPU

**实现细节**:
```python
device_map = "auto" if device == DeviceType.NPU else "cpu"
# 使用SafeGenerator安全加载
torch_dtype="auto"
low_cpu_mem_usage=True
```

### _enable_kv_cache
```python
def _enable_kv_cache(self, model: nn.Module, enable: bool)
```
启用或禁用KV Cache。

**实现**: 设置`model.model.config.use_cache`

## 数据处理方法

### _get_tokenized_data
```python
def _get_tokenized_data(self, 
                        calib_list: List[str], 
                        device: DeviceType,
                        input_ids_name='input_ids',
                        attention_mask_name='attention_mask') -> List[Any]
```
将文本列表转换为tokenized输入。

**返回格式**: 
```python
[[input_ids, attention_mask], ...]
```

**使用示例**:
```python
def handle_dataset(self, dataset, device=DeviceType.NPU):
    return self._get_tokenized_data(dataset, device)
```

### _get_padding_data
```python
def _get_padding_data(self, 
                      calib_list: List[str], 
                      device: DeviceType = DeviceType.NPU)
```
获取填充后的校准数据。

**功能**: 将不同长度的输入填充到相同长度，便于批处理。

**返回**: 填充后的input_ids列表

### _get_batch_tokenized_data
```python
def _get_batch_tokenized_data(self,
                              calib_list: List[str],
                              batch_size: int,
                              device: DeviceType)
```
获取批处理的tokenized数据。

**功能**: 将数据分批处理，每批batch_size条。

**返回**: 分批后的数据列表

## 模型信息方法

### get_global_model_torch_dtype
```python
def get_global_model_torch_dtype(self) -> torch.dtype
```
获取模型的torch数据类型。

**逻辑**:
1. 优先读取`self.config.torch_dtype`
2. 如果是字符串，转换为torch.dtype
3. 默认为float32

**映射关系**:
- "float32" → torch.float32
- "float16" → torch.float16
- "bfloat16" → torch.bfloat16

### _get_model_type
```python
def _get_model_type(self, model_type: str) -> str
```
获取模型类型。

**逻辑**:
- 如果model_type为None，从config.model_type获取
- 否则返回传入的model_type

### _get_model_pedigree
```python
def _get_model_pedigree(self, model_type: str) -> str
```
获取模型家族类型。

**逻辑**:
- 提取model_type的前缀字母部分
- 转换为小写

**示例**:
- "Qwen3-32B" → "qwen"
- "Llama-2-7B" → "llama"

## 使用示例

### 基础适配器
```python
from msmodelslim.model.common.transformers import TransformersModel
from msmodelslim.model.interface_hub import ModelSlimPipelineInterfaceV1
from msmodelslim.utils.logging import logger_setter

@logger_setter()
class MyModelAdapter(TransformersModel, ModelSlimPipelineInterfaceV1):
    def handle_dataset(self, dataset, device=DeviceType.NPU):
        return self._get_tokenized_data(dataset, device)
    
    def init_model(self, device=DeviceType.NPU):
        return self._load_model(device)
    
    def generate_model_visit(self, model):
        from msmodelslim.model.common.layer_wise_forward import generated_decoder_layer_visit_func
        yield from generated_decoder_layer_visit_func(model)
    
    def generate_model_forward(self, model, inputs):
        from msmodelslim.model.common.layer_wise_forward import transformers_generated_forward_func
        yield from transformers_generated_forward_func(model, inputs)
    
    def enable_kv_cache(self, model, need_kv_cache):
        return self._enable_kv_cache(model, need_kv_cache)
```

### 自定义分词器
```python
def _load_tokenizer(self, trust_remote_code=False):
    return SafeGenerator.get_tokenizer_from_pretrained(
        model_path=str(self.model_path),
        use_fast=False,
        legacy=False,
        padding_side='left',  # 自定义填充方向
        pad_token='<|extra_0|>',  # 自定义pad_token
        eos_token='<|endoftext|>',  # 自定义eos_token
        trust_remote_code=trust_remote_code)
```

## 注意事项

1. **设备映射**: `_load_model`使用`device_map="auto"`自动分配设备
2. **内存优化**: 使用`low_cpu_mem_usage=True`减少CPU内存占用
3. **安全加载**: 通过`SafeGenerator`安全加载模型，支持trust_remote_code控制
4. **延迟加载**: config和tokenizer在`__init__`中加载，模型在`init_model`中加载
