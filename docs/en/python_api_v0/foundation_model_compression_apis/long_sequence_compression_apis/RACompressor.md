## RACompressor

### Description
Compression parameter configuration class. You can obtain the weight file (.pt file) required for long-sequence compression using RACompressor.

### Prototype
```python
RACompressor(model, cfg)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Supported model.<br>Note: The NPU loading mode is not supported.| Mandatory.<br>Model type: PyTorch model.|
| cfg | Input| RACompressConfig configuration.| Mandatory.<br>Data type: int<br>Configuration class: RACompressConfig.|


### Example
```python
from msmodelslim.pytorch.ra_compression import RACompressConfig, RACompressor
model = AutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path="baichuan2-13b/float_path/", 
                                             local_files_only=True).float().cpu() # Set this parameter based on the actual model path.
config = RACompressConfig(theta=0.00001, alpha=100)
ra = RACompressor(model,config) 
```
