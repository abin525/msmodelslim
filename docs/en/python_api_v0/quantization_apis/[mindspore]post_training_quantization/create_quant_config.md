## create_quant_config

### Description
Finds all quantization-capable layers in a graph, creates a quantization configuration file, and writes the quantization configuration of the quantization-capable layers to the configuration file.

### Prototype
```python
create_quant_config(config_file, model)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| config_file | Input| Path of the quantization configuration file, including the file name. Mandatory.| Data type: string The configuration file must be a .json file. If the file already exists in the path, the existing file will be overwritten when this API is called.|
| model | Input| Model instance to be quantized. Mandatory.| Data type: MindSpore model.|


### Example
```python
from msmodelslim.mindspore.quant.ptq_quant.create_config import create_quant_config
model = SampleModel()
config_file = "./test_config_file.json"
create_quant_config(config_file, model)
```
