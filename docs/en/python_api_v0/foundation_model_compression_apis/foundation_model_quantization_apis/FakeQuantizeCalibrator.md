## FakeQuantizeCalibrator

### Function
Converts a floating-point model into a fake-quantized model based on the quantization weights.

### Prototype
```python
FakeQuantizeCalibrator(model, dev_id, dev_type, description, safetensor)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Model.| Mandatory.<br>Data type: nn.Module.|
| dev_id | Input| Device ID.| Mandatory.<br>Data type: int<br>This parameter is valid only when dev_type is set to npu. The device ID specified by dev_id has a higher priority than the device ID specified by the environment variable.|
| dev_type | Input| Device type.| Mandatory.<br>Data type: str.<br>The value can be ['cpu', 'npu']. The default value is 'cpu'.|
| description | Input| Quantized model description file in JSON format.| Mandatory.<br>Data type: dict.|
| safetensor | Input| Weight file in .safetensors format generated after quantization.| Mandatory.<br>Data type: dict.|

### Example
Configure all parameters during QuantConfig initialization as required.
```python
import torch
import json
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import FakeQuantizeCalibrator
if __name__ == '__main__':
    fp16_path = './chatglm2_6b/' # File path.
    model = AutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path=fp16_path, 
                                                 local_files_only=True, 
                                                 torch_dtype=torch.float32).cpu()
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=fp16_path, local_files_only=True,)
    safetensor_dic = load_file('./quant_model_weight_w8a16.safetensors') # uses the load_file() function to read a file in safetensor format and parse it into a dictionary.
    with open('./quant_model_description_w8a16.json', 'r', encoding='utf-8') as file:
        description_dic = json.load(file) # Use the json.load() function to read the file and parse it into a dictionary.
    fakecalibrator = FakeQuantizeCalibrator(model, None, "cpu", description_dic, safetensor_dic)
    model = fakecalibrator.model
```
