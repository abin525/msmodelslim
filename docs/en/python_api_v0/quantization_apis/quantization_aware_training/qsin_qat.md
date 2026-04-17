## qsin_qat

### Description
This API is used to quantize a model provided by users based on the configured quantization parameters.

### Prototype
```python
qsin_qat(model, quant_config, quant_logger)
```

### Parameters
| Parameter    | Input/Return| Description                                                     | Constraints                  |
|---------| ------ |---------------------------------------------------------|------------------------|
| model   | Input| Model instance to be quantized.| Mandatory.<br>Data type: PyTorch model.|
|quant_config|Input|Quantization parameter configuration.| Mandatory.<br>Data type: config.   |
|quant_logger|Input|Quantization output logs.| Mandatory.<br>Data type: log.      |



### Example
```python
from msmodelslim.pytorch.quant.qat_tools import qsin_qat, QatConfig, get_logger
from torchvision.models import resnet50
import torch
model=resnet50()
quant_config = QatConfig()
quant_logger = get_logger()
model = qsin_qat(model, quant_config, quant_logger)
```
