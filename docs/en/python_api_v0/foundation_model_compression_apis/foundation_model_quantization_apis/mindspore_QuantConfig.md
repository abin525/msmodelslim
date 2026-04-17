## QuantConfig

### Function
Quantization parameter configuration class, which saves the parameters configured during quantization.

### Prototype
```python
QuantConfig(disable_names=None, fraction=0.01)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| disable_names | Input| Name of the node to be excluded from quantization, that is, name of the quantization layer that is manually rolled back.<br>If the accuracy is poor, you are advised to roll back quantization-sensitive layers, such as the classification layer, input layer, and detection head layer.| Optional.<br>Data type: object.|
| fraction | Input| Sparse quantization precision control.|  Optional.<br>Data type: float.<br>Value range: [0.01, 0.1].|

### Example
```python
from msmodelslim.mindspore.llm_ptq import Calibrator, QuantConfig
quant_config = QuantConfig(disable_names=["lm_head"], fraction=0.04)
```
