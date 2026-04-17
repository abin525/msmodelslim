## QatConfig

### Description
Quantization parameter configuration class, which saves the parameters configured during quantization.

### Prototype
```python
QatConfig(w_bit=8, a_bit=8, a_sym=False, amp_num=0, steps=1, ema=0.99, is_forward=False, ignore_head_tail_node=False, disable_names=None, has_init_quant=False, quant_mode=True, grad_scale=0.0, compressed_model_checkpoint=None, opset_version=11, save_params=False, input_names=None, output_names=None, save_onnx_name=None)
```

### Parameters
| Parameter    | Input/Return| Description                                                      | Constraints                                           |
|---------| ------ |----------------------------------------------------------|-------------------------------------------------|
| w_bit   | Input| Weight quantization bit.                                                | Optional.<br> Data type: int.<br>The default value is 8, which cannot be changed.               |
| a_bit   | Input| Quantization bit of the activation layer.                                               | Optional.<br>Data type: int.<br>The default value is 8, which cannot be changed.                |
| a_sym   | Input| Whether the activation value is symmetrically quantized.                                              | Optional.<br>Data type: bool<br>The default value is False.                 |
| amp_num | Input| Number of automatic rollback layers.<br>If the accuracy is greatly reduced, you can increase the number of rollback layers. It is recommended that one to three layers be rolled back first. If the accuracy is not significantly improved, increase the number of rollback layers.| Optional.<br>Data type: int.<br>The value range is [0, 10]. The default value is 0, and the value can be 1, 2, 3, and so on.|
| steps   | Input| Number of automatic rollback steps.| Optional.<br>Data type: int.<br>The default value is 1. The value must be greater than or equal to 1.            |
| ema   | Input| Parameter in the Adam optimizer, that is, the exponentially weighted average.| Optional.<br> Data type: float.<br>The value range is [0.1, 1.0]. The default value is 0.99. |
| is_forward   | Input|Whether to perform forward propagation based on mmdetection.| Optional.<br>Data type: bool<br>The default value is False.                 |
|ignore_head_tail_node|Input|Whether to ignore the input and output layers without performing quantization.| Optional.<br>Data type: bool<br>The default value is False.                 |
|disable_names|Input|Name of the node to be excluded from quantization, that is, name of the quantization layer that is manually rolled back.<br> If the accuracy decreases significantly, select the quantization layer to be rolled back.| Optional.<br>Data type: list[str].<br>The default value is None.             |
|has_init_quant|Input|Whether quantization initialization has been performed on the model.| Optional.<br>Data type: bool<br>The default value is False.                 |
|quant_mode|Inputs|Whether to enable the quantization mode.| Optional.<br>Data type: bool<br>The default value is True.                 |
|grad_scale|Inputs|Gradient compensation strength.| Optional.<br>Data type: float.<br>The default value is 0.0. You are advised to set this parameter to 0.001.      |
|compressed_model_checkpoint|Inputs|Weight file and path of the fake-quantized model to be exported as an ONNX model.| Optional.<br>Data type: string.<br>The default value is None.                |
|opset_version|Inputs|Version number of the exported ONNX model. The corresponding ONNX version must be installed in advance.| Optional.<br>Data type: int.<br>The value can be 11 or 13. The default value is 11.     |
|save_params|Inputs|Whether to save quantization-related parameters as an .npy file during export.| Optional.<br>Data type: bool<br>The default value is False.                 |
|input_names|Input name of the ONNX model.| Optional.<br>Data type: list[str].<br>The default value is None.              |
|output_names|Inputs|Output name of the ONNX model.| Optional.<br>Data type: list[str].<br>The default value is None.              |
|save_onnx_name|Inputs|Weight of the fake quantized model.| Optional.<br>Data type: str.<br>The default value is None.                   |


### Example
```python
from msmodelslim.pytorch.quant.qat_tools import QatConfig
quant_config = QatConfig(grad_scale=0.001)
```
