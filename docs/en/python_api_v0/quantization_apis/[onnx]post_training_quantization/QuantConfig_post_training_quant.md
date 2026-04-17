## QuantConfig

### Function
Quantization parameter configuration class, which saves the parameters configured during quantization.

### Prototype
```python
QuantConfig(quant_mode=1, is_signed_quant=True, is_per_channel=True, calib_data=None, calib_method=0, quantize_nodes=None, exclude_nodes=None, amp_num=0, is_optimize_graph=True, is_quant_depthwise_conv=True, input_shape=None, is_dynamic_shape=False)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| quant_mode | Input| Quantization mode| Optional.<br>Data type: int.<br>The value can be **0** or **1** (default).<br>The value **1** indicates label-free quantization. The value **0** indicates data-free quantization.|
| is_signed_quant | Input| Indicates whether to activate symbol quantization.| Optional.<br>Data type: bool<br>The default value is True. False indicates uint8 quantization, and True indicates int8 quantization.<br>You are advised to set this parameter to **True** for CNN models and **False** for Transformer models.|
| is_per_channel | Input| Indicates whether to quantize weights by enabling **per_channel**.| Optional.<br>Data type: bool<br>Default value: **True**.|
| calib_data | Input| Calibration data.| Optional.<br>Data type: list. The default value is **[]**.<br>For a single-input model, set this parameter to [[input1]]. For a multi-input model, set this parameter to [[input1,input2,input3]].<br>If this parameter is left blank, calibration data is randomly generated.|
| calib_method | Input| Calibration method.| Optional.<br>Data type: int.<br>The value can be **0** (default), **1**, or **2**.<br>(1) 0 indicates min-max calibration. (2) 1 indicates percentile. (3) 2 indicates entropy.|
| quantize_nodes | Input| Node to be quantized.| Optional.<br>Data type: list<br>The default value is **[]**. This parameter is valid only when the list is not empty.|
| exclude_nodes | Input| Name of the node to be excluded from quantization.| Optional.<br>Data type: list<br>The default value is **[]**.|
| amp_num | Input| Number of quantization layers to be rolled back in mixed precision mode.| Optional.<br>Data type: int.<br>The default value is **0** and cannot be changed. If the accuracy is significantly reduced, you can increase the value of this parameter to reduce the number of quantization layers.|
| is_optimize_graph | Input| Indicates whether to optimize the graph.| Data type: bool. The default value is **True**.|
| is_quant_depthwise_conv | Inputs| Whether to quantize the DepthwiseConv operator.|Optional.<br>Data type: bool<br>Default value: **True**. If the model contains the DepthwiseConv operator and the accuracy drop is large after quantization, you can set this parameter to False.|
| input_shape | Inputs| When the input model supports dynamic shape, you need to specify the input_shape parameter to generate the calibration data for quantization.|Optional. This parameter must be specified when the model supports dynamic shape.<br>Type: list [list].<br>Default value: [].<br>If the model has multiple inputs, specify the input_shape in sequence, for example, [[1, 3,224, 224], [1, 3, 640, 640]].|
| is_dynamic_shape | Inputs| Specifies whether the input model supports dynamic shape.|Optional. If the input model supports dynamic shape, the parameter **input_shape** must also be specified.<br>Data type: bool<br>Default value: **False**.<br>**True**: The input model supports dynamic shape. **False**: The input model supports static shape.|


### Example
```python
from msmodelslim.onnx.post_training_quant import QuantConfig
def custom_read_data():
    calib_data = []
    # TODO: Read the dataset, preprocess the data, and save the data to calib_data.
    return calib_data
calib_data = custom_read_data() 
quant_config = QuantConfig(calib_data=calib_data, amp_num=5)
```
