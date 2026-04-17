## QuantConfig

### Function
Quantization parameter configuration class, which saves the parameters configured during quantization.

### Prototype
```python
QuantConfig(w_bit=8, a_bit=8, w_signed=True, a_signed=False, w_sym=True, a_sym=False, input_shape=None, act_quant=True, act_method=0, quant_mode=0, disable_names=None, amp_num=0, keep_acc=None, sigma=25, device='cpu')
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| w_bit | Input| Weight quantization bit.| Optional.<br>Data type: int.<br>The default value is **8**. Currently, other bit quantization is not supported, and the value cannot be modified.|
| a_bit | Input| Quantization bit of the activation layer.| Optional.<br>Data type: int.<br>The default value is **8**. Currently, other bit quantization is not supported, and the value cannot be modified.|
| w_signed | Input| Whether to perform symbol quantization on the weight.| Optional.<br>Data type: bool<br>Default value: **True**.|
| a_signed | Input| Whether to perform symbol quantization on the activation value.| Optional.<br>Data type: bool<br>Default value: **False**.<br>You are advised to set this parameter to **False** for relu-based CV models and to **True** for other models.|
| w_sym | Input| Whether to symmetrically quantize the weight.| Optional.<br>Data type: bool<br>Default value: **True**.|
| a_sym | Input| Whether to symmetrically quantize the activation value.| Optional.<br>Data type: bool<br>Default value: **False**.|
| input_shape | Input| Model input shape, which is used to construct virtual data for label-free quantization.<br>(1) Currently, only models with a single input and float data type are supported.<br>(2) For models with multiple inputs or those that require a custom input format, if label-free quantization is required, you can customize the virtual input data and set the calib_data parameter to implement multiple inputs. In this case, you do not need to specify the input_shape.| Optional. This parameter must be specified when the model supports dynamic shape.<br>Data type: list [list].<br>Default value: **[]**.|
| act_quant | Input| Whether to quantize the activation value.| Optional.<br>Data type: bool<br>Default value: **True**.<br>Change is not supported currently.|
| act_method | Input| Quantization method of the activation value.| Optional.<br>Data type: int.<br>The value can be **0** (default), **1**, or **2**.<br>(1) 0 indicates the data-free quantization method (determined by the sigma parameter).<br>(2) 1 indicates the min-max observer method in the label-free scenario. This value is recommended for label-free quantization.<br>(3) 2 indicates the histogram observer method in the label-free scenario.|
| quant_mode | Input| Quantization mode| Optional.<br>Data type: int.<br>The value can be **0** or **1**, and defaults to **0**.<br>(1) 0 indicates the data-free quantization mode.<br>(2) 1 indicates the label-free quantization mode.|
| disable_names | Input|Name of the node to be excluded from quantization, that is, name of the quantization layer that is manually rolled back.<br>If the accuracy is poor, you are advised to roll back quantization-sensitive layers, such as the classification layer, input layer, and detection head layer.| Optional.<br>Data type: list[str].<br>The default value is [].|
| amp_num | Input|Number of quantization layers to be rolled back in mixed precision mode.<br>If the accuracy is significantly reduced, increase the number of layers to be rolled back. It is recommended that three to seven layers be rolled back. If the accuracy does not recover much, increase the number of layers to be rolled back.| Optional.<br>Data type: int.<br>The default value is **0** and cannot be changed.|
| keep_acc | Input| Accuracy retention policy.<br>(1) admm and round_opt are used to improve weight requantization and reduce the weight requantization error. They are recommended in label-free mode to improve the quantization effect.<br>(2) easy_quant is used to improve activation quantization and reduce the activation quantization error. It is recommended in label-free mode and can usually achieve a good effect.| Optional.<br>Data type: dict.<br>The following three policies are supported:<br>(1) admm policy: The data type is [bool, int]. bool indicates whether to enable the policy, and int indicates the number of optimization iterations. (2) easy_quant: The data type is [bool, int]. bool indicates whether to enable the policy, and int indicates the number of optimization iterations. (3) round_opt: The data type is [bool]. bool indicates whether to enable the policy.<br>Input template: keep_acc={'admm': [False, 1000], 'easy_quant': [False, 1000], 'round_opt': False}|
| sigma | Input|Method for label-free quantitative statistics.<br>The recommended value is **0** or **25**. **sigma** is recommended for convolutional models and **min-max** is recommended for transformers models.| Optional.<br>Data type: int.<br>The default value is **25**.<br>(1) When sigma is set to 25, the sigma statistics method is used.<br>(2) When sigma is set to 0, the min-max statistics method is used.|
| device | Input|Device for running the model.| Optional.<br>The value can be ["cpu", "npu"].<br>Data type: str.<br>The default value is "cpu". Note: Currently, only the multimodal quantization scenario supports "npu", and only the NPU is supported in this scenario.|
### Example
```python
from msmodelslim.pytorch.quant.ptq_tools import QuantConfig
disable_names = []
input_shape = [1, 3, 224, 224]
keep_acc={'admm': [False, 1000], 'easy_quant': [False, 1000], 'round_opt': False}
quant_config = QuantConfig(disable_names=disable_names, amp_num=0, input_shape=input_shape, keep_acc=keep_acc)
```
