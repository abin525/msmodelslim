## Calibrator

### Function
Quantization parameter configuration class, which encapsulates quantization algorithms by using the Calibrator class.

### Prototype
```python
Calibrator(model, cfg, calib_data=None, fuse_module_call_back=None)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Model instance to be quantized.| Mandatory.<br>Data type: PyTorch model.|
| cfg | Input| Configured QuantConfig class.| Mandatory.<br>Data type: QuantConfig.|
| calib_data | Input|Model training data. You can input real data or virtual data for label-free quantization.| Optional.<br>Data type: list[list[Torch.Tensor]] or list[Torch.Tensor].<br>If no data is input and **input_shape** is specified in a model that supports a single float input format, label-free quantization is automatically enabled. For a model with multiple inputs or a customized input format, you can randomly construct input data to implement label-free quantization.|
| fuse_module_call_back | Input| User-defined function for BN fusion. This callback function is called before quantization.| Optional.<br>Data type: function.<br>If the model structure is special and is not in the **conv->bn** parallel structure, you need to pass a custom fusion function.|

### Example
```python
from msmodelslim.pytorch.quant.ptq_tools import QuantConfig, Calibrator
disable_names = []
input_shape = [1, 3, 224, 224]
quant_config = QuantConfig(disable_names=disable_names, amp_num=0, input_shape=input_shape)
calib_data = []
image = cv2.imdecode(np.fromfile("./random_image.jpg", dtype=np.uint8), 1)
image = cv2.resize(image, (224, 224,), interpolation=cv2.INTER_CUBIC)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
image = torch.from_numpy(image).permute(2, 0, 1)/255
image = image.unsqueeze(0)
calib_data.append([image])     # Input a random image data to improve the accuracy.
calibrator = Calibrator(model, quant_config, calib_data=calib_data)
```
