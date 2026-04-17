## save_qsin_qat_model

### Description
This API is used to save a quantized model as an ONNX model that can be inferred on the Ascend hardware.

### Prototype
```python
save_qsin_qat_model(model, save_onnx_name, dummy_input, saved_ckpt, input_names)
```

### Parameters
| Parameter           | Input/Return| Description| Constraints                     |
|----------------| ------ | ------ |---------------------------|
| model          | Input| Model instance to be quantized.| Mandatory.<br>Data type: PyTorch model.   |
| save_onnx_name |Input|Name of the .onnx model to be saved after quantization.| Mandatory.<br>Data type: str.         |
| dummy_input    |Input|Input shape of the quantized model.| Mandatory.<br>Data type: torch.Tensor.|
|saved_ckpt|Input|Saved quantization weight.| Mandatory.<br>Data type: str.         |
|input_names|Input|Input name of ONNX.| Mandatory.<br>Data type: list of str.    |


### Example
```python
from msmodelslim.pytorch.quant.qat_tools import save_qsin_qat_model
save_onnx_name='./dest.onnx'      # Change the file name and path as required.
dummy_input = torch.ones([batch_size, 3, 224, 224]).type(torch.float32)
saved_ckpt = './saved_ckpt.pth'     # Change the file name and path as required.
input_names=['input']        # Change the file name as required.
save_qsin_qat_model(model, save_onnx_name, dummy_input, saved_ckpt, input_names)
```
