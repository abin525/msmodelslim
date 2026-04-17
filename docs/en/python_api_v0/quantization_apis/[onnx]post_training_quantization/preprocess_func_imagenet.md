## preprocess_func_imagenet

### Function
Preprocesses the ImageNet dataset, including operations such as image loading, resizing, color space conversion, normalization, and returning image data with a specified batch size.

### Prototype
```python
preprocess_func_imagenet(data_path, height=224, width=224, batch_size=1)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| data_path | Input| Path of the dataset to be processed.| Mandatory.<br>Data type: string|
| height | Input| Image height.| Optional. The default value is **224**.<br>Data type: int.<br>Value range: any integer greater than 0.|
| width | Input| Image width.| Optional. The default value is **224**.<br>Data type: int.<br>Value range: any integer greater than 0.|
| batch_size | Input| Number of images used in each batch.| Optional. The default value is **1**.<br>Data type: int.<br>Value range: any integer greater than 0.|



### Example
```python
from msmodelslim.onnx.post_training_quant import QuantConfig
from msmodelslim.onnx.post_training_quant.label_free.preprocess_func import preprocess_func_imagenet
calib_data = preprocess_func_imagenet("./test/")
quant_config = QuantConfig(calib_data = calib_data, amp_num = 5)
```
