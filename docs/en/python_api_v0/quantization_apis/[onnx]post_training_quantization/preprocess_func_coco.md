## preprocess_func_coco

### Function
Preprocesses the COCO dataset. It reads the images into the memory, adjusts the images to the specified height and width, converts them to the floating point number type, and normalizes the pixel values to a value ranging from 0 to 1, and then returns the image data with a specified batch size.

### Prototype
```python
preprocess_func_coco(data_path, height=320, width=320, batch_size=1)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| data_path | Input| Path of the dataset to be processed.| Mandatory.<br>Data type: string|
| height | Input| Image height.| Optional. The default value is **320**.<br>Data type: int.<br>Value range: any integer greater than 0.|
| width | Input| Image width.| Optional. The default value is **320**.<br>Data type: int.<br>Value range: any integer greater than 0.|
| batch_size | Input| Number of images used in each batch.| Optional. The default value is **1**.<br>Data type: int.<br>Value range: any integer greater than 0.|



### Example
```python
from msmodelslim.onnx.post_training_quant import QuantConfig
from msmodelslim.onnx.post_training_quant.label_free.preprocess_func import preprocess_func_coco
calib_data = preprocess_func_coco("./test/")
quant_config = QuantConfig(calib_data = calib_data, amp_num = 5)
```
