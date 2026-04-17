## save()

### Function
Quantization parameter configuration class, which saves the quantized weights and related parameters using quantization algorithms encapsulated by the calibrator class.

Note: Deserialization risks may occur during the storage of quantization parameters. Therefore, you need to set the permission on the folder for storing the quantization result to 750, the permission on the quantized weight file to 400, and the permission on the quantized weight description file to 600 to mitigate the risks.

### Prototype
```python
calibrator.save(output_path="")

```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| output_path | Input| Path for saving the quantized weights and related parameters.| Mandatory.<br>Data type: string|


### Example
```python
from msmodelslim.mindspore.llm_ptq import Calibrator, QuantConfig
quant_config = QuantConfig(disable_names=["lm_head"], fraction=0.01)
model = Model() # Load the model based on the actual situation.
calibrator = Calibrator(cfg=quant_config, model=model, model_ckpt="./model.ckpt", calib_data=dataset_calib)
calibrator.run() 
calibrator.save("./quant_model.ckpt")
```
