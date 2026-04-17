## run()

### Function
Runs the quantization algorithm. After Calibrator is initialized, the run() function is used to perform quantization.

### Prototype
```python
calibrator.run()
```

### Example
```python
from msmodelslim.mindspore.llm_ptq import Calibrator, QuantConfig
quant_config = QuantConfig(disable_names=["lm_head"], fraction=0.01)
model = Model() # Load the model based on the actual situation.
calibrator = Calibrator(cfg=quant_config, model=model, model_ckpt="./model.ckpt", calib_data=dataset_calib)
calibrator.run() 
calibrator.save("./quant_model.ckpt")
```
