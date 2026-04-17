## run()

### Function
Runs the quantization algorithm. After Calibrator is initialized, the run() function is used to perform quantization.

### Prototype
```python
calibrator.run(int_infer=False)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| int_infer | Input| Whether to use **int8matmul** for pseudo-quantization compute.| Optional.<br>Data type: bool<br>Default value: **False**.<br>This parameter applies only to the W8A8 scenario and is invalid in the W8A16 scenario.|

### Example
Configure all parameters during QuantConfig initialization as required.
```python
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig
quant_config = QuantConfig(dev_type='cpu', pr=0.5, mm_tensor=False)
model = AutoModel.from_pretrained('/chatglm2-6b', 
                                  local_files_only=True, 
                                  torch_dtype=torch.float32).cpu() # Set it to the actual model path.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')
calibrator.run(int_infer=False) 
calibrator.save(quant_weight_save_path)
```
