## Calibrator

### Function
Quantization parameter configuration class, which encapsulates quantization algorithms by using the Calibrator class.

### Prototype
```python
Calibrator(model, cfg: QuantConfig, calib_data=None, disable_level='L0', all_tensors=None, mix_cfg: Optional[dict] = None)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Model.| Mandatory.<br>Data type: PyTorch model.|
| cfg | Input| Configured QuantConfig class.| Mandatory.<br>Data type: QuantConfig.|
| calib_data | Input| Data for quantization calibration of LLMs. The input real data is used for label-free quantization.| Optional.<br>Data type: object.<br>The default value is **None**, indicating the data-free scenario. This parameter is required in the label-free scenario.<br>Input template: \[[input1],[input2],[input3]]].|
| disable_level | Input| Automatic rollback level. If the model precision loss is large, the rollback level can be increased. However, the number of rollback layers cannot be greater than the total number of model layers.| Optional.<br>Data type: object.<br>The following is a configuration example: (1) 'L0': default value, indicating that no rollback is performed. (2) 'L1': one layer is rolled back. (3) 'L2': two layers are rolled back. (3) 'L3': three layers are rolled back. (4) 'L4': four layers are rolled back. (5) 'L5': five layers are rolled back.<br>The rule applies.|
| all_tensors | Input| {name:tensor} used for layer-by-layer quantization calibration.| Optional.<br>Data type: dict.<br>Retain the default value **None**.|
| mix_cfg | Input| Mixed quantization configuration, which specifies **{wildcard or layer name of nn.Module: quantization type}**.<br>Key: **Wildcards are case-sensitive. In addition, the Python standard library fnmatch is used. Therefore, for details about the usage, see fnmatch.**| Optional.<br>Data type: dict.<br>The default value is **None**.<br>The following is a configuration example: {"\*down\*": "w8a16 ", "\*": " w8a8"}<br>**The quantization type (value of the dictionary) must be an internally identifiable configuration. Otherwise, an error will be reported.**<br>Currently, w8a8,w8a16,w8a8_dynamic is supported.

#### Mixed quantization priority
When both mix_cfg and the existing rollback mechanism are used, the **matching priorities** of different configurations are as follows. **From top to bottom, the first matched configuration takes effect and subsequent matching is not performed.**
1. Rollback layer (rollback_names)
It is determined by disable_names/disable_level (automatic rollback logic).
Once a match is hit, the configuration is rolled back to float, and mix_cfg is no longer considered.
2. Explicit specification of layer names in mix_cfg
If mix_cfg explicitly specifies the quantization type of a layer (one-to-one mapping between layer names), the specified type takes precedence over wildcard matching.
3. Wildcard rules in mix_cfg
If the layer name matches the wildcard, the quantization type corresponding to the wildcard is used.
4. Default configuration (QuantConfig)
If no match is found, the QuantConfig object passed by the cfg parameter is used as the default quantization type.
##### Priority example
Assume that mix_cfg is set as follows:
```python
mix_cfg = {
    "model.layers.0.mlp.down_proj": "w8a16", # layer name, which is successfully matched.
    "model.layers.1.mlp.down_pro?": "w8a16", # fnmatch wildcard, which is successfully matched.
    "?q_proj": "w8a8_dynamic", # fnmatch wildcard, which fails to be matched.
    "*q_proj": "float", # fnmatch wildcard, which is successfully matched.
    "model.layers.[012].mlp.down_proj": "w8a8_dynamic", # fnmatch wildcard, which is successfully matched with 0, 1, and 2. However, since 0 and 1 have already been matched, only 2 is matched here.
    "model.layers.[!456789].mlp.down_proj": "w8a16", # fnmatch wildcard, which is successfully matched with 0, 1, 2, and 3. Similarly, since 0, 1, and 2 have already been matched, only 3 is matched here.
    "model.layers.4.mlp.down_proj": "w8a8_dynamic", # fnmatch is case-sensitive. Therefore, the wildcard fails to be matched. The default QuantConfig is used, and the quantization type is w8a8.
    "model.layers.5.mlp.down_proj": "w8a16" # will be matched by disable_names first and will not take effect.
}
```
In addition, the following is set:
```python
quant_config=QuantConfig(w_bit=8, a_bit=8)

disable_level="L1"
disable_names=["model.layers.5.mlp.down_proj"]
```
The result will be:
- The expected model.layers.0.mlp.down_proj is w8a16.
- The expected value of model.layers.1.mlp.down_proj is w8a16.
- The expected value of model.layers.2.mlp.down_proj is w8a8_dynamic.
- The expected value of model.layers.3.mlp.down_proj is w8a16.
- The expected value of model.layers.4.mlp.down_proj is w8a8.
- model.layers.5.mlp.down_proj is float.
- All q_proj layers are float.
- Some layers may be rolled back to float based on the automatic rollback algorithm, which has a higher priority. These layers may include some of the preceding expected layers.

### Example
Configure all parameters during QuantConfig initialization as required.
```python
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig
quant_config = QuantConfig(dev_type='cpu', pr=0.5, mm_tensor=False)
model = AutoModel.from_pretrained('/chatglm2-6b', 
                                  local_files_only=True,
                                  Set torch_dtype=torch.float32).cpu() # based on the actual model path.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')
```

#### (Optional) Example of calling mixed INT8 quantization
Configure all parameters during QuantConfig initialization as required.
```python
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig
quant_config = QuantConfig(dev_type='cpu', pr=0.5, mm_tensor=False)
model = AutoModel.from_pretrained('/chatglm2-6b', 
                                  local_files_only=True, 
                                  Set torch_dtype=torch.float32).cpu() # based on the actual model path.
mix_cfg = {
    "*down*": "w8a16",
    "*": "w8a8"
}
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0', mix_cfg=mix_cfg)
```
