## export_quant_safetensor()

### Function
Quantization parameter configuration class, which saves the quantized weights and related parameters using quantization algorithms encapsulated by the calibrator class.

Note: Considering that deserialization risks may occur during the storage of quantization parameters, we have taken targeted measures in the storage phase. That is, the permission on the quantization result folder is set to 750, the permission on the quantization weight file is set to 400, and the permission on the quantization weight description file is set to 600 to reduce risks.

### Prototype
```python
calibrator.export_quant_safetensor(output_path, safetensors_name=None, json_name=None)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| output_path | Input| Path for saving the quantized weights and related parameters.| Mandatory.<br>Data type: string|
| safetensors_name | Input| Name of the quantized weight file in the safetensors format.| Optional.<br>Data type: string.|
| json_name | Input| Name of the quantized weight description file in the JSON format in the safetensors format.| Optional.<br>Data type: string.|

Weight file and JSON description file in the safetensors format. The safetensors weight file contains floating-point weights, quantization weights, quantization weights used by the quantization layer, and original floating-point weights used by the unquantized layer. The JSON description file contains all modules of the model and specifies whether the module is quantized or floating-point, for example, FLOAT or W8A8. The safetensors export format is required when parameters of a multi-modal quantized model are exported for subsequent inference.

### Example
Configure all parameters during QuantConfig initialization as required.
```python
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig
quant_config = QuantConfig(act_method=1, quant_mode=1,device="npu")
pipe = OpenSoraPipeline12.from_pretrained("open-sora/", local_files_only=True)
pipe = compile_pipe(pipe)
model = pipe.transformer # Set this parameter based on the actual model path.
calibrator = Calibrator(model, quant_config, calib_dataset)
calibrator.run()
calibrator.export_quant_safetensor("/output_path/")
```
