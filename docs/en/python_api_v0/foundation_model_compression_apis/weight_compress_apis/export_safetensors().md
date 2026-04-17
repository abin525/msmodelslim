## export_safetensors()

### Function
Saves the compressed weights as a file in safetensors format and generates the corresponding description file.

Note: This function is used to export the weight and quant_model_description parameters in Compressor.

### Prototype
```python
Compressor.export_safetensors(path, safetensors_name=None, json_name=None)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| path | Input|Path for saving the compression result.| Mandatory.<br>Data type: string.|
| safetensors_name | Input|	Name of the compressed weight file in safetensors format.| Optional.<br>Data type: String.<br>The default value of this parameter is None. The output file name is quant_model_weight_w8a8sc.safetensors.|
| json_name | Input|Name of the JSON description file of the compressed weight in safetensors format.| Optional.<br>Data type: String.<br>The default value of this parameter is None. The output file name is quant_model_description_w8a8sc.json.|

### Example
- Call the run() method of Compressor to compress the weight.
```python
from safetensors.torch import load_file
import json
# Importing the weight compression API
from msmodelslim.pytorch.weight_compression import CompressConfig, Compressor
# Prepare the weight file to be compressed and related compression configurations. Modify the configurations as required.
weight_path = "./quant_model_weight_w8a8s.safetensors" # Path of the weight file to be compressed
save_path = "./w8a8sc_llama2-7b"                          # Path for saving the compressed weight file
json_path = "./quant_model_description_w8a8s.json" # Path of the description file of the weight file to be compressed
# Use the CompressConfig API to configure compression parameters and return the configuration instance.
compress_config = CompressConfig(do_pseudo_sparse=False, sparse_ratio=1, is_debug=True, record_detail_root=save_path, multiprocess_num=8)
sparse_weight = load_file(weight_path)
with open(json_path, 'r') as f:
    quant_model_description = json.load(f)
#Use the Compressor API to input the loaded compression configuration and the weight file to be compressed.
compressor = Compressor(compress_config, weight=sparse_weight, quant_model_description=quant_model_description)
compress_weight, compress_index, compress_info = compressor.run()
#Use the export_safetensors() API to save the compressed result file.
compressor.export_safetensors(path=save_path, safetensors_name=None, json_name=None)
```
