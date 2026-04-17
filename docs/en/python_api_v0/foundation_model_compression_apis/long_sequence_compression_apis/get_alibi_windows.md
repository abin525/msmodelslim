## get_alibi_windows

### Description
After RACompressor is executed, you can use the get_alibi_windows() function to generate a .pt file in the specified path.

### Prototype
```python
RACompressor.get_alibi_windows(save_path)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| save_path | Input| Path for storing the parameter file of the head compression window during long sequence compression.| Mandatory.<br>Data type: string.|

### Example
```python
from msmodelslim.pytorch.ra_compression import RACompressConfig, RACompressor
config = RACompressConfig(theta=0.00001, alpha=100)
model = AutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path="baichuan2-13b/float_path/", 
                                             local_files_only=True).float().cpu() # Set this parameter based on the actual model path.
ra = RACompressor(model, config) 
ra.get_alibi_windows(save_path)
```
