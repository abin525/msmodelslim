## run()

### Function
Runs the weight compression algorithm. After Compressor is initialized, the run() function is used to perform weight compression.

### Prototype
```python
compress_result_weight, compress_result_index, compress_result_info = compressor.run(weight_transpose=False)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| weight_transpose | Input|Whether to transpose the weight to be compressed.| Optional.<br>Data type: bool<br>The default value is **False**, indicating that transpose is not required. You can set it to True, indicating that the weights need to be transposed.|
| compress_result_weight | Return value|Weight result after compression.| Data type: dict.|
| compress_result_index | Return value|Index result after compression.| Data type: dict.|
| compress_result_info | Return value|Compression result.| Data type: dict.|

### Example
- Use **weight_path** for weight compression.
```python
from msmodelslim.pytorch.weight_compression import CompressConfig, Compressor
compress_config = CompressConfig(do_pseudo_sparse=False, sparse_ratio=1, is_debug=True, compress_disable_layers=None, record_detail_root=save_root)
weight_save_path = './quant_weight.npy' # Change the path of the weight file to be compressed as required.
compressor = Compressor(compress_config, weight_path=weight_save_path)
compress_result_weight, compress_result_index, compress_result_info = compressor.run() 
```
