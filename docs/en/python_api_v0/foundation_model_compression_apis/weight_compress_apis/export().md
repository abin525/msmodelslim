## export()

### Function
Weight compression parameter configuration class, which encapsulates compression algorithms to save the compressed weights and related parameters through the Compressor class.

Note: If the weight_path parameter is used in Compressor, you need to use the 'compressor.export' function to export the compressed weights.

### Prototype
```python
compressor.export(arr, path, dtype=numpy.int8)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| arr | Input|Return result of the compressor.run function.| Mandatory.<br>Data type: dict.|
| path | Input|	Path for saving the compression result.| Mandatory.<br>Data type: string.|
| dtype | Input|Format in which the compression result is saved.| Optional.<br>Data type: numpy.dtype.<br>Default value: numpy.int8.|
### Example
- Use the weight_path parameter to specify the path of the weight file to be compressed.
```python
from modeslim.pytorch.weight_compression import CompressConfig, Compressor
compress_config = CompressConfig(do_pseudo_sparse=False, sparse_ratio=1, is_debug=True, compress_disable_layers=None, record_detail_root=save_root)
weight_save_path = './quant_weight.npy' # Change the path of the weight file to be compressed as required.
compressor = Compressor(compress_config, weight_save_path)
compress_result_weight, compress_result_index, compress_result_info = compressor.run()
compressor.export(compress_result_weight, './compress_weight')
compressor.export(compress_result_index, './compress_index')
compressor.export(compress_result_info, './compress_info', dtype=numpy.int64)
```
