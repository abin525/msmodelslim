## CompressConfig

### Function
Weight compression parameter configuration class, which saves the parameters configured during weight compression.

### Prototype
```python
CompressConfig(do_pseudo_sparse=False, sparse_ratio=1, is_debug=False, compress_disable_layers=None, record_detail_root='./', multiprocess_num=1)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| do_pseudo_sparse | Input| Whether to perform simulated weight sparsification.| Optional.<br>Data type: bool<br>The default value is False.|
| sparse_ratio | Input| Sparse rate for simulated weight sparsification.| Optional.<br>Data type: float.<br>The default value is 1, and the value range is [0, 1].|
| is_debug | Input| Whether to output detailed log information.| Optional.<br>Data type: bool<br>The default value is False.|
| compress_disable_layers | Input| No need to specify the weight of the layer to be compressed.| Optional.<br>Data type: list or tuple.<br>The default value is None.|
| record_detail_root | Input| Path for storing intermediate results during compression.| Optional.<br>Data type: str.<br>The default value is./.|
| multiprocess_num | Input| Number of enabled processes in multi-process compression mode.| Optional.<br>Data type: int.<br>Default value: **1**, indicating that single-process compression mode.<br>Note: You need to set the multiprocess_num parameter based on the device environment to accelerate weight compression. If the value of **multiprocess_num** is too large, the applied system resources may be insufficient. As a result, the compression program fails to run. You are advised to set the maximum number of processes that can be enabled in the system, for example, **ulimit -n 65536**. Then check the NPU usage of the current device to ensure that the memory is not occupied excessively. The recommended value of multiprocess_num is 8.|

### Example
```python
from msmodeslim.modeslim.pytorch.weight_compression import CompressConfig
compress_config = CompressConfig(do_pseudo_sparse=False, sparse_ratio=1, is_debug=True, compress_disable_layers=None, record_detail_root=save_root, multiprocess_num=8)
```
