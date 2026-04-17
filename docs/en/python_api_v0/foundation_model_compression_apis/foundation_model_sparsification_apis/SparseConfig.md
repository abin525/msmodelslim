## SparseConfig

### Function
Parameter configuration class for weight sparsity, which saves the parameters configured during weight sparsity.

### Prototype
```python
SparseConfig(mode='sparse', method='magnitude', sparse_ratio=0.5, progressive=False, uniform=True)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| mode | Input| Configures the tool to work in compression mode.| Optional.<br>Data type: String.<br>The default value is 'parse'. The options are ['sparse'].|
| method | Input| Configures a specific sparse algorithm type.| Optional.<br>Data type: String.<br>The default value is 'agnitude'. The options are ['magnitude', 'hessian', 'par', 'par_v2'].|
| sparse_ratio | Input| Configures the weight sparse rate.| Optional.<br>Data type: float.<br>The default value is 0.5. The value range is (0, 1).|
| progressive | Input| Configures the progressive sparse mode.| Optional.<br>Data type: bool<br>Default value: **False**.|
| uniform | Input| Configures the global adaptive sparse mode.| Optional.<br>Data type: bool<br>Default value: **True**.<br>**True:** uniform sparsification **False**: non-uniform sparsification|

### Example
```python
from msmodelslim.pytorch.sparse.sparse_tools import SparseConfig
sparse_config = SparseConfig(method='magnitude', sparse_ratio=0.5)
```
