## Compressor

### Function
Weight sparsification parameter configuration class, which encapsulates sparse algorithms through the Compressor class.

### Prototype
```python
Compressor(model, cfg)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Model that requires weight sparsification| Mandatory.<br>Data type: nn.Module.|
| cfg | Input| Configured SparseConfig class| Mandatory.<br>Data type: SparseConfig.|

### Example
```python
from msmodelslim.pytorch.sparse.sparse_tools import SparseConfig, Compressor
sparse_config = SparseConfig(method='magnitude', sparse_ratio=0.5)
prune_compressor = Compressor(model, sparse_config) # model is a PyTorch nn.Module model.
```
