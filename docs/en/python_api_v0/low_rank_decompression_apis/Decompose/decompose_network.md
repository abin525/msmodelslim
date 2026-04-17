## decompose_network

### Description
A Decompose method that is used to perform low-rank factorization based on the factorization rate of each layer configured by the user and return the factorized model. This function recursively traverses and processes the submodules `named_children` of the model. The recursion depth depends on the network depth (that is, the number of nested layers of the modules). If the model structure is extremely complex or has extreme nesting (for example, a user-defined ultra-deep network), the Python recursion depth limit may be reached.

### Prototype
```python
decompose_network(do_decompose_weight=True, datasets=None, max_iter=-1)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| do_decompose_weight | Input| Whether to perform weight decomposition and set the model to the decomposed model.| Optional.<br>A Boolean value.<br>The default value is True. The value can be True or False. If the value is False, only the model structure after low-rank decomposition is converted, and the weight of each layer is randomly initialized.|
| datasets | Input| Input dataset. If the value is not None, data-aware input is required.| Optional.<br>The default value is **None**. If the value is not None, the dataset that can be directly traversed and executed by the model must be input. The elements in the dataset are dict, list, or tuple.|
| max_iter | Input| Maximum number of iterations for obtaining data from the dataset when data-aware decomposition is specified. This parameter is used when datasets is not None.| Optional.<br>Data type: integer. The default value is **-1**, indicating that a whole dataset is used. If the value is greater than 0, the maximum iteration value in the dataset is used.|

### Example
```python
from msmodelslim.pytorch import low_rank_decompose
decomposer = low_rank_decompose.Decompose(model).from_ratio(0.5, divisor=16)  
model = decomposer.decompose_network(do_decompose_weight=True)
```
