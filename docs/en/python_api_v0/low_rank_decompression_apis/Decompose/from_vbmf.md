## from_vbmf

### Description
A Decompose method that is used to configure the factorization rate of each layer for low-rank factorization and specify variational Bayesian matrix factorization (VBMF) as the search mode, automatically calculate the number of channels after factorization, and return the number for chain invoking. This method is applicable to models with pre-trained weights.

### Prototype
```python
from_vbmf(excludes=None, divisor=64)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| excludes | Input| Name of the layer that is not factorized|Optional.<br>Data type: **None** (default), list, or tuple.<br>The default value is **None**.|
| divisor | Input| Multiple of channels after factorization. For example, if the value is set to 16, the number of channels after factorization is a multiple of 16.| Optional.<br>Data type: an integer greater than 0. The default value is **64**.<br>Note: If divisor is set to 1, this function is disabled.|


### Example
```python
from msmodelslim.pytorch import low_rank_decompose
decomposer = low_rank_decompose.Decompose(model)  # Call **__init__** to initialize the class.
decomposer = decomposer.from_vbmf(divisor=16)  # Calculate the factorization information based on VBMF.
```
