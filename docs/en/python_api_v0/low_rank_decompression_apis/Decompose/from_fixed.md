## from_fixed

### Description
A Decompose method that is used to configure the factorization rate of each layer for low-rank factorization. The number of channels at the middle layer is specified by a fixed value after each layer is factorized, and is returned for chain invoking.

### Prototype
```python
from_fixed(channel_fixed, excludes=None, divisor=64)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| channel_fixed | Input| Number of fixed factorization channels at each layer| Mandatory.<br>A positive integer.|
| excludes | Input| Name of the layer that is not factorized| Optional.<br>Data type: **None** (default), list, or tuple.<br>The default value is None.|
| divisor | Input| Multiple of channels after factorization. For example, if the value is set to 16, the number of channels after factorization is a multiple of 16.| Optional.<br>The value is an integer greater than 0. The default value is 64.<br>Note: If divisor is set to 1, this function is disabled.|

### Example
```python
from msmodelslim.pytorch import low_rank_decompose
decomposer = low_rank_decompose.Decompose(model)  # Call **__init__** to initialize the class.
decomposer = decomposer.from_fixed(64,divisor=16)  # Calculate the factorization information in fixed mode.
```
