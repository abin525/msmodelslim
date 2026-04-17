## from_ratio

### Description
A Decompose method that is used to configure the factorization rate of each layer for low-rank factorization. The number of channels of each layer after factorization is calculated based on a ratio, and is returned for chain invoking.

### Prototype
```python
from_ratio(channel_ratio, excludes=None, divisor=64)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| channel_ratio | Input| A ratio to calculate the number of channels at layers to be factorized| Mandatory.<br>Data type: float. Value range: 0–1|
| excludes | Input| Name of the layer that is not factorized| Optional.<br>Data type: **None** (default), list, or tuple.<br>The default value is None.|
| divisor | Input| Multiple of channels after factorization. For example, if the value is set to 16, the number of channels after factorization is a multiple of 16.| Optional.<br>Data type: integer, which must be greater than 0. The default value is 64.<br>Note: If divisor is set to 1, this function is disabled.|

### Example
```python
from msmodelslim.pytorch import low_rank_decompose
decomposer = low_rank_decompose.Decompose(model)  # Call **__init__** to initialize the class.
decomposer = decomposer.from_ratio(0.5, divisor=16)  # Calculate the factorization information using a ratio.
```
