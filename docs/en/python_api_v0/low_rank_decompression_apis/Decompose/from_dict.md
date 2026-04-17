## from_dict

### Description
A Decompose method that is used to configure the factorization rate of each layer for low-rank factorization. The number of channels of each layer after factorization is specified in dictionary mode, and is returned for chain invoking.

### Prototype
```python
from_dict(channel_dict, excludes=None, divisor=64)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| channel_dict | Input| Factorization mode specified based on the layer name in dictionary mode| Mandatory.<br>Data type: dictionary type. The value of **key** is the layer name or the regular expression that matches the layer name. The value can be **int**, **float**, or **vbmf**, corresponding to **from_fixed**, **from_ratio**, and **from_vbmf**, respectively.<br>Note: When using complex regular expressions, ensure that the regular expressions are secure to avoid ReDoS attacks. Otherwise, the program execution will be slow.|
| excludes | Input| Name of the layer that is not factorized| Optional.<br>The data type can be None, list, or tuple.<br>The default value is None.|
| divisor | Input| Multiple of channels after factorization. For example, if the value is set to 16, the number of channels after factorization is a multiple of 16.| Optional.<br>The value is an int and must be greater than 0. The default value is 64.<br>Note: If divisor is set to 1, this function is disabled.|

### Example
```python
from msmodelslim.pytorch import low_rank_decompose
decomposer = low_rank_decompose.Decompose(model)  # Call **__init__** to initialize the class.
decomposer = decomposer.from_dict({'feature.0': (64, 64), 'inner': 192, 'classifier.0': 128}, divisor=16)  # Calculate the factorization information in dictionary mode.
```
