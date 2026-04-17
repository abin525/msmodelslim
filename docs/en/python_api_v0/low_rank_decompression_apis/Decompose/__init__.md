## init

### Description
A Decompose method that is used to perform class initialization on the model provided by the user.

### Prototype
```python
__init__(model, config_file=None)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Model to be low-rank factorized| Mandatory.<br>Data type: PyTorch or MindSpore model.|
| config_file | Input| Path and name of the file for storing the channel information at each middle layer after factorization.| Optional.<br>Data type: string or None. The default value is None, indicating that the decomposed information is not saved. You can specify a string ending with .json. After the from_xxx() API is called, the channel information is saved to the file.|


### Example
```python
from msmodelslim.pytorch import low_rank_decompose
decomposer = low_rank_decompose.Decompose(model)  # Call **__init__** to initialize the class.
```
