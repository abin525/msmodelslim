## count_parameters

### Function
Collects statistics on the number of model parameters based on the model provided by the user.

### Prototype
```python
count_parameters(network)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| network | Input| Model to be low-rank factorized| Mandatory.<br>Data type: PyTorch or MindSpore model.|


### Example
```python
from ascend_utils.common.utils import count_parameters
print("Original model parameters:", count_parameters(network))
```
