## __init__

### Description
PruneTorch class method, which initializes the class of the model input by the user.

### Prototype
```python
__init__(network, inputs)
```

### Parameters
| Option| Input/Return| Description| Constraints                   |
| ------ | ------ | ------ |-------------------------|
| network | Input| Model instance to be pruned.| Mandatory.<br> Data type: PyTorch model.|
| inputs | Input| Input data of the model, which is used to parse the model.| Optional.<br> Data type: tensor.   |


### Example
```python
from msmodelslim.pytorch.prune.prune_torch import PruneTorch
model = torchvision.models.vgg16(pretrained=False)
model.eval()
prune_torch = PruneTorch(model, torch.ones([1, 3, 224, 224]).type(torch.float32))
```
