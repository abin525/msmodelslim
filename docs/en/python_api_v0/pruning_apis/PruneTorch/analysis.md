## analysis

### Description
This API is a pruning analysis function, which only performs analysis operations during pruning and returns the number of parameters and pruning information after pruning.

### Prototype
```python
analysis(reserved_ratio=0.75, un_prune_list=None)
```

### Parameters
| Option| Input/Return| Description| Constraints                                                                                                                    |
| ------ | ------ | ------ |--------------------------------------------------------------------------------------------------------------------------|
| reserved_ratio | Input| Ratio of parameters reserved during pruning.| Optional.<br> Data type: float.<br>The default value is 0.75. The value range is [0, 1].                                                                            |
| un_prune_list | Input| Specifies the layer that is not pruned. By default, the first and last layers are not pruned.| Optional.<br> Data type: list. The element must be of type int or string.<br> The default value is **None**.<br> If the element is int, it indicates the layer that is not pruned. (Only the Conv2d and Linear operators are pruned.)<br>If the element is string, it indicates the name of the operator in the network.|


### Example
```python
import torch
import torchvision
from msmodelslim.pytorch.prune.prune_torch import PruneTorch
model = torchvision.models.vgg16(pretrained=False)
model.eval()
prune_torch = PruneTorch(model, torch.ones([1, 3, 224, 224]).type(torch.float32))
left_params, desc = prune_torch.analysis()
print(desc)
print(left_params)
```
