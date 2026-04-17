## prune

### Description
This API is a pruning function, which is used to configure parameters during pruning and return pruning information. Pruning can be performed based on the pruning information during evaluation.

### Prototype
```python
prune(reserved_ratio=0.75, un_prune_list=None)
```

### Parameters
| Option| Input/Return| Description| Constraints                                                                                                                  |
| ------ | ------ | ------ |------------------------------------------------------------------------------------------------------------------------|
| reserved_ratio | Input| Ratio of parameters reserved during pruning.| Optional.<br> Data type: float.<br> The default value is 0.75. The value range is [0, 1].                                                                          |
| un_prune_list | Input| Specifies the layer that is not pruned. By default, the first and last layers are not pruned.| Optional.<br> Data type: list. The element must be of type int or string.<br>The default value is **None**.<br>If the element is of the int type, it indicates the layer that is not pruned. (Only the Conv2d and Linear operators are counted.)<br>If the element is of the string type, it indicates the name of the operator in the network.|


### Example
```python
from msmodelslim.pytorch.prune.prune_torch import PruneTorch
model = torchvision.models.vgg16(pretrained=False)
model.eval()
prune_torch = PruneTorch(model, torch.ones([1, 3, 224, 224]).type(torch.float32))
desc = prune_torch.prune(0.5)
```
