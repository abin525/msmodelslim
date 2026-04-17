## set_node_reserved_ratio

### Description
PruneTorch class method, which is used to configure the proportion of parameters retained by operator nodes during model pruning.

### Prototype
```python
set_node_reserved_ratio(node_reserved_ratio)
```

### Parameters
| Option| Input/Return| Description| Constraints                    |
| ------ | ------ | ------ |--------------------------|
| node_reserved_ratio | Input| Maximum ratio of operator nodes that can be pruned.| Mandatory.<br> Data type: float.<br> Value range: 0 to 1.|


### Example
```python
from msmodelslim.pytorch.prune.prune_torch import PruneTorch
model = torchvision.models.vgg16(pretrained=False)
model.eval()
prune_torch= PruneTorch(model, torch.ones([1, 3, 224, 224]).type(torch.float32))
prune_torch= prune_torch.set_node_reserved_ratio(0.5)
```
