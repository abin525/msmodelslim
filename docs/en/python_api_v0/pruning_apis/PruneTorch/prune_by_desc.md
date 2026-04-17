## prune_by_desc

### Description
This API is used to prune a model during inference based on the existing pruning information.

### Prototype
```python
prune_by_desc(desc)
```

### Parameters
| Option| Input/Return| Description| Constraints                    |
| ------ | ------ | ----- |--------------------------|
| desc | Input| Pruning information.| Mandatory.<br> Data type: description information returned by the prune or analysis API.|


### Example
```python
from msmodelslim.pytorch.prune.prune_torch import PruneTorch
model = torchvision.models.vgg16(pretrained=False)
model.eval()
prune_torch = PruneTorch(model, torch.ones([1, 3, 224, 224]).type(torch.float32))
desc = prune_torch.prune()
prune_torch.prune_by_desc(desc)
```
