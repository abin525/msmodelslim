## set_importance_evaluation_function

### Description
PruneTorch class method, which is used to configure the user-defined importance evaluation function during pruning. If this parameter is not defined, the L1 regular expression is used by default.

### Prototype
```python
set_importance_evaluation_function(importance_evaluation_function)
```

### Parameters
| Option| Input/Return| Description| Constraints                   |
| ------ | ------ | ------ |-------------------------|
| importance_evaluation_function | Input| Customized importance evaluation function, which must be a callable function.| Mandatory.<br> Data type: function.|


### Example
```python
from msmodelslim.pytorch.prune.prune_torch import PruneTorch
model = torchvision.models.vgg16(pretrained=False)
model.eval()
prune_torch= PruneTorch(model, torch.ones([1, 3, 224, 224]).type(torch.float32))
importance_evaluation_function = lambda chn_weight: torch.abs(chn_weight).mean().item()
prune_torch= prune_torch.set_importance_evaluation_function(importance_evaluation_function)
```
