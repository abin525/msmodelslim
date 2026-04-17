## sparse_model_depth

### Function
Determines the current sparsification phase, prunes or augments the model and weight, calls and resets the optimizer API, and converts the model provided by the user into a sparse training model.

### Prototype
```python
sparse_model_depth(model, optimizer, steps_per_epoch, epochs_each_stage)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Original model after initialization.<br>If the model has been encapsulated using **torch.nn.parallel.DistributedDataParallel** in the original training script, the model must be in non-DDP mode.| Mandatory.<br>Data type: PyTorch model.|
| optimizer | Input| Initialized optimizer| Mandatory.<br>Data type: PyTorch optimizer, an instance of torch.optim.Optimizer.|
| steps_per_epoch | Input| Number of iterations in each epoch, which is used to determine the current stage.| Mandatory.<br>Data type: int. The value must be greater than 0.|
| epochs_each_stage | Input| Number of epochs in each sparsification phase| Mandatory.<br>Data type: list or tuple. The element must be of the int type.<br>The element length must be greater than 2, and all elements must be an integer greater than 0 except the last one. The last element can be **-1**.<br>Note: If the last element of epochs_each_stage is –1, it indicates that the third training stage will continue until the total number of epochs is reached.|



### Example
```python
from msmodelslim.pytorch import sparse
model = sparse.sparse_model_depth(model, optimizer, steps_per_epoch=100, epochs_each_stage=[10, 20, -1])
```
