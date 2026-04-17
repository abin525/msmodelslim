## prune_model_weight

### Description
This API is used to prune the original weight based on the pruning Transformer model instance (loaded with small parameters) and pruning configuration input interface. The pruned weight is loaded to the model instance with small parameters.

### Prototype
```python
prune_model_weight(model, config, weight_file_path)
```

### Parameters
| Option| Input/Return| Description| Constraints                               |
| ------ | ------ | ----- |-------------------------------------|
| model | Input| Model instance after pruning.| Mandatory.<br> Data type: MindSpore or PyTorch model.|
| config | Input| Pruning configuration.| Mandatory.<br> Data type: PruneConfig object.       |
| weight_file_path | Input| Path and file name of the weight file of the original model before pruning.| Mandatory.<br> Data type: string.<br> The weight file of MindSpore models must be a .ckpt file. The weight file of PyTorch frameworks must be a .pt/pth/pkl/bin file.|


### Example
```python
from msmodelslim.common.prune.transformer_prune.prune_model import PruneConfig
from msmodelslim.common.prune.transformer_prune.prune_model import prune_model_weight
# Define the configuration class.
prune_config = PruneConfig()
prune_config.set_steps(['prune_blocks', 'prune_bert_intra_block']). \
  add_blocks_params('uniter\.encoder\.encoder\.blocks\.(\d+)\.', {0: 1, 1: 3, 2: 5, 3: 7, 4: 9, 5: 11})
# Input parameters to prune the model.
prune_model_weight(model, prune_config, weight_file_path = "xxx.ckpt")
```
