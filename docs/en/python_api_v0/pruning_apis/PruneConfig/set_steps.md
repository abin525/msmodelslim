## set_steps

### Description
This API is a method of the PruneConfig class, which is used to configure the model pruning procedure based on customized parameters.

### Prototype
```python
set_steps(steps)
```

### Parameters
| Option| Input/Return| Description| Constraints                                     |
| ------ | ------ | ------ |-------------------------------------------|
| steps | Input| Weight pruning steps.| Mandatory.<br> Data type: list.<br> The values are as follows:<br> 1. "prune_bert_intra_block": prunes the pre-trained weights based on the input model. Prunes the pre-trained weights and the weights with the same name but different shapes in the model, so that the shape of the pre-trained weights is the same as that of the model. This parameter can be specified separately.<br>Data type: string.<br> 2. "prune_blocks": prunes the pre-trained weights based on the parameters of add_blocks_params(). It reserves the weight of a layer with a specified ID to another layer. This step can be specified separately. When this step is specified, add_blocks_params must be configured to take effect.<br> Data type: string.|


### Example
```python
from msmodelslim.common.prune.transformer_prune.prune_model import PruneConfig
prune_config = PruneConfig()
prune_config.set_steps([ 'prune_bert_intra_block'])
```
