## add_blocks_params

### Description
This method is used to configure the block for model pruning based on the customized parameters. If the steps selected by set_steps contain prune_blocks, this method needs to be called.

### Prototype
```python
add_blocks_params(pattern, layer_id_map)
```

### Parameters
| Option| Input/Return| Description| Constraints                                     |
| ------ | ------ | ------ |-------------------------------------------|
| pattern | Input| Regular expression of the layer name of the network to be pruned.| Mandatory.<br> Data type: string<br> For example, if the value is "bert\\.encoder\\.layer\\.(\d+)", it indicates that the network layers starting with bert.encoder.layer and followed by digits are selected.<br>Note: When using complex regular expressions, ensure that the regular expressions are secure to avoid ReDoS attacks. Otherwise, the program execution will be slow.|
| layer_id_map | Input| Matching relationship between the layer IDs of the network to be pruned.| Mandatory.<br> Data type: dict. The data types of key and value are both int.<br> For example, if the value is **{0:0, 1:2, 2:4}**, the weight of **bert.encoder.layer.0** is reserved to **bert.encoder.layer.0**, the weight of **bert.encoder.layer.2** is reserved to **bert.encoder.layer.1**, the weight of **bert.encoder.layer.4** is reserved to **bert.encoder.layer.2**. That is, **bert.encoder.layer.*x*** has five layers in the pre-training weight, but **bert.encoder.layer.*x*** in the input model has only three layers. Therefore, **layer_id_map** is used to reserve the weights to specified positions during pruning.|


### Example
```python
from msmodelslim.common.prune.transformer_prune.prune_model import PruneConfig
prune_config = PruneConfig()
prune_config.set_steps(['prune_blocks']). \
  add_blocks_params('uniter\.encoder\.encoder\.blocks\.(\d+)\.', {0: 1, 1: 3, 2: 5, 3: 7, 4: 9, 5: 11})
```
