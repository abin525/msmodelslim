## add_output_soft_label

### Function
This API is a method of the KnowledgeDistillConfig class, which is used to configure the soft labels of distillation, that is, the mapping between the soft labels of the student model and teacher model. This method is dedicated to the last layer of a model and is optional.

### Prototype
```python
add_output_soft_label(config)
```

### Parameters
config: dict, containing the following configuration items.
|Configuration Item| Description| Constraints|
| --- | --- | --- |
| t_output_idx | Specifies the index output by **t_module**.<br> If **t_module** has multiple outputs, this parameter is required to specify the output for calculating the loss. If there is only one output, set this parameter to **0**.| Mandatory.<br>Data type: int| 
| s_output_idx | Specifies the index output by **s_module**.<br>If **s_module** has multiple outputs, this parameter is required to specify the output for calculating the loss. If there is only one output, use 0.|Mandatory.<br>Data type: int| 
| loss_func | Specifies the loss functions of **t_module** and **s_module**. Each loss function is stored in the list as a dictionary. The dictionary contains the following fields:<br>(1) func_name: name of the loss function. For MindSpore and PyTorch models, the loss function can be KDCrossEntropy. Custom: Use the add_custom_loss_func method to add a loss function.<br>(2) func_weight: weight of the loss.<br>(3) temperature: temperature of knowledge distillation.<br>(4) func_param: parameters of some loss functions.|Mandatory.<br>Data type: list.<br>Parameters in the dictionary:<br>(1) func_name is mandatory. Its data type is string.<br>(2) func_weight is mandatory. Its data type is int.<br>(3) temperature is optional. Its data type is float. The default value is 1.<br>(4) func_param is optional. Its data type is list. The default value is [].| 

### Example
```python
from msmodelslim.common.knowledge_distill.knowledge_distill import KnowledgeDistillConfig
distill_config = KnowledgeDistillConfig()
distill_config.set_hard_label (0.5, 0) \
  .add_output_soft_label({
    't_output_idx': 0,
    's_output_idx': 0,
    "loss_func": [{"func_name": "KDCrossEntropy",
             "func_weight": 1}]
      })
```
