## add_inter_soft_label

### Function
This API is a method of the KnowledgeDistillConfig class, which is used to configure the soft labels of distillation, that is, the mapping between the soft labels of the student model and teacher model. This method is optional.

### Prototype
```python
add_inter_soft_label(config)
```

### Parameters
Parameter: config; data type: dict. The following configuration items are included.
|Configuration Item| Description| Constraints|
| --- | --- | --- |
| t_module | Specifies the name of the layer for calculating the soft label in the teacher model.| Mandatory.<br>Data type: string.| 
| s_module | Specifies the name of the layer for calculating the soft label in the student model.|Mandatory.<br>Data type: string| 
| t_output_idx | Specifies the index output by **t_module**.<br>If **t_module** has multiple outputs, this parameter is required to specify the output for calculating the loss. If there is only one output, use 0.|Mandatory.<br>Data type: int| 
| s_output_idx | Specifies the index output by **s_module**.<br>If **s_module** has multiple outputs, this parameter is required to specify the output for calculating the loss. If there is only one output, use 0.|Mandatory.<br>Data type: int| 
| loss_func | Specifies the loss functions of **t_module** and **s_module**. Each loss function is stored in the list as a dictionary. The dictionary contains the following fields:<br>(1) func_name: name of the loss function. For MindSpore and PyTorch models, the loss function can be KDCrossEntropy. Custom: Use the add_custom_loss_func method to add a loss function.<br>(2) func_weight: weight of the loss.<br>(3) temperature: temperature of the distillation.<br>(4) func_param: parameters of some loss functions.|Mandatory.<br>Data type: list. Parameters in the dictionary:<br>(1) func_name is required. Data type: string.<br>(2) func_weight is required. Data type: int.<br>(3) temperature is optional. Data type: float. The default value is 1.<br>(4) func_param is optional. Data type: list. The default value is [].| 
| shape | Shape of **t_module[t_output_idx]**.<br>Only MindSpore models require this parameter.|Optional.<br>Data type: list<br>The shape of **t_module[t_output_idx]** is the same as that of **s_module[s_output_idx]**.| 

### Example
```python
from msmodelslim.common.knowledge_distill.knowledge_distill import KnowledgeDistillConfig
distill_config = KnowledgeDistillConfig()
distill_config.set_hard_label(0.5, 0) \
  .add_inter_soft_label({
                    "t_module": "uniter.encoder.encoder.blocks.11.output",
                    "s_module": "uniter.encoder.encoder.blocks.5.output",
                    "t_output_idx": 0,
                    "s_output_idx": 0,
                    "loss_func": [{"func_name": "KDCrossEntropy",
                                   "func_weight": 1,
                                   "temperature": 1,},
                    ],
                    "shape": [2048]
  })
```
