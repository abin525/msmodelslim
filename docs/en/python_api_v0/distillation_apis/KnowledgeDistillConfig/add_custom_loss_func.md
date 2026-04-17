## add_custom_loss_func

### Function
This API is a method of the KnowledgeDistillConfig class, which is used to add a customized loss function other than the loss functions provided by the API. This method is optional.

This method can be used to check whether the loss function is of the MindSpore or PyTorch type, but cannot ensure the availability or correctness of the customized loss function.

### Prototype
```python
add_custom_loss_func(name, instance)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| name | Input| Name of the customized loss function.| Mandatory.<br>Data type: string.|
| instance | Input| Instance of the customized loss function.| Optional.<br>The data type can be MindSpore or PyTorch model.|

### Example
```python
from msmodelslim.common.knowledge_distill.knowledge_distill import KnowledgeDistillConfig
from mindspore.nn import Cell

#Instance of the custom loss function
class CustomLoss(Cell):
    def __init__(self):
        # init
    def construct(self, logits_s, logits_t):
        # calculate loss by logits_s and logits_t
        return loss
custom_loss = CustomLoss()
#Define the configuration.
distill_config = KnowledgeDistillConfig()
distill_config.set_hard_label (0.5, 0) \
  .add_custom_loss_func("custom_loss", custom_loss) \
  .add_output_soft_label({
    't_output_idx': 0,
    's_output_idx': 0,
    "loss_func": [{"func_name": "custom_loss",
             "func_weight": 1}]
  })
```
