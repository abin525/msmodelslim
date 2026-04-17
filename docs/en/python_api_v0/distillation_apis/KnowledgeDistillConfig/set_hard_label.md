## set_hard_label

### Function
This API is a method of the KnowledgeDistillConfig class and must be called for the configuration of loss weight and loss index of student models during distillation.

### Prototype
```python
set_hard_label(weight, index)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| weight | Input| Weight of hard loss.| Mandatory.<br>Data type: float.<br>The recommended value ranges from 0 to 1.|
| index | Input| Index of the student model output. When the student model has multiple outputs, the index determines which output is used to calculate the loss.<br>Only MindSpore models require this parameter. Generally, the value is **0**.| Mandatory.<br>Data type: int.|


### Example
```python
from msmodelslim.common.knowledge_distill.knowledge_distill import KnowledgeDistillConfig
distill_config = KnowledgeDistillConfig()
distill_config.set_hard_label (0.5, 0)
```
