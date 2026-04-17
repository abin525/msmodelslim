## set_teacher_train

### Function
This API is a method of the KnowledgeDistillConfig class, which is used to train the teacher model. Generally, only the student model gradient is calculated and updated during distillation. The teacher model is used only for inference and does not require this method. However, to meet special requirements, this method can also be directly called to make the teacher model enter gradient update status without input parameters.

### Prototype
```python
set_teacher_train()
```

### Example
```python
from msmodelslim.common.knowledge_distill.knowledge_distill import KnowledgeDistillConfig
distill_config = KnowledgeDistillConfig()
distill_config.set_hard_label (0.5, 0)
distill_config.set_teacher_train()
```
