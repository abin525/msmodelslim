## get_distill_model

### Function
This API is used to combine the user-provided teacher model and student model based on the distillation configuration and return a DistillDualModels instance that can be trained by the user.

As PyTorch and MindSpore are different in distillation, the usages of the DistillDualModels instance are different.
- On PyTorch, the DistillDualModels instance returns three results after forward propagation: loss calculated by soft labels, original output of the student model, and original output of the teacher model. To obtain the loss of the hard label, you need to calculate the loss based on the original output of the student model and call the get_total_loss() method of the DistillDualModels instance to obtain the combined loss of the soft label and hard label.
- On MindSpore, all losses are automatically calculated. You do not need to manually calculate hard labels.

### Prototype
```python
get_distill_model(teacher, student, config)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| teacher | Input| Teacher model.| Mandatory.<br>Data type: MindSpore or PyTorch model.|
| student | Input| Student model.|  Mandatory.<br>Data type: MindSpore or PyTorch model.|
| config | Input| Distillation configuration.|  Mandatory.<br>Data type: KnowledgeDistillConfig object.|

### Example
```python
from msmodelslim.common.knowledge_distill.knowledge_distill import KnowledgeDistillConfig, get_distill_model
#Define the configuration.
distill_config = KnowledgeDistillConfig()
distill_config.set_hard_label(0.5, 0) \
  .add_inter_soft_label({
    't_module': 'uniter.encoder.encoder.blocks.11.output',
    's_module': 'uniter.encoder.encoder.blocks.5.output',
    't_output_idx': 0,
    's_output_idx': 0,
    "loss_func": [{"func_name": "KDCrossEntropy",
             "func_weight": 1}],
    'shape': [2048]
  }) 
#Input parameter, which returns the distillation model.
distill_model = get_distill_model(teacher_model, student_model, distill_config)
```
