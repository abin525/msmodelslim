## ModelAdapter

### Function
MindSpeed model adapter, which converts the MindSpeed-LLM model into an LLM model that can be quantized by msModelSlim.

### Prototype
```python
ModelAdapter(model:nn.Module, dev_type='npu', forward_step=None, prefix='model.')
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Model.| Mandatory.<br>Data type: MindSpeed-LLM model.|
| dev_type | Input| Device type.| Optional.<br>Data type: string.<br>Possible values: ['npu', 'gpu']. The default value is 'npu'.|
| forward_step | Input| Function object for starting the MindSpeed-LLM model. If the model cannot be started properly, you can customize a starter.| Optional.<br>Data type: function object.<br>The default value is None. The built-in model startup mode is used.|
| prefix | Input| Prefix of the model state_dict.| Optional.<br>Data type: string.<br>Possible values: ["model.", "model.module."]<br>The default value is "model.". When the keys of the model state_dict are inconsistent with the model structure, you need to adjust the prefix to ensure consistency. Otherwise, the model saving will be affected. For example, if the weight obtained by model.state_dict() is "language_model.output_layer.weight" and the actual model path is "model.language_model.output_layer.weight", set this parameter to "model." to correct the prefix.|

### Example
```python
from msmodelslim.pytorch.mindspeed_adapter import ModelAdapter
from megatron.inference.text_generation import generate
class GenerateForward:
    def __call__(self, model, x):
        return generate(model, x, tokens_to_generate=1)
model = ModelAdapter(model, forward_step=GenerateForward(), prefix='model.')
```
