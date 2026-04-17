# Quantization Session Configuration
## SessionConfig

### Function
Quantization session configuration class, which is used to configure quantization-related parameters, calibration data, and running devices.

### Class Prototype
```python
class SessionConfig(BaseModel):
    processor_cfg_map: Dict[str, BaseModel] = {}
    calib_data: Optional[List[Any]] = None
    device: str = 'cpu'
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| processor_cfg_map | Input| Mapping of the quantization processor configuration.| Mandatory.<br>Data type: dictionary. The default value is {}. When the quantization function is used, at least one quantization processor (such as W8A8ProcessorConfig) must be configured. The SaveProcessorConfig processor cannot be configured independently.<br>Each key-value pair corresponds to a quantization processor name and a quantization processor configuration class. Currently, the available quantization processor names are ['m3', 'm4', 'm6', 'w8a8', 'w8a8_dynamic', 'w8a8_timestep', 'fa3', 'save'], which corresponds to the available quantization processor configuration class [M3ProcessorConfig, M4ProcessorConfig, M6ProcessorConfig, W8A8ProcessorConfig, W8A8DynamicProcessorConfig, W8A8TimeStepProcessorConfig, FA3ProcessorConfig, SaveProcessorConfig]. The fa3 processor must be used together with 'w8a8_dynamic'.|
| calib_data | Input| Suppression of abnormal values and quantization calibration data.| Optional.<br>Data type: list. The default value is **None**, indicating the data-free scenario. This parameter is required in the label-free scenario. In the quantization scenario of the multimodal generation model, the calibration data needs to be dumped and loaded in advance and then passed as calib_data.|
| device | Input| Running device for the quantization process.| Optional.<br>Data type: string. The default value is 'cpu'. The value can be ['cpu', 'npu'].|

### Example
```python
import torch
from ascend_utils.common.security.pytorch import safe_torch_load
from msmodelslim.quant.session.session import W8A8ProcessorConfig, W8A8QuantConfig, SaveProcessorConfig
from msmodelslim.quant.session.session import SessionConfig

session_config = SessionConfig(	
    processor_cfg_map={	
        "w8a8": W8A8ProcessorConfig(	
            cfg=W8A8QuantConfig(	
                act_method='minmax'	
            ),	
            disable_names=[]	
        ),	
        "save": SaveProcessorConfig(	
            output_path="./"	
            safetensors_name=None,	
            json_name=None,	
            save_type=['safe_tensor'],	
            part_file_size=None	
        )	
    },	
    calib_data=safe_torch_load("calib_data.pth"),	
    device="npu"	
)	
```


## W8A8ProcessorConfig

### Function
W8A8 quantization processor configuration class, which is used to configure parameters related to the W8A8 quantization processor.

### Class Prototype
```python
class W8A8ProcessorConfig(BaseModel):
    cfg: W8A8QuantConfig
    disable_names: list
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| cfg | Input| W8A8 quantization configuration.| Mandatory.<br>Data type: W8A8QuantConfig, W8A8 quantization configuration class.|
| disable_names | Input| Rollback layer.| Mandatory.<br>Data type: list. Each element in the list is the name of a rollback layer.|

### Example
```python
from msmodelslim.quant.session.session import W8A8ProcessorConfig, W8A8QuantConfig

w8a8_processor_cfg = W8A8ProcessorConfig(
    cfg=W8A8QuantConfig(
        act_method='minmax'
    ),
    disable_names=[]
)
```

## W8A8QuantConfig

### Function
W8A8 quantization configuration class, which is used to configure parameters related to W8A8 quantization.

### Class Prototype
```python
class W8A8QuantConfig(BaseModel):
    act_method: str = 'minmax'
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| act_method | Input| Activation value quantization method.| Optional.<br>Data type: string. The options are ['minmax', 'histogram', 'mixed'], corresponding to minmax activation quantization, histogram activation quantization, and mixed activation quantization of minmax and histogram, respectively.|

### Example
```python
from msmodelslim.quant.session.session import W8A8QuantConfig

w8a8_quant_cfg = W8A8QuantConfig(
    act_method='minmax'
)
```

## W8A8DynamicProcessorConfig

### Function
W8A8 dynamic quantization processor configuration class, which is used to configure parameters related to the W8A8 dynamic quantization processor.

### Class Prototype
```python
class W8A8DynamicProcessorConfig(BaseModel):
    cfg: W8A8DynamicQuantConfig
    disable_names: list
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| cfg | Input| W8A8 dynamic quantization configuration.| Mandatory.<br>Data type: W8A8DynamicQuantConfig, W8A8 dynamic quantization configuration class.|
| disable_names | Input| Rollback layer.| Mandatory.<br>Data type: list. Each element in the list is the name of a rollback layer.|

### Example
```python
from msmodelslim.quant.session.session import W8A8DynamicProcessorConfig, W8A8DynamicQuantConfig

w8a8dynamic_processor_cfg = W8A8DynamicProcessorConfig(
    cfg=W8A8DynamicQuantConfig(
        act_method='minmax'
    ),
    disable_names=[]
)
```

## W8A8DynamicQuantConfig

### Function
W8A8 dynamic quantization configuration class, which is used to configure parameters related to W8A8 dynamic quantization.

### Class Prototype
```python
class W8A8DynamicQuantConfig(BaseModel):
    act_method: str = 'minmax'
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| act_method | Input| Quantization method of the activation value.| Optional.<br>Data type: string. The options are ['minmax', 'histogram', 'mix'], corresponding to activation quantization by minmax, activation quantization by histogram, and activation quantization by minmax and histogram, respectively.|

### Example
```python
from msmodelslim.quant.session.session import W8A8DynamicQuantConfig

w8a8dynamic_quant_cfg = W8A8DynamicQuantConfig(
    act_method='minmax'
)
```

## W8A8TimeStepProcessorConfig

### Function
A class for configuring the W8A8 time-step quantization processor, which is used to configure parameters related to the W8A8 time-step quantization processor.

### Class prototype
```python
class W8A8TimeStepProcessorConfig(BaseModel):
    cfg: W8A8TimeStepQuantConfig
    disable_names: list
    timestep_sep: int
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| cfg | Input| W8A8 time-step quantization configuration.| Mandatory.<br>Data type: W8A8TimeStepQuantConfig, W8A8 time-step quantization configuration class.|
| disable_names | Input| Rollback layer.| Mandatory.<br>Data type: list. Each element in the list is the name of a rollback layer.|
| timestep_sep | Input| Dynamic and static quantization segmentation thresholds for time-step quantization.| Mandatory.<br>Data type: integer. Generally, it is set to half of the total inference time steps in the multi-modal generation model view generation.|

### Example
```python
from msmodelslim.quant.session.session import W8A8TimeStepProcessorConfig, W8A8TimeStepQuantConfig

w8a8timestep_processor_cfg = W8A8TimeStepProcessorConfig(
    cfg=W8A8TimeStepQuantConfig(
        act_method='minmax'
    ),
    disable_names=[],
    timestep_sep=25
)
```

## W8A8TimeStepQuantConfig

### Function
Quantization configuration class for W8A8 activation quantization, which is used to configure parameters related to W8A8 activation quantization.

### Class Prototype
```python
class W8A8TimeStepQuantConfig(BaseModel):
    act_method: str = 'minmax'
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| act_method | Input| Quantization method of activation values.| Optional.<br>Data type: string. The options are ['minmax', 'histogram', 'mix'], corresponding to minmax activation quantization, histogram activation quantization, and mixed minmax and histogram activation quantization, respectively.|

### Example
```python
from msmodelslim.quant.session.session import W8A8TimeStepQuantConfig

w8a8timestep_quant_cfg = W8A8TimeStepQuantConfig(
    act_method='minmax'
)
```

## FA3ProcessorConfig

### Function
Quantization processor configuration class for FA3, which is used to configure parameters related to the FA3 quantization processor.

### Class Prototype
```python
class FA3ProcessorConfig(BaseModel):
    pass
```

### Example
```python
from msmodelslim.quant.session.session import FA3ProcessorConfig

fa3_processor_cfg = FA3ProcessorConfig()
```

## SaveProcessorConfig

### Function
Quantization save processor configuration class, which is used to configure parameters related to the quantization save processor.

### Class Prototype
```python
class SaveProcessorConfig(BaseModel):
    output_path: str
    safetensors_name: Optional[str] = None
    json_name: Optional[str] = None
    save_type: list = ['safe_tensor']
    part_file_size: Optional[int] = None
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| output_path | Input| Quantization save path.| Mandatory.<br>Data type: string. It does not have a default value.|
| safetensors_name | Inputs| Quantized weight safetensors name| Optional.<br>A string. The default value is None, which is generated based on the quantization type, for example, quant_model_weight_w8a8.safetensors.|
| json_name | Inputs| Quantized weight description file (.json) name| Optional.<br>A string. The default value is None, which is generated based on the quantization type, for example, quant_model_description_w8a8.json.|
| save_type | Inputs| Format of the saved quantized weights| Optional.<br>A list of strings. The default value is ['safe_tensor']. In the quantization scenario of multimodal generation models, the safetensors format is used by default.|
| part_file_size | Inputs| Size of each part when the weights are saved in safetensors format and are split into parts. The unit is GB.| Optional.<br>The value is an integer. The default value is None, indicating that the function of saving weights in split mode is disabled. Otherwise, the weights are split based on the configured value, and the actual size of the saved weights may be slightly greater than the configured value.|

### Example
```python
from msmodelslim.quant.session.session import SaveProcessorConfig

save_processor_cfg = SaveProcessorConfig(
    output_path="./",
    safetensors_name=None,
    json_name=None,
    save_type=['safe_tensor'],
    part_file_size=None
)
```

## M3ProcessorConfig

### Function
Processor configuration class for the M3 algorithm for outlier suppression, which is used to configure parameters related to the M3 outlier suppression processor.

### Class Prototype
```python
class M3ProcessorConfig(BaseModel):
    pass
```

### Example
```python
from msmodelslim.quant.session.session import M3ProcessorConfig

m3_processor_cfg = M3ProcessorConfig()
```

## M4ProcessorConfig

### Function
Processor configuration class for the M4 algorithm for outlier suppression, which is used to configure parameters related to the M4 outlier suppression processor.

### Class Prototype
```python
class M4ProcessorConfig(BaseModel):
    pass
```

### Example
```python
from msmodelslim.quant.session.session import M4ProcessorConfig

m4_processor_cfg = M4ProcessorConfig()
```

## M6Config

### Function
M6 algorithm parameter configuration class for outlier suppression, which is used to configure parameters related to M6 outlier suppression.

### Class Prototype
```python
class M6Config(BaseModel):
    alpha: float = None
    beta: float = None
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| alpha | Input| Controls the smoothing degree of the algorithm.| Optional.<br>Data type: float. The value range is [0, 1]. The default value is None. If both alpha and beta are specified as specific values, the values are directly used. If either of them is not specified, the algorithm automatically performs optimization to calculate the optimal alpha and beta values for outlier suppression.|
| beta | Input| Controls the smoothing degree of the algorithm.| Optional.<br>Data type: float. The value range is [0, 1]. The default value is None. If both alpha and beta are specified as specific values, the values are directly used. If either of them is not specified, the algorithm automatically performs optimization to calculate the optimal alpha and beta values for outlier suppression.|


### Example
```python
from msmodelslim.quant.session.session import M6Config

m6_cfg = M6Config(alpha=0.8, beta=0.2)
```

## M6ProcessorConfig

### Function
M6 algorithm processor configuration class for outlier suppression, which is used to configure parameters related to the M6 quantization processor.

### Class Prototype
```python
class M6ProcessorConfig(BaseModel):
    cfg: M6Config
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| cfg | Input| M6 outlier suppression configuration| Mandatory.<br>Data type: M6Config, which is the M6 outlier suppression configuration class.|


### Example
```python
from msmodelslim.quant.session.session import M6ProcessorConfig, M6Config

m6_processor_cfg = M6ProcessorConfig(
    cfg=M6Config(
        alpha=0.8,
        beta=0.2
    )
)
```
