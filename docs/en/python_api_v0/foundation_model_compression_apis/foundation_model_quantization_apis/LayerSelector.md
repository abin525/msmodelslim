## LayerSelector

### Function
Builds a class for layer selection. By analyzing the quantization difficulty of each layer in the model, this class helps you select the layers that need to skip quantization.

### Prototype
```python
LayerSelector(model, layer_names=None, range_method="quantile")
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Model for which layer selection analysis is to be performed.| Mandatory.<br>Data type: torch.nn.Module.|
| layer_names | Input| List of layer names to be analyzed.| Optional.<br>Data type: list<br>The default value is None, indicating that all linear layers and convolutional layers are analyzed.|
| range_method | Input| Method used to calculate the quantization difficulty.| Optional.<br>Data type: str.<br>The default value is quantile.<br>The value can be quantile or std.|

### The following table lists the APIs provided by HiChecker.

#### run
```python
run(calib_data)
```
| Parameter| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| calib_data | Input| Calibration data used to analyze the quantization difficulty of layers.| Mandatory.<br>Data type: list.<br>Input template: \[[input1],[input2],[input3]]].|

#### select_layers_by_threshold
```python
select_layers_by_threshold(threshold)
```
| Parameter| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| threshold | Input| Quantization difficulty threshold.| Mandatory.<br>Data type: float.<br>Value range: > 0.|
| Return value| Returns| List of layer names whose quantization difficulty exceeds the threshold.| Data type: list.|

#### select_layers_by_disable_level
```python
select_layers_by_disable_level(disable_level)
```
| Parameter| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| disable_level | Input| Number of layers to skip quantization.| Mandatory.<br>Data type: int<br>Value range: ≥ 0.|
| Return value| Returns| List of layer names in the selected layers.| Data type: list.|

### Example
Use LayerSelector to analyze the quantization difficulty of each layer in the model and select the layers that need to skip quantization.
```python
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.layer_select import LayerSelector

# Initialize LayerSelector.
layer_selector = LayerSelector(model, range_method="quantile")

# Operation analysis
layer_selector.run(calib_data)

# Selecting layers by threshold
disable_names = layer_selector.select_layers_by_threshold(threshold=1.0)

# Or selecting layers by level
disable_names = layer_selector.select_layers_by_disable_level(disable_level=10)

# Using the selected layers for quantization configuration.
quant_config = QuantConfig(disable_names=disable_names)
calibrator = Calibrator(model, quant_config, calib_data=calib_data)
calibrator.run() 
```
