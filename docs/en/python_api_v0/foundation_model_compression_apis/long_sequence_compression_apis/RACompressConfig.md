## RACompressConfig

### Description
Sets parameters during long sequence compression.

### Prototype
```python
RACompressConfig(theta=0.00001, alpha=100)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| theta | Input| Contribution of the attention score, which ensures the model inference accuracy after calibration.| Optional.<br>Data type: float.<br>The default value is 0.00001. The value range is [0.00001, 0.001].|
| alpha | Input| Calibration offset, which is used to ensure the applicability and control the window size.| Optional.<br>Data type: int.<br>The default value is 100. The value range is [0, 10000].|


### Example
```python
from msmodelslim.pytorch.ra_compression import RACompressConfig
config = RACompressConfig(theta=0.00001, alpha=100)
```
