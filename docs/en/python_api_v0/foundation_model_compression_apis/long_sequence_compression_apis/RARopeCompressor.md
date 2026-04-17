## RARopeCompressor

### Description
Compression parameter configuration class. The weight file required for compressing long sequences can be obtained through RARopeCompressor.

### Prototype
```python
RARopeCompressor(model, tokenizer, cfg)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| model | Input| Supported model.| Mandatory.<br>Model type: PyTorch model.|
| tokenizer | Input| Tokenizer used to load the pre-trained model.| Mandatory.<br>Type: AutoTokenizer.|
| cfg | Input| RARopeCompressConfig configuration.| Mandatory.<br>Configuration class: RARopeCompressConfig.|


### Example
```python
from msmodelslim.pytorch.ra_compression import RARopeCompressConfig, RARopeCompressor
config = RARopeCompressConfig(induction_head_ratio=0.14, echo_head_ratio=0.01)
ra = RARopeCompressor(model, tokenizer, config) 
```
