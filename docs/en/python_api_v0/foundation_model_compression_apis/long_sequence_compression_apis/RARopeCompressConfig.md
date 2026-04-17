## RARopeCompressConfig

### Description
When the RoPE encoding model is used to compress long sequences, you can configure the retention ratios of the induction head and echo head. Only the parts that are not retained need to be compressed.

### Prototype
```python
RARopeCompressConfig(induction_head_ratio=0.14, echo_head_ratio=0.01)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| induction_head_ratio | Input| Indicates the retention ratio of the induction head.<br>Induction head: When processing a text sequence, the induction head is used to focus on and predict the next token that is the same as the current token in the input sequence.| Optional.<br>Data type: float.<br>The default value is 0.14, and the value range is [0, 1].|
| echo_head_ratio | Input| Indicates the retention ratio of the echo head.<br>Echo head: When processing a text sequence, the echo head is used to focus on the previous tokens that are the same as the current token.| Optional.<br>Data type: float.<br>The default value is 0.01, and the value range is [0, 1].|


### Example
```python
from msmodelslim.pytorch.ra_compression import RARopeCompressConfig
config = RARopeCompressConfig(induction_head_ratio=0.14, echo_head_ratio=0.01)
```
