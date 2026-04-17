## FAQuantizer

### Function
Runs the quantization algorithm to quantize the query (Q), key (K), and value (V).

### Prototype
```python
FAQuantizer(config, logger)
```

### Parameters
| Parameter| Input/Return| Description| Constraints|
| ------ | ---------- | ---- | -------- |
| config | Input| A configuration instance, including model parameters.| Mandatory.<br>Config passed to the large language model with config.json.<br>Data type: PretrainedConfig.<br>Config passed to the multimodal model without config.json.<br>Data type: object. The parameters 'num_attention_heads', 'hidden_size', and 'num_key_value_heads' must be included.|
| logger | Input| Logger, which is used to record log information.| Mandatory.<br>Data type: Logger.|

### Example
Example of calling the large language model:
```python
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.fa_quant import FAQuantizer 
from msmodelslim import logger 

self.fa_quantizer = FAQuantizer(self.config, logger)

query_states = self.fa_quantizer.quant(query_states, qkv="q")
key_states = self.fa_quantizer.quant(key_states, qkv="k")
value_states = self.fa_quantizer.quant(value_states, qkv="v")
```

Example of calling the multimodal model:
```python
# Instantiating the FAQuantizer class.
# --------------------fa3-----------------------------
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.fa_quant import FAQuantizer 
from msmodelslim import logger 
from types import SimpleNamespace

config_dict = {
    'num_attention_heads': self.heads_num, 
    'hidden_size': self.hidden_size,
    'num_key_value_heads': self.heads_num,
    }

config = SimpleNamespace(**config_dict)
self.fa_quantizer = FAQuantizer(config, logger=logger)
# --------------------fa3-----------------------------
...   
# --------------------fa3-----------------------------
# The quant function of FAQuantizer is called to quantize the Q, K, and V matrices.
query = self.fa_quantizer.quant(query, qkv="q")
key = self.fa_quantizer.quant(key, qkv="k")
value = self.fa_quantizer.quant(value, qkv="v")
# --
```
