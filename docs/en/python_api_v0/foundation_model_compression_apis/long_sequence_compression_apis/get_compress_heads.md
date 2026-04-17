## get_compress_heads

### Description
After RARopeCompressor is executed, you can call the get_compress_heads() function to generate a .pt file in the specified path.

### Prototype
```python
RARopeCompressor.get_compress_heads(save_path)
```

### Parameters
| Option| Input/Return| Description| Constraints|
| ------ | ------ | ------ | ------ |
| save_path | Input| Path for storing the head parameter file during long sequence compression.| Mandatory.<br>Data type: string.|


### Example
```python
import torch
from msmodelslim.pytorch.ra_compression import RARopeCompressConfig, RARopeCompressor
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch_npu
torch.npu.set_compile_mode(jit_compile=False)
 
config = RARopeCompressConfig(induction_head_ratio=0.14, echo_head_ratio=0.01)
 
save_path = "./win.pt" 
model_path = "/home/wgw/Meta-Llama-3.1-70B-Instruct/"
 
model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16, 
        device_map="auto"
    ).eval()
 
tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_path,
        local_files_only=True,
        pad_token='<|extra_0|>',
        eos_token='<|endoftext|>',
        padding_side='left'
    ) 
 
ra = RARopeCompressor(model, tokenizer, config) 
ra.get_compress_heads(save_path)
```
