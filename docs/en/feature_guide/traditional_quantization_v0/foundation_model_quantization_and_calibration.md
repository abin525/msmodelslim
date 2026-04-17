# Large Model Quantization and Calibration

This document focuses on large model scenarios, including low-memory quantization, hybrid calibration dataset, and FA3 quantization.

## Low-Memory Quantization

### Overview

During the quantization of a large model, if the model cannot be completely loaded to the memory due to insufficient memory or excessive model parameters (such as hundreds of billions of parameters), an error indicating insufficient memory is reported. In this case, you can enable the low-memory quantization mode. 
In this mode, most modules of the model are stored in the memory, and the NPU is used only for computation. This can limit the memory usage.

### Note:
In this document, **memory** actually refers to the **on-chip memory of the NPU**. To facilitate understanding, the term **memory** is used.
### Preparations

Dependency version: accelerate >= 0.28.0

### Function Description

<font color="red">Note: After this function is enabled, the quantization takes a longer time.</font>

When the from_pretrained method of the transformers library is used to load the model, you can adjust <font color="orange">device_map</font> and <font color="orange">
The max_memory</font> parameter controls the memory and memory constraints during model loading.

* <font color="orange">device_map</font>: module device mapping. Set it to auto.
* <font color="orange">max_memory</font>: memory and memory constraints.
  * The maximum memory size of each NPU card is set to 80% of the total capacity. The card ID is an **integer**.
  * The maximum CPU memory size is set to the total memory size.

Example:

```python
model = AutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path=model_path,
    local_files_only=True,
    torch_dtype='auto',
    device_map="auto",
    max_memory={
        0: "25GiB", # NPU0 can use a maximum of 25 GB memory.
        1: "25GiB", # NPU1 can use a maximum of 25 GB memory.
        2: "25GiB", # NPU2 can use a maximum of 25 GB memory.
        3: "25GiB", # NPU3 can use a maximum of 25 GB memory.
        "cpu": "500GiB", # When the model is loaded, a maximum of 500 GB host memory can be used.   
    }
)
```

### Examples

[Deepseek w8a8 Quantization Example](https://gitcode.com/Ascend/msmodelslim/blob/master/example/DeepSeek/README.md)

## Instructions for Using the Mixed Calibration Dataset

### Overview

The mixed calibration dataset API is used to mix specified datasets using the CalibrationData class. Users can customize datasets.

### Preparations

Prerequisites: The config file is used to configure the path of the basic dataset. The dataset names include boolq, ceval_5_shot, gsm8k, and mmlu.
    <br>Dataset download link
    ```
    https://huggingface.co/datasets/ceval/ceval-exam
    https://huggingface.co/datasets/google/boolq
    https://huggingface.co/datasets/cais/mmlu
    https://huggingface.co/datasets/openai/gsm8k
    ```
### Function Description

### API Description
For details, see [CalibrationData](../../python_api_v0/foundation_model_compression_apis/foundation_model_quantization_apis/CalibrationData.md).

Procedure:
1. To customize a dataset, create a customized dataset processing class, inherit the DatasetProcessorBase class, and override the process_data() and verify_positive_prompt() methods.
2. Instantiate CalibrationData. If you need to mix the calibration dataset with positive samples, you need to instantiate the tokenizer and model and pass them as parameters to CalibrationData. Otherwise, set this parameter to None. If you need to save the data, set the save path.
3. If there is a customized dataset, call the add_custormized_dataset_processor() API to pass the name of the customized dataset and the instance of the processing class.
4. Set the number of samples by calling the set_sample_size() API.
5. Set the batch size by calling the set_batch_size() API.
6. Set the random seed by calling the set_shuffle_seed() API.
7. Call the process API to generate a mixed calibration dataset.

### Example of the config file
- The first layer is dict, where the key is "configurations" and the value is a list containing information about multiple datasets.
- Each dataset is a dictionary, where the keys are "dataset_name" and "dataset_path", which are used to configure the dataset name and path.
```json
{"configurations": 
    [
        {
          "dataset_name": "boolq",
          "dataset_path": "./boolq/dev.jsonl"
        },
        {
          "dataset_name": "ceval_5_shot",
          "dataset_path": "./ceval_5_shot/"
        },
        {
          "dataset_name": "gsm8k",
          "dataset_path": "./gsm8k/GSM8K.jsonl"
        },
        {
          "dataset_name": "mmlu",
          "dataset_path": "./mmlu/"
        }
    ]  
}
```

### Example
If `trust_remote_code` is set to `True`, the code file in the floating-point model weight may be executed. Ensure that the floating-point model is from a secure and reliable source.
```python
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig 

from msmodelslim.pytorch.llm_ptq.mix_calibration.calib_select import CalibrationData
This parameter is required when the from msmodelslim.pytorch.llm_ptq.mix_calibration.dataset_processor_base import DatasetProcessorBase # user-defined dataset is used.

# Inherited from DatasetProcessorBase and abstract methods are overridden.
class CustomizedProcessor(DatasetProcessorBase):
    def __init__(self, dataset_path, tokenizer=None, model=None):
        super().__init__(dataset_path, tokenizer, model)
        self.ori_prompts = []
        self.ori_answers = []
    
    def process_data(self, indexs):
        """This function is used to obtain a group of samples. The output is [{"prompt": prompt1, "ans": ans1},{"prompt": prompt2, "ans": ans2}]."""
        prmpts_anses = []
        for idx in indexs:
            prmpts_anses.append({"prompt": self.ori_prompts[idx], "ans": self.ori_answers[idx]})
        return prmpts_anses
    
    def verify_positive_prompt(self, prompts, labels):
        """This function is used to verify the positive samples in a group of prompts. The labels are the corresponding labels. The output is [{"prompt": prompt1, "ans": ans1},{"prompt": prompt2, "ans": ans2}]."""
        prpt_ans = []
        with torch.no_grad():
            inputs = self.tokenizer(prompts, padding=True, return_tensors="pt").to(self.model.device)
            outputs = self.model.generate(**inputs, do_sample=False, max_new_tokens=20)
            
            answers = []
            for idx in range(len(outputs)):
                output = outputs.tolist()[idx][len(inputs["input_ids"][idx]):]
                response = self.tokenizer.decode(output)
                answers.append(response)
            answers = [answer.lstrip()[0] if answer.lstrip() else "-1" for answer in answers]

            for ans, label, prmpt in zip(answers, labels, prompts):
                if ans == label:
                    prpt_ans.append({"prompt": prmpt, "ans": ans})

        return prpt_ans

MODEL_PATH = "./model"
CONFIG_PATH = "./mix_config.json"
SAVE_PATH = "./mix_dataset.json"

config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=MODEL_PATH,
                                          trust_remote_code=True, 
                                          local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path=MODEL_PATH,
                                             trust_remote_code=True,
                                             config=config,
                                             torch_dtype='auto',
                                             device_map='auto', 
                                             local_files_only=True)

# The supported calibration datasets include boolq, ceval_5_shot, gsm8k, and mmlu. customized_dataset_name indicates the name of a user-defined dataset.
# If the dataset specified in sample_size is neither the dataset configured in config.json nor the user-defined dataset, the error message "Dataset {dataset_name} has no handler" is displayed.
# If sample_size is empty, an empty result is returned.
sample_size = {"boolq": 4, "ceval_5_shot": 3, "gsm8k": 3, "mmlu": 2, "customized_dataset_name": 3}

# User-defined dataset
customized_dataset_path = "./customized_dataset"
customized_processor = CustomizedProcessor(customized_dataset_path, tokenizer=tokenizer, model=model)

calib_select = CalibrationData(config_path=CONFIG_PATH, save_path=SAVE_PATH, tokenizer=tokenizer, model=model) # If positive samples are not required, set both the tokenizer and model to None.
calib_select.add_custormized_dataset_processor("customized_dataset_name", customized_processor) # This call must be performed before the sampling quantity is set.
calib_select.set_sample_size(sample_size)
calib_select.set_batch_size(4) # This call is used only to set the batch size for obtaining positive samples and does not affect the output. The input is of the int type.
calib_select.set_shuffle_seed(1)

mixed_dataset = calib_select.process()
print(mixed_dataset)
```

### Example of parsing a mixed calibration dataset
The get_anti_dataset() method is used to generate the mixed_dataset of the mixed calibration dataset as the input, and output the input that can be used as the `calib_data` input in the `AntiOutlier(model, calib_data=mixed_dataset, cfg=anti_config)` module.<br>
The get_calib_dataset() method is used to generate the mixed_dataset of the mixed calibration dataset as the input, and output the input that can be used as the `calib_data` input in the `Calibrator(model, quant_config, calib_data=mixed_dataset, disable_level='L0')` module.
```python
import torch
import torch.nn.functional as F

def get_anti_dataset(tokenizer, mixed_dataset, device="npu"):
    """Calibration dataset used for outlier suppression"""
    anti_data = []
    for prpt_ans in mixed_dataset:
        calib_dataset = []
        calib_list = [prpt_ans["prompt"]]
        max_len = 0
        for calib_data in calib_list:
            inputs = tokenizer(calib_data, return_tensors='pt')
            calib_dataset.append(inputs.data['input_ids'].to(device))
            max_len = max(max_len, inputs.data['input_ids'].size(1)) 
        for i in range(len(calib_dataset)):
            calib_dataset[i] = F.pad(calib_dataset[i], (0, max_len - calib_dataset[i].size(1)), value=0)
        anti_data.append(torch.cat(calib_dataset))
    
    anti_dataset = []
    for data in anti_data:
        anti_dataset.append([data])
    
    return anti_dataset

def get_calib_dataset(tokenizer, mixed_dataset, device='npu'):
    """Calibration dataset used for quantization"""
    dataset_calib = []
    for prpt_ans in mixed_dataset:
        calib_list = [prpt_ans["prompt"]]
        calib_dataset = []
        for calib_data in calib_list:
            inputs = tokenizer(calib_data, return_tensors='pt').to(device)
            calib_dataset.append([inputs.data['input_ids']])
        dataset_calib += calib_dataset

    return dataset_calib
```

## FA3 Quantization

**Flash Attention 3 (FA3)** enhances the utilization of hardware devices based on the KV cache, improves the overall computing efficiency in inference scenarios, and completes faster processing and less memory usage with low-precision data formats.

### Preparations

For details about the prerequisites, see "Preparations" in Foundation Model Compression (foundation_model_compression.md#Preparations).

Note: Only the Atlas 800I A2 inference product supports the FA3 quantization function. Currently, the FA3 quantization function has been verified for the large language models Llama3.1-70B and Qwen2.5-72B, and the multimodal models Flux.1-dev and HunyuanVideo.

### Function Description
### The key steps of FA3 quantization for large language models are as follows:
#### 1. Modify the modeling file.

(1) Find the modeling file of the corresponding version.

- Method 1: Find the modeling file from the transformers library and copy it to the model weight path for subsequent modification.
<br>`cp {transformers library path}/models/{model name}/modeling_{model_type}.py {weight path}/modeling_{model_type}_fa3.py`

- Method 2: Run the `pip show transformers` command to query the `Version` of the transformers library. Assume that the version is `4.43.1`. You can find the `modeling_{model_type}.py` file of the corresponding version in the transformer library. Take Qwen2.5-72B as an example. The address of the modeling file of version 4.43.1 is [modeling_qwen2.py](https://github.com/huggingface/transformers/blob/v4.43.1/src/transformers/models/qwen2/modeling_qwen2.py).

- Note: The Llama3.1-70B model requires the modeling file of version 4.43.0 or later.
- You can query the value of `model_type` from the config file. The following is the config file of the Qwen2.5-72B model.
```python
{
  "architectures": [
    "Qwen2ForCausalLM"
  ],
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "hidden_act": "silu",
  "hidden_size": 8192,
  "initializer_range": 0.02,
  "intermediate_size": 29568,
  "max_position_embeddings": 32768,
  "max_window_layers": 70,
  "model_type": "qwen2",
  "num_attention_heads": 64,
  "num_hidden_layers": 80,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06,
  "rope_theta": 1000000.0,
  "sliding_window": 131072,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.43.1",
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 150000
}
```

(2) Determine the attention mechanism:
You need to determine the attention mechanism based on which the model is implemented. For example, the Qwen2.5 model supports three attention mechanisms: Qwen2Attention, Qwen2FlashAttention2, and Qwen2SdpaAttention. If no attention mechanism is specified, Qwen2Attention is used by default.

(3) Modify the modeling file.

- Add the reference dependency:

```python
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.fa_quant import FAQuantizer 
from msmodelslim import logger 
```

- Call the tool in the used attention mechanism:

Add the following content to the initialization part:

```python
self.fa_quantizer = FAQuantizer(self.config, logger)
```

Add the following content to the forward part:

```python
query_states = self.fa_quantizer.quant(query_states, qkv="q")
key_states = self.fa_quantizer.quant(key_states, qkv="k")
value_states = self.fa_quantizer.quant(value_states, qkv="v")
```
Note: The quantization code for the new query_states, key_states, and value_states must be placed after the `if past_key_value is not None:` code block and before the `key_states = repeat_kv(key_states, self.num_key_value_groups)` code block. If some attention structures (such as mha) do not have the `key_states = repeat_kv(key_states, self.num_key_value_groups)` code block, place the quantization code after the `if past_key_value is not None:` code block.

- The overall modification is as follows:

```python
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.fa_quant import FAQuantizer 
from msmodelslim import logger 

class Qwen2Attention(nn.Module):
    """
    Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
    and "Generating Long Sequences with Sparse Transformers".
    """

    def __init__(self, config: Qwen2Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        ...
        # Other unchanged code
        ...
        
    	# New code
        # --------------------------------------------------
    	self.fa_quantizer = FAQuantizer(self.config, logger)
        # --------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        
        ...
        # Other unchanged code
        ...
        
        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
            
		    # New code
        # --------------------------------------------------
        query_states = self.fa_quantizer.quant(query_states, qkv="q")
        key_states = self.fa_quantizer.quant(key_states, qkv="k")
        value_states = self.fa_quantizer.quant(value_states, qkv="v")
        # --------------------------------------------------
       
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
       
        ...
        # Other unchanged code
        ...

```

**Note**: Some models in the transformers library use relative paths to import dependencies of their components. After the modeling file is modified, you need to change the relative paths to absolute paths. For example:
```python
"""
# Import method before modification
from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache, StaticCache
from ...modeling_attn_mask_utils import AttentionMaskConverter
from ...modeling_flash_attention_utils import _flash_attention_forward
from ...modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutputWithPast,
    TokenClassifierOutput,
)
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS
from ...modeling_utils import PreTrainedModel
from ...pytorch_utils import ALL_LAYERNORM_LAYERS
from ...utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
# The Qwen model is used as an example.
from .configuration_qwen2 import Qwen2Config
"""
# Import method after modification
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, StaticCache
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_flash_attention_utils import _flash_attention_forward
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutputWithPast,
    TokenClassifierOutput,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.modeling_utils import PreTrainedModel
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
# The Qwen model is used as an example.
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
```

(4) Modify the config file to specify the modeling file used for model loading. The general format is as follows:
```json
"auto_map": {
"AutoModelForCausalLM": "{File name}.{architectures[0]}"}
```
Assume that the modified modeling file is named `modeling_qwen2_fa3.py` and `architectures[0]` is `Qwen2ForCausalLM` in the config file. Then, modify the config file as follows:

```json
{
  "architectures": [
    "Qwen2ForCausalLM"
  ],
    // Add the configuration.
    // --------------------------------------------------
    "auto_map": {
    "AutoModelForCausalLM": "modeling_qwen2_fa3.Qwen2ForCausalLM"
  },
    // --------------------------------------------------
    ...
    // Other unchanged code
    ...
}
```
**Note**: When the model is loaded using the transformers library in the quantization script, you must specify `trust_remote_code=True` when calling the `from_pretrained` function to ensure that the modified modeling file can be correctly loaded. (Ensure the security of the loaded modeling file.)

#### 2. Configure the config file.

`config = QuantConfig().fa_quant()`

After the core parameter `(w_bit, a_bit, disable_names, disable_last_linear, dev_type, dev_id)` is configured during QuantConfig initialization, if you want to use the new features of FA quantization, call the `fa_quant` function of QuantConfig to complete the configuration.

The parameters are described as follows:

| **Quantization Type**                         | **Parameters to Be Configured**                                      | **Calling Example**                                                |
| ------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| fa_quant(fa_amp=5) | fa_amp is used to configure automatic precision rollback. Set this parameter based on the number of layers to be rolled back.<br>The data type is int. The default value is 0. The value must be greater than or equal to 0 and less than or equal to the number of model layers. If the value is greater than the number of model layers, the maximum number of model layers is used as the number of rollback layers.| quant_config=QuantConfig(w_bit=8,  a_bit=8, disable_names=disable_names,dev_type='npu',dev_id=0).fa_quant(fa_amp=5)|

### Quantization Procedure (Using Qwen2.5-7B as an Example)

1. You need to prepare the model, weight file, and calibration data, and place the modified modeling file and config file in the weight directory. The following uses Qwen2.5-7B as an example. The directory example is as follows:

```bash

├── config.json
├── modeling_qwen2.py
├── generation_config.json
├── merges.txt
├── model-00001-of-00004.safetensors
├── model-00002-of-00004.safetensors
├── model-00003-of-00004.safetensors
├── model-00004-of-00004.safetensors
├── model.safetensors.index.json
├── README.md
├── tokenizer_config.json
├── tokenizer.json
├── vocab.json

```

2. Create a quantization script quant.py for the model,
For details, see [Quantization Script (NPU)](#quantization-script-npu).

3. Start the model quantization task and obtain the model quantization parameters from the specified output directory. For details about the quantized weight file, see [Weight File After Quantization](#weight-file-after-quantization). If MindIE is used for subsequent inference deployment, save the file in the safetensors format. For details, see the models that have been adapted to quantization in the [Large Language Model List](https://www.hiascend.com/software/mindie/modellist).

###  Quantized Weight File

- **NPY format**

When save_type is set to ['numpy'] or is not set, the quantized weights are saved as an .npy file. The .npy file is stored in the dictionary format. The key value is the name of the linear layer, for example, transformer.encoder.layers.0.self_attention.query_key_value of the Qwen2.5-7B model, and the value is the linear weight of the query_key_value at layer 0.

```bash

├── anti_fp_norm.npy # This file is generated when the outlier suppression function is enabled for the Qwen model. For details, see "Using the Outlier Suppression Function." The antioutlier algorithm generates the norm layer weight file in the floating-point weights, which is used to adapt the input and post-norm weights of the quantization layer.
Weight file of the quantization parameters for ├── deq_scale.npy #W8A8 quantization. The tensor data type is int64. The deq_scale has been converted to the data type of the quantization operator and can be directly adapted to the operator. When the BF16 model is quantized, the data type is still float32, not int64.
├── fa_quant_offset.npy # Activation quantization offset parameter file for FA3 quantization. The tensor data type is bfloat16 or float16.
├── fa_quant_scale.npy # Activation quantization scale factor parameter file for FA3 quantization. The tensor data type is bfloat16 or float16.
Weight file of the activation quantization offset for ├── input_offset.npy #W8A8 quantization. The tensor data type is float32.
Weight file of the activation quantization scale factor for ├── input_scale.npy #W8A8 quantization. The tensor data type is float32.
Weight file of the quantization parameters for ├── quant_bias.npy #W8A8 quantization. The tensor data type is int32. The quant_bias has considered the bias value of the linear layer in the original floating-point model.
├── quant_weight.npy # Weight file of the quantization parameters. The tensor data type is int8.

```

The following is an example of reading the preceding files during inference deployment: quant_param_dict = np.load("xxx.npy", allow_pickle=True).item().

- **Safetensors format**

If save_type is set to ['safe_tensor'], the quantized weights are saved as a .safetensors file and a .json description file.

- The content in safetensors is stored in a dictionary, including quantization weights and floating-point weights that are not modified during quantization. The key value of quantization weights is the linear name of each layer plus the corresponding weight name. For example, **module.weight** and **module.bias** correspond to **anti_fp_norm.npy**, **weight** corresponds to **quant_weight.npy**, and **quant_bias** corresponds to **quant_bias.npy**. For example, the model.layers.0.self_attn.q_proj.deq_scale of the Qwen2.5-7B model corresponds to model.layers.0.self_attn.q_proj in deq_scale.npy of the weight in .npy format.

```python
# Part of the weight file generated after quantization of the Qwen model
{
  "model.embed_tokens.weight": tensor([...]),
  "model.layers.0.self_attn.q_proj.weight": tensor([...]),
  "model.layers.0.self_attn.q_proj.input_scale": tensor([...]),
  "model.layers.0.self_attn.q_proj.input_offset": tensor([...]),
  "model.layers.0.self_attn.q_proj.quant_bias": tensor([...]),
  "model.layers.0.self_attn.q_proj.deq_scale": tensor([...]),
  "model.layers.0.self_attn.k_proj.weight": tensor([...]),
   ...
   "model.layers.0.self_attn.fa_q.scale": tensor([...]),
   "model.layers.0.self_attn.fa_q.offset": tensor([...]),
   "model.layers.0.self_attn.fa_k.scale": tensor([...]),
   "model.layers.0.self_attn.fa_k.offset": tensor([...]),
   "model.layers.0.self_attn.fa_v.scale": tensor([...]),
   "model.layers.0.self_attn.fa_v.offset": tensor([...]),
   ...
}
```

- The model_quant_type field in the JSON description file indicates the overall type of the quantized weights, fa_quant_type indicates whether FA3 quantization is enabled, and the weight type is FLOAT if the weights are from the original floating-point weights, or W8A8 if the weights are from W8A8 quantization.

```python
{
  "model_quant_type": "W8A8", # W8A8 quantization
  "fa_quant_type": "FAQuant", # FA3 quantization is enabled during quantization.
  "model.embed_tokens.weight": "FLOAT", # Embed_tokens weight from the original FP model.
  quant_weight of the self_attn.q_proj layer 0 added for "model.layers.0.self_attn.q_proj.weight": "W8A8", # quantization.
  input_scale of the self_attn.q_proj layer 0 added for "model.layers.0.self_attn.q_proj.input_scale": "W8A8", # quantization.
  input_offset of the self_attn.q_proj layer 0 added for "model.layers.0.self_attn.q_proj.input_offset": "W8A8", # quantization.
  quant_bias of the self_attn.q_proj layer 0 added for "model.layers.0.self_attn.q_proj.quant_bias": "W8A8", # quantization.
  deq_scale of the self_attn.q_proj layer 0 added for "model.layers.0.self_attn.q_proj.deq_scale": "W8A8", # quantization.
  quant_weight of the self_attn.k_proj layer 0 added for "model.layers.0.self_attn.k_proj.weight": "W8A8", # quantization.
   ...
   scale of the query_states of the self_attn layer 0 added for "model.layers.0.self_attn.fa_q.scale": "FAQuant", # quantization.
   offset of the query_states of the self_attn layer 0 added for "model.layers.0.self_attn.fa_q.offset": "FAQuant", # quantization.
   Scale of the key_states of the self_attn layer 0 added for "model.layers.0.self_attn.fa_k.scale": "FAQuant", # quantization
   Offset of the key_states of the self_attn layer 0 added for "model.layers.0.self_attn.fa_k.offset": "FAQuant", # quantization
   Scale of the key_states of the self_attn layer 0 added for "model.layers.0.self_attn.fa_v.scale": "FAQuant", # quantization
   Offset of the key_states of the self_attn layer 0 added for "model.layers.0.self_attn.fa_v.offset": "FAQuant", # quantization
   ...
}
```

###  FA3 precision tuning

#### Quantization script (NPU)
For details about the current FA quantization scripts and commands, see the example. The following table lists the redirection links.

| Script File                                         | References                                                    |
| ------------------------------------------------- | ------------------------------------------------------------ |
| [quant_qwen.py](https://gitcode.com/Ascend/msmodelslim/blob/master/example/Qwen/quant_qwen.py)    | [Attention quantization supported by Qwen2.5-72B](https://gitcode.com/Ascend/msmodelslim/blob/master/example/Qwen/README.md#qwen25-72b- supports attention quantization)|
| [quant_llama.py](https://gitcode.com/Ascend/msmodelslim/blob/master/example/Llama/quant_llama.py) | [Llama3.1-70B W8A8 quantization with attention quantization](https://gitcode.com/Ascend/msmodelslim/blob/master/example/Llama/README.md#llama31-70b-w8a8 quantization with attention quantization)|

#### This document provides only the recommended quantization configurations for Llama3.1-70B and Qwen2.5-72B in the FA3 scenario. You can adjust the parameters based on the actual situation. For details, see section [Accuracy Tuning Policies](../../case_studies/w8a8_accuracy_tuning_policy.md).

#### Quantization parameter settings for Llama3.1-70B

- Anti-outlier suppression: anti_method = "m3"
```python
anti_config = AntiOutlierConfig(anti_method="m3", dev_type="npu", dev_id=model.device.index)
```

- Quantization parameters (QuantConfig)

Activation value quantization method: act_method = 3
```python
quant_config = QuantConfig(
    a_bit=8,
    w_bit=8,
    disable_names=disable_names,
    dev_type='npu',
    dev_id=device_id,
    act_method=3,
    pr=1.0,
    w_sym=True,
    mm_tensor=False
).fa_quant(fa_amp=0)

calibrator = Calibrator(
    model, 
    quant_config, 
    calib_data=dataset_calib, 
    disable_level='L5'
)  
```

- Calibration data (calib_set)
Use about 50 BoolQ dataset samples for calibration.

- Quantization rollback (disable_names)
(1) disable_level='L5': automatically rolls back five layers.
<br>

(2) Roll back all down layers.
```python
disable_names = []
num_layers = 80
disable_idx_lst = list(range(num_layers))
for layer_index in disable_idx_lst:
    down_proj_name = "model.layers.{}.mlp.down_proj".format(layer_index)
    disable_names.append(down_proj_name)
```
(3) (Optional) Set the number of rollback layers when calling fa_quant. The accuracy of this model can meet the requirement without setting the precision of this parameter.
```python
fa_quant(fa_amp=5)
```

#### Quantization parameter settings for Qwen2.5-72B

- (Optional) Anti-outlier suppression: The accuracy can meet the requirement without anti-outlier suppression.

- Quantization parameters (QuantConfig)

Activation value quantization method: act_method = 1
```python
quant_config = QuantConfig(
    a_bit=8,
    w_bit=8,
    disable_names=disable_names,
    dev_type='npu',
    dev_id=device_id,
    act_method=1,
    pr=1.0,
    w_sym=True,
    mm_tensor=False
).fa_quant(fa_amp=0)

calibrator = Calibrator(
    model, 
    quant_config, 
    calib_data=dataset_calib, 
    disable_level='L0'
)  
```

- Calibration data (calib_set)
Use about 50 BoolQ datasets for calibration.

- Quantization rollback (disable_names)
(1) (Optional) disable_level='L0': The accuracy of this model can meet the requirement with L0 precision.
<br>(2) Roll back all down layers.
```python
disable_names = []
num_layers = 80
disable_idx_lst = list(range(num_layers))
for layer_index in disable_idx_lst:
    down_proj_name = "model.layers.{}.mlp.down_proj".format(layer_index)
    disable_names.append(down_proj_name)
```
(3) (Optional) Set the number of rollback layers when calling fa_quant. The accuracy of this model can meet the requirement without setting this parameter.
```python
fa_quant(fa_amp=5)
```

### The key steps for multi-modal FA3 quantization are as follows:

For details, see the instructions of https://gitcode.com/Ascend/msmodelslim/blob/master/example/multimodal_sd/Flux/README.md#flux-fa3- quantization and https://gitcode.com/Ascend/msmodelslim/blob/master/example/multimodal_sd/HunYuanVideo/README.md#hunyuanvideo-fa3- quantization.
