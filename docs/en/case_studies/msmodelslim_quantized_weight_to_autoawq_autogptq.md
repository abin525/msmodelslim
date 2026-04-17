# Guide to Converting msModelSlim Quantized Weights to AutoAWQ&AutoGPTQ Format

## Overview
The weight format of msModelSlim is different from that of the open source tools AutoAWQ and AutoGPTQ. Therefore, this document provides a guide to converting the weights quantized by msModelSlim to the format of the preceding open source tools, so that the weights after qwen2-7b W4A16 conversion can be directly loaded in Hugging Face format.
This guide supports only the weight conversion with the following configurations: 
W4A16 + per_group + AWQ  
W4A16 + per_group + GPTQ  
W4A16 + per_channel + GPTQ  
W8A16 + per_group + GPTQ  
W8A16 + per_channel + GPTQ

Platforms used: 
msModelSlim quantization: NPU 
Conversion script: CPU 
AutoAWQ: GPU 
AutoGPTQ: GPU

## msModelSlim Quantization

### Preparation

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (../getting_started/install_guide.md).

Install the dependencies of the foundation model quantization tool. For details, see the "Preparations" section in the Foundation Model Quantization Guide (../feature_guide/traditional_quantization_v0/foundation_model_compression.md#Preparations).

### Quantization Instructions
The quantization script is the same as the normal quantization script. For details, see the W8A8 Quantization Policy (w8a8_accuracy_tuning_policy.md).
This document uses the W4A16 quantization mode as an example. There are three points to be noted: 
a. In the outlier suppression configuration (AntiOutlierConfig), a_bit and w_bit should be set based on the quantization mode. When anti_method is set to "m3", the AWQ algorithm is used. For the GPTQ algorithm, the outlier suppression module is not required. In this case, you can comment out the related configuration.
```python
anti_config = AntiOutlierConfig(anti_method="m3", dev_type="npu", a_bit=16, w_bit=4, dev_id=device_id, w_sym=True)  
anti_outlier = AntiOutlier(model, calib_data=dataset_calib, cfg=anti_config)
anti_outlier.process()
```

b. QuantConfig configuration
The parameter configurations of per_channel and per_group are different.
(1) For per_group, you need to set the following three parameters: is_lowbit=True, open_outlier=False, and group_size=128. 
(2) In the per_channel scenario, the following three parameters do not need to be configured and should be commented out: is_lowbit=True, open_outlier=False, and group_size=128. 
(3) If AutoGPTQ is used, change w_method to GPTQ. In addition, enabling GPTQ will take a long time for quantization. 
The following is the per_group configuration of AutoAWQ:

```python
quant_config = QuantConfig(
    a_bit=16, # Number of bits for activations quantization
    w_bit=4, # Number of bits for weight requantization
    disable_names=disable_names, # Names of the layers to be manually rolled back
    mm_tensor=False, # Default value: True, indicating per-tensor quantization. False indicates per-channel quantization.
    dev_type='npu', # The quantization tool is NPU.
    dev_id=0,                       
    w_sym=True, # Symmetric quantization
    w_method='MinMax', # Weight requantization strategy
    is_lowbit=True, # The following settings are for the per_group scenario. If per-channel quantization is used, comment out the following three parameters.
    open_outlier=False,
    group_size=128                 
)
```
c. About the saved weight file
This script supports only the conversion of unsliced weights in .safetensors format. Therefore, when saving the quantized weight file, do not save it in slices. 
Reference link: [save() API description](../python_api_v0/foundation_model_compression_apis/foundation_model_quantization_apis/pytorch_save().md)
```python
calibrator.save(output_path, safetensors_name=None, json_name=None, save_type=None, part_file_size=None)
```


### Usage of the conversion script
The path of the conversion script is [ms_to_vllm.py](https://gitcode.com/Ascend/msmodelslim/blob/master/example/ms_to_vllm.py).

In step 1.1, msModelSlim is used to quantize the weights to generate quant_model_description_w4a16.json and quant_model_weight_w4a16.safetensors. Then, the conversion script ms_to_vllm.py is used to convert the weight format and generate the converted safetensors file. The usage is as follows:
```python 
Command:
python ms_to_vllm.py --model {weighted_safetensors_path} --json {weighted_json_path} --save_path  {converted_safetensors_path}  --w_bit {weight_bit}   --target_tool  {target_convert_tool}

Note:
    model: a string, which is a mandatory parameter. It indicates the quantized safetensors weight file. The absolute path or relative path of the file can be specified.
    json: a string, which is a mandatory parameter. It indicates the quantized JSON weight description file. The absolute path or relative path of the file can be specified.
    save_path: a string, which is an optional parameter. The default value is ./res.safetensors. The save_path parameter can only be used to create and save files in an existing directory. Directories cannot be created.
    w_bit: an integer, which is an optional parameter. The value range is [4, 8]. The default value is 4, indicating that the number of quantized weight bits is 4.
    target_tool: optional parameter of the string type. The value can be [awq, gptq]. The default value is awq, indicating that the target tool for conversion is AutoAWQ.

Example
Copy the weight conversion script to the quantized weight directory, and then run the following command in the directory. The converted weight script file res.safetensors is generated in the directory.
python ms_to_vllm.py --model ./quant_model_weight_w4a16.safetensors  --json ./quant_model_description_w4a16.json  --save_path res.safetensors --target_tool awq 

```

## Open Source Tool AutoAWQ for Quantization and Inference

### Preparation
For details about the environment configuration, quantization, and inference of the open source tool, see the README .md file on GitHub. The link is https://github.com/casper-hansen/AutoAWQ.

### Quantization Instructions
For AutoAWQ quantization, note that GEMM is used in the version. If no dataset is passed, an error may be reported. You need to pass the val.jsonl file of the dataset. For details, visit https://github.com/casper-hansen/AutoAWQ/issues/506.
The dataset can be obtained from https://huggingface.co/datasets/mit-han-lab/pile-val-backup/blob/main/val.jsonl.zst. If `trust_remote_code` is set to `True`, the code file in the floating-point model weight may be executed. Ensure that the floating-point model is from a secure and reliable source.    
The following is an example of the AutoAWQ quantization script:

```python
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
from datasets import load_dataset
import torch

model_path = 'qwen2_7b_instruct' # Weight path of the floating-point model
quant_path = 'quant_qwen2_7b_awq_4_g128' # Path for saving the quantized floating-point model.

# The value of q_group_size is the same as that of group_size in msModelSlim quantization.
quant_config = {"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"}

# Load model
model = AutoAWQForCausalLM.from_pretrained(
    model_path, low_cpu_mem_usage=True, use_cache=False, device_map='auto',
    local_files_only=True,
    torch_dtype=torch.bfloat16
)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)

data = load_dataset("json", data_files='./val.jsonl')['train']

calib_data = [text for text in data["text"] if text.strip() != '' and len(text.split(' ')) > 20]

# Quantize
model.quantize(tokenizer, quant_config=quant_config)

# Save quantized model
model.save_quantized(quant_path)
tokenizer.save_pretrained(quant_path)

print(f'Model is quantized and saved at "{quant_path}"')

```

### Inference Instructions
First, modify the model.safetensors.index.json file of the weight path after AutoAWQ quantization. Change the weight file name in weight_map to the weight file name generated by the conversion script in section 1.2, replace the weight file with the weight file generated by the conversion script in section 1.2, and then run the inference script. If `trust_remote_code` is set to `True`, the code file in the floating-point model weight may be executed. Ensure that the floating-point model is obtained from a secure and reliable source.

The following is an example of the AutoAWQ inference script test dialog:
```python
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

quant_path = './quant_qwen2_7b' # Path for storing the quantized floating-point model.

# Load model
model = AutoAWQForCausalLM.from_quantized(quant_path, fuse_layers=True)
tokenizer = AutoTokenizer.from_pretrained(quant_path, trust_remote_code=True, local_files_only=True)

test_prompt = "what is deep learning:"
test_input = tokenizer(test_prompt, return_tensors="pt")
print("model is inferring...")
model.eval()
generate_ids = model.generate(
    test_input.input_ids.cuda(),
    attention_mask=test_input.attention_mask.cuda(), 
    max_new_tokens=16
)

res = tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
for idx, item in enumerate(res):
    print(item)
```

If the quantization configuration file is not obtained using AutoAWQ quantization and the quantized model converted by msModelSlim is directly used for inference, perform the following steps:

1. Copy the original configuration file of the floating-point model to the directory where the weight file generated after msModelSlim quantization is stored. 
2. Modify the model.safetensors.index.json file in the weight path after quantization. Change the weight file name in weight_map to the weight file name generated by the conversion script in section 1.2. 
3. Modify the config.json file and add the quantization_config parameter. The bits parameter indicates the number of bits of the quantized weight, which is the same as the group_size parameter of msModelSlim. You can use the config.json file generated after autoAWQ quantization for configuration. For details, see section 2.2.   
The following uses Qwen2-7B-Instruct and W4A16+AWQ as an example to describe how to add the quantization_config parameter to the config.json file.
```json
{
  "model_type": "qwen2",
  "torch_dtype": "bfloat16",
  ···The preceding is an example of the original JSON parameters.···
  ···Add the following parameters:···
  "quantization_config": {
    "bits": 4,
    "group_size": 64,
    "version": "gemm",
    "zero_point": true
  }
}
```

4. Run the inference script by referring to section 2.3.



## Quantization and Inference Using the Open Source Tool AutoGPTQ

### Preparation
For details about the environment configuration, quantization, and inference of the open source tool, see the README .md file on GitHub. The link is as follows: https://github.com/AutoGPTQ/AutoGPTQ 

### Quantization Instructions
The procedure for converting msModelSlim to the AutoGPTQ weight format for inference is similar to that for converting msModelSlim to the AutoAWQ weight format. First, read the README .md file of AutoGPTQ (as described in section 3.1) and modify related configuration parameters by referring to the quantization example. Then, perform quantization and generate the quantized weight file. 
The modified configurations include the path and BaseQuantizeConfig API. In the BaseQuantizeConfig API, bits indicates the number of bits of the quantized weight, which is the same as w_bit in msModelSlim. In the per_group scenario, the value of group_size is the same as that in msModelSlim. In the per_channel scenario, group_size is set to -1.

### Inference Instructions
Transfer the res.safetensors file that has been quantized by msModelSlim and converted by the conversion script to the quantized weight directory generated by the GPU to replace the previous quantized weight file. The file name must be the same as the original one. Other files do not need to be modified.
The following is an example of the inference script:
```python
from transformers import AutoTokenizer, TextGenerationPipeline
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

model_path = "./qwen2_7b_instruct" # Path to the floating-point model weight
quant_path = "./ms_to_gptq" # Path to the quantized floating-point model

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
examples = [
    tokenizer(
        "auto-gptq is an easy-to-use model quantization library with user-friendly apis, based on GPTQ algorithm."
    )
]

# Load the unquantized model. By default, the model is always loaded to the CPU memory.
model = AutoGPTQForCausalLM.from_quantized(quant_path, device="cuda:0")
print(tokenizer.decode(model.generate(**tokenizer("auto_gptq is", return_tensors="pt").to(model.device))[0]))
```

If the quantization configuration file is not obtained using autoGPTQ, perform the following steps to use the quantized model converted by msModelSlim for inference:

1. Copy the original configuration file config.json and model.safetensors.index.json of the floating-point model to the directory where the weight file generated after msModelSlim quantization is stored.  
2. Modify the model.safetensors.index.json file in the quantized weight path. Change the weight file name in weight_map to the weight file name generated by the conversion script in section 1.2. 
3. Create the quantize_config.json file in the quantized weight path. The bits parameter indicates the number of bits of the quantized weight, and the group_size parameter is the same as that of msModelSlim. You can refer to the quantize_config.json file generated after autoGPTQ quantization for configuration. 
The following uses Qwen2-7B-Instruct and W4A16+GPTQ as examples to describe how to create a quantize_config.json file.
```json
{
  "bits": 4,
  "group_size": 64
}
```

4. Run the inference script by referring to section 3.3.

## Conclusion
After the preceding steps are performed, msModelSlim is successfully quantized on the NPU, and the quantized weights can be successfully inferred by AutoAWQ and AutoGPTQ after being converted using the conversion script.
