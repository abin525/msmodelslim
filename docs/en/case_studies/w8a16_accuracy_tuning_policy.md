# W8A16 Quantization Policy

## Overview

W8A16 quantization refers to quantizing only the weights, which is applicable to scenarios that require high precision.
The W8A16 quantization accuracy quantization policy is used to verify and optimize the precision by using the msModelSlim quantization tool and precision test tool. The W8A16 quantization itself has high precision. After quantization, the precision of most models can meet the requirements. Therefore, the precision debugging process is not described in detail. If the precision of the W8A16 quantization is found to be unqualified, you can debug the model by referring to the precision optimization policy in this document. In addition, this document describes only the parameters and methods related to precision optimization.

Notes:
The ChatGLM2-6B model depends on the Transformers library of version 4.40.2. If a Transformers-related error is reported during model running, you can downgrade the library version to 4.40.2 to solve the compatibility issue.

## Preparation

Refer to the following two documents to complete the preparations before using the tool: 
Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (../getting_started/install_guide.md). 
and [Installation of the Foundation Model Quantization Tool Dependencies](../feature_guide/traditional_quantization_v0/foundation_model_compression.md#Preparations).

## Sample Code

The following is an example of W8A16 quantization and fake-quantization for precision testing (NPU): 

```python
import os
import json
import torch
import torch_npu # If you need to use the NPU for quantization,
from transformers import AutoTokenizer, AutoModelForCausalLM
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlierConfig, AntiOutlier
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig
from precision_tool.precision_tool import PrecisionTest # precision_tool is used for fake-quantization for precision testing.

SEQ_LEN_OUT = 100
device_id = 0
batch_size = 5

# If the NPU is used for quantization, enable binary compilation to avoid online operator compilation.
torch.npu.set_compile_mode(jit_compile=False)
option = {}
option["NPU_FUZZY_COMPILE_BLACKLIST"] = "ReduceProd"
torch.npu.set_option(option)

"""
2. Import the related model.
"""
fp16_path = '/data/chatglm2-6b' # Path of the original floating-point model.

tokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path=fp16_path,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path=fp16_path,
    local_files_only=True,
    device_map="auto",
    torch_dtype="auto"
).eval()

"""
Test the floating-point precision of the original model using the dataset. (In this example, boolq is selected.)
"""
precision_test = PrecisionTest(model, tokenizer, "boolq", batch_size, "npu")
precision_test.test()

"""
3. Obtain the calibration data.
"""
# Generally, data is stored on the CPU. When the NPU is used for quantization, you need to specify the data to be stored on the NPU.
def build_prompt(title, text, passage):
    prompt = f"{title} -- {passage}\nQuestion:{text}?\nAnswer:"
    return prompt

def get_calib_dataset(tokenizer, calib_list, device=f"npu:{device_id}"):
    calib_dataset = []
    for calib_data in calib_list:
        title = calib_data["title"]
        text = calib_data["question"]
        passage = calib_data["passage"]
        queries = build_prompt(title, text, passage)
        inputs = tokenizer(queries, return_tensors='pt')
        calib_dataset.append([inputs.data['input_ids'].to(device), inputs.data['attention_mask'].to(device)])     
    return calib_dataset

entry = "/path/to/calib_dataset" # In this example, the calibration data is precision_tool/dataset/boolq/dev.jsonl.
calib_set = []
i = 0
with open(entry, encoding="utf-8") as file:
    for line in file:
        data =json.loads(line) # Convert the string into a dictionary.
        while i < 50: # Obtain 50 calibration data records.
            calib_set.append(data)
            i += 1

dataset_calib = get_calib_dataset(tokenizer, calib_set)


"""
4. Outlier suppression AntiOutlier(W8A16)
"""
anti_config = AntiOutlierConfig(anti_method="m3", dev_type="npu", dev_id=device_id)
anti_outlier = AntiOutlier(model, calib_data=dataset_calib, cfg=anti_config)
anti_outlier.process()

"""
5. Setting the rollback layer
"""
"""
Some quantized network layers have great impact on the accuracy. Therefore, these network layers need to use floating-point weights for computation. The disable_names field indicates the network layers that need to be rolled back.
"""
disable_names = []
disable_names.append('lm_head')

"""
6. Perform PTQ calibration and store quantization parameters for deployment.
"""
quant_config = QuantConfig(
    a_bit=16,
    w_bit=8,
    disable_names=disable_names,
    dev_type='npu',
    dev_id=device_id,
    w_method='MinMax',
    pr=1.0,
    w_sym=True,
    mm_tensor=False
)

Automatically rolling back calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0') # disable_level: by n linear layers
calibrator.run() # Perform PTQ calibration.
calibrator.save('/save/path', save_type=["safe_tensor", "numpy"]) # "safe_tensor" corresponds to the weights in the safetensors format, and "numpy" corresponds to the weights in the .npy format.


"""
Test the fake-quantized model accuracy on the dataset. (In this example, boolq is selected.)
"""
precision_test = PrecisionTest(model, tokenizer, "boolq", batch_size, "npu")
precision_test.test()

"""
7. (Optional) Verify the fake-quantized model for one round of inference.
"""
print("testing quantized weights...")
test_prompt = "Common sense questions and answers\n\nQuestion: How to learn a new language\nFactual answer:"
test_input = tokenizer(test_prompt, return_tensors="pt")
print("model is inferring...")
model = model.to(f"npu:{device_id}")
model.eval()
generate_ids = model.generate(
    test_input.input_ids.to(f"npu:{device_id}"), 
    attention_mask=test_input.attention_mask.to(f"npu:{device_id}"), 
    max_new_tokens=SEQ_LEN_OUT
)

res = tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
for idx, item in enumerate(res):
    print(item)
```

After the Calibrator.run() method is called, the model passed during Calibrator construction is replaced with the fake-quantized model, which can be directly called for forward inference to test the dialog effect. If the fake-quantized result is not ideal, you can optimize the model by referring to the following methods.


## Procedure for optimizing the accuracy of the W8A16 quantized model

### 1. Adjusting outlier suppression
 The msModelSlim tool uses AntiOutlierConfig to generate outlier suppression configurations to enable the outlier suppression function. Principle: Outliers are suppressed during quantization to improve the accuracy of the quantized model. For W8A16 quantization, m3 is recommended. m3 is the AWQ algorithm, which is also the requantization algorithm for weights. It can be considered that the abnormal values in the weights are suppressed. However, the logic is the same as that of the activation value suppression algorithm. The setting method is as follows:

```python
anti_config = AntiOutlierConfig(anti_method="m3", dev_type="npu", dev_id=device_id)  
anti_outlier = AntiOutlier(model, calib_data=dataset_calib, cfg=anti_config)
anti_outlier.process()
```
In addition, there are six algorithms for anti_method. m3 is used for weight requantization, and the other five algorithms are used for activation value quantization. If you want to optimize the activation value accuracy, you are advised to try the algorithms from m1 to m6 one by one.


### 2. Selecting quantization parameters
```python
quant_config = QuantConfig(
    a_bit=16,
    w_bit=8,
    disable_names=disable_names,
    dev_type='npu',
    dev_id=device_id,
    w_method='MinMax',
    w_sym=True,
    mm_tensor=False
)
```
In the W8A16 scenario, the accuracy drop of most models can be controlled within 0.5% using the simplest MinMax algorithm. The optimization process is as follows: MinMax -> HQQ->GPTQ (This process is time-consuming and is not recommended unless necessary.)
The MinMax algorithm directly maps simple floating-point numbers to the int8 data range.
HQQ is an algorithm that can quickly quantize large models without training data, and the compression quality is comparable to that of training-based methods.
GPTQ is an efficient post-quantization algorithm for large-scale pre-trained models.
Generally, symmetric quantization (w_sym=True) and per-channel quantization (mm_tensor=False) are selected for requantization.
You can add a rollback layer (adjusting it at the end is recommended) and manually set it using disable_names based on experience.


### 3. Calibration dataset adjustment
1. If the algorithm cannot improve the accuracy, you can increase the calibration dataset size (10 to 50 samples). 
In normal cases, the accuracy can be improved by increasing the data volume. However, after a certain amount of data is reached, the impact of increasing the data volume on the accuracy is limited. In some scenarios, reducing the data volume can improve the accuracy, for example, in long data scenarios.
2. In specific scenarios, use the data of the application scenario as the calibration dataset. 
When selecting the calibration dataset, consider the specific inference scenario during model deployment. For example, for a Chinese model, Chinese input needs to be used as the calibration dataset.
For an English model, English input is used. For a code generation model, code generation tasks are used.
For a model that supports both Chinese and English, a mixed calibration dataset of Chinese and English is recommended. 
3. Exclude the data whose model output changes greatly before and after quantization as the calibration dataset. 
4. Pay attention to the format of the calibration dataset. 
In the following example, get_calib_dataset is used to adjust the format of the calibration dataset. The following uses the boolq dataset as an example. The format of the boolq dataset is dict={"question":str, "title":str, "answer":bool, "passage":str}. However, the data format required by the tokenizer is "str" (a single prompt), "List[str]" (a single or batch of prompts), or "List[List[str]]" (a batch of prompts).

```python
def get_calib_dataset(tokenizer, calib_list, device=f"npu:{device_id}"):
    calib_dataset = []
    for calib_data in calib_list:
        title = calib_data["title"]
        text = calib_data["question"]
        passage = calib_data["passage"]
        queries = build_prompt(title, text, passage)
        inputs = tokenizer(queries, return_tensors='pt')
        calib_dataset.append([inputs.data['input_ids'].to(device), inputs.data['attention_mask'].to(device)])       
    return calib_dataset
```
Note: [Usage of Precision Tool and download link of the dataset](../feature_guide/traditional_quantization_v0/foundation_model_compression.md#Precision Locating Method) 

### 4. Quantization rollback
The reason for unquantization is as follows: Some network layers are sensitive to quantization, and quantization will cause a large accuracy drop. These layers are not suitable for quantization and should use floating-point numbers for computation. This process is called rollback (only linear layers are rolled back). You can set disable_names to control which layers should be rolled back.
The reason why only linear layers are rolled back is as follows: In a foundation model, there are a large number of linear layers, a large number of weights, and matrix multiplication (a large amount of computation). By quantizing the weights and activations of linear layers, the model size can be reduced, the computation workload can be reduced, the memory usage can be reduced, and the inference speed can be improved. 
How to determine the sensitivity: The log of the device displays the range_parm value of the activation quantization input of each layer. A larger range_parm value indicates higher sensitivity. 

The requantization operation procedure is as follows:
1. Determine the layers to be rolled back. Check the value of range_parm in the log. A larger value indicates that the layer needs to be rolled back more. For example, the down_proj layer and o_proj layer.
2. Operation method: Set disable_names in QuantConfig to specify the quantization-sensitive layers that need to be manually rolled back.

In addition, W8A16 supports only manual rollback and does not support automatic rollback (by setting disable_level='L0').
Note: Quantization rollback will cause performance loss.

The following example shows how to manually roll back all down_proj layers of chatglm2-6b:

```python
disable_names=[
    'transformer.encoder.layers.0.mlp.dense_4h_to_h',
    'transformer.encoder.layers.1.mlp.dense_4h_to_h',
    'transformer.encoder.layers.2.mlp.dense_4h_to_h',
    'transformer.encoder.layers.3.mlp.dense_4h_to_h',
    'transformer.encoder.layers.4.mlp.dense_4h_to_h',
    'transformer.encoder.layers.5.mlp.dense_4h_to_h',
    'transformer.encoder.layers.6.mlp.dense_4h_to_h',
    'transformer.encoder.layers.7.mlp.dense_4h_to_h',
    'transformer.encoder.layers.8.mlp.dense_4h_to_h',
    'transformer.encoder.layers.9.mlp.dense_4h_to_h',
    'transformer.encoder.layers.10.mlp.dense_4h_to_h',
    'transformer.encoder.layers.11.mlp.dense_4h_to_h',
    'transformer.encoder.layers.12.mlp.dense_4h_to_h',
    'transformer.encoder.layers.13.mlp.dense_4h_to_h',
    'transformer.encoder.layers.14.mlp.dense_4h_to_h',
    'transformer.encoder.layers.15.mlp.dense_4h_to_h',
    'transformer.encoder.layers.16.mlp.dense_4h_to_h',
    'transformer.encoder.layers.17.mlp.dense_4h_to_h',
    'transformer.encoder.layers.18.mlp.dense_4h_to_h',
    'transformer.encoder.layers.19.mlp.dense_4h_to_h',
    'transformer.encoder.layers.20.mlp.dense_4h_to_h',
    'transformer.encoder.layers.21.mlp.dense_4h_to_h',
    'transformer.encoder.layers.22.mlp.dense_4h_to_h',
    'transformer.encoder.layers.23.mlp.dense_4h_to_h',
    'transformer.encoder.layers.24.mlp.dense_4h_to_h',
    'transformer.encoder.layers.25.mlp.dense_4h_to_h',
    'transformer.encoder.layers.26.mlp.dense_4h_to_h',
    'transformer.encoder.layers.27.mlp.dense_4h_to_h',
]

```
### 5 KV Cache int8 quantization

You can call the kv_quant function after QuantConfig to enable KV Cache int8 quantization. 
```python
quant_config = QuantConfig(
    a_bit=16,
    w_bit=8,
    disable_names=disable_names,
    dev_type='npu',
    dev_id=device_id
).kv_quant()

```
In long-sequence scenarios, the KV cache occupies a large amount of GPU memory. KV cache quantization can reduce the GPU memory usage and increase the number of concurrent tasks. 
Calling the kv_quant function automatically sets use_kvcache_quant in QuantConfig to True. 
If use_kvcache_quant is set to True, KV cache quantization is enabled. It can be used together with W8A8, W8A16, and sparse quantization.
