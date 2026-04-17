# W8A8 quantization accuracy Tuning Policies

## Overview
The W8A8 quantization accuracy tuning policy is used to verify and optimize the accuracy of the model by using the msModelSlim quantization tool and precision test tool. After the W8A8 quantization, the accuracy of the foundation model drops significantly. You can refer to the accuracy tuning policies in this document to optimize the model.

Note: 
1. Special configuration suggestions for models: If the ChatGLM model (such as ChatGLM2-6B) is used, you are advised to manually set the number of threads to improve the running efficiency. For other models, you do not need to set the number of threads.

2. Transformers version adaptation description: The ChatGLM2-6B model depends on the Transformers library of version 4.40.2. If a Transformers-related error is reported during running, you can downgrade the library version to 4.40.2 to solve the compatibility problem.
```python
# Setting the number of threads
export OMP_NUM_THREADS=48

```

## Preparation

Refer to the following two documents to complete the preparations before using the tool: 
Install the msModelSlim tool. For details, see the msModelSlim Tool Installation Guide (../getting_started/install_guide.md). 
and [Installation of the Foundation Model Quantization Tool Dependencies](../feature_guide/traditional_quantization_v0/foundation_model_compression.md#Preparations).

## Sample Code

The following is an example of W8A8 quantization and fake-quantization for accuracy testing (NPU):

```python
"""
1. Import related dependencies.
"""
import os
import json
import torch
import torch_npu # If you need to use the NPU for quantization,
from transformers import AutoTokenizer, AutoModelForCausalLM
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlierConfig, AntiOutlier
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig
from precision_tool.precision_tool import PrecisionTest # precision_tool is used for fake-quantization to test accuracy.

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
        data = json.loads(line) # Convert the string into a dictionary.
        while i < 50: # Obtain 50 calibration data records.
            calib_set.append(data)
            i += 1

dataset_calib = get_calib_dataset(tokenizer, calib_set)


"""
4. Outlier suppression AntiOutlier(W8A8)
"""
anti_config = AntiOutlierConfig(anti_method="m2", dev_type="npu", dev_id=device_id)
anti_outlier = AntiOutlier(model, calib_data=dataset_calib, cfg=anti_config)
anti_outlier.process()


"""
5. Setting the rollback layer
"""
"""
Some quantized network layers have great impact on the accuracy. Therefore, these network layers need to use floating-point weights for computation. The disable_names parameter specifies the network layers that need to be rolled back.
"""
disable_names = []


"""
6. Perform PTQ calibration and store quantization parameters for deployment.
"""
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

res = tokenizer.batch_decode(
    generate_ids, 
    skip_special_tokens=True, 
    clean_up_tokenization_spaces=False
)
for idx, item in enumerate(res):
    print(item)

```

After the Calibrator.run() method is called, the model passed during Calibrator construction is replaced with the fake-quantized model, which can be directly called for forward inference to test the dialog effect. 
If the fake-quantization result is not ideal, you can optimize the model by referring to the following methods:



## Parameter Tuning Procedure for W8A8 Quantization

### 1. Adjusting outlier suppression
Reason: Outliers are suppressed during quantization to enable better quantization.

```python
anti_config = AntiOutlierConfig(
    anti_method="m2",
    dev_type="npu",
    dev_id=device_id
)
```

Optimizable parameter: anti_method 

m1: SmoothQuant algorithm 
m2: upgraded version of SmoothQuant 
m3: AWQ algorithm (applicable to W8A16/W4A16) 
m4: optimized SmoothQuant algorithm 
m5: CBQ algorithm 
m6: Flex smooth quantization algorithm

m1, m2, m4, m5, and m6 are applicable to W8A8.
You are advised to try m1 to m6 because different models have different performance on different outlier suppression algorithms. Currently, m2 has been adapted to the qwen-vl and llava-v1.5-7b multimodal models.

### 2. Selecting quantization parameters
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
)

calibrator = Calibrator(
    model, 
    quant_config, 
    calib_data=dataset_calib, 
    disable_level='L0'
)  
```


Optimizable parameters: disable_names, disable_level, and act_method 
[You can add a rollback layer (adjusting it at the end is recommended). You can manually set the rollback layer using disable_names based on experience, or use the disable_level automatic rollback function to automatically roll back the linear layer that greatly affects the accuracy based on certain criteria.]

disable_names: manually specify the rollback layer (based on theoretical experience and log information).
disable_level='L0': automatic rollback


act_method: activation value quantization method. 
    The default value of act_method is 1. This parameter can be set to 1, 2, or 3. 
    1: min-max quantization mode 
    2: histogram quantization mode 
    3: mixed quantization mode of min-max and histogram 
    3 is recommended in LLM scenarios.

### 3. Calibration dataset adjustment
1. If the algorithm cannot improve the accuracy, you can increase the calibration dataset size (10 to 50 records). 
(Generally, the accuracy can be improved by increasing the dataset size. However, after the dataset size reaches a certain value, the accuracy improvement is limited. In some scenarios, reducing the dataset size can improve the accuracy. (For example, in long data scenarios.)) 
2. In specific scenarios, use the data of the application scenario as the calibration dataset. 
(When selecting the calibration dataset, you need to consider the specific inference scenario during model deployment. For example, for a Chinese model, use Chinese input as the calibration dataset; for an English model, use English input; for a code generation model, use code generation tasks; for a model that supports both Chinese and English, use a mixed calibration dataset of Chinese and English.) 
3. Exclude the data whose model output changes greatly before and after quantization as the calibration dataset. 
4. Pay attention to the format of the calibration dataset: 
In the following example, get_calib_dataset is used to adjust the format of the calibration dataset. The boolq dataset is used as the calibration dataset. The format of the boolq dataset is dict={"question":str, "title":str, "answer":bool, "passage":str}. However, the data format required by the tokenizer is "str" (a single prompt), "List[str]" (a single or multiple prompts), or "List[List[str]]" (multiple prompts).
 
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
Note: You need to copy the precision_tool folder (https://gitcode.com/Ascend/msmodelslim/tree/master/precision_tool) and security folder (https://gitcode.com/Ascend/msmodelslim/tree/master/security) in the msmodelslim folder to the same directory as the quantization script, and then place the dataset to be tested in the precision_tool folder. For details, see the description of the precision tool and the link for downloading the dataset (see../feature_guide/traditional_quantization_v0/foundation_model_compression.md#).


### 4. Quantization rollback
Reason for quantizing the foundation model: Model quantization can reduce the model size, reduce the computation workload, reduce the memory usage, and improve the inference speed.

Reason for quantizing the linear layers of the foundation model: The foundation model has a large number of linear layers, a large number of weights, and matrix multiplication (heavy computation workload). By quantizing the weights and activations of the linear layers, the model size can be reduced, the computation workload can be reduced, the memory usage can be reduced, and the inference speed can be improved.

Reason for unquantization: Some linear layers are sensitive to quantization. After quantization, the accuracy of these layers will drop. These layers are not suitable for quantization and should be computed using floating-point numbers. This process is called rollback. You can set disable_names to control which linear layers should be rolled back.

How to determine the sensitivity: The printed logs on the device display the range_parm value of the activation quantization input of each layer. A larger range_parm value indicates higher sensitivity.  
Example of printed logs on the device:
```python
Timestamp - msmodelslim-logger - INFO - use histogram observer:transformer.encoder.layers.27.mlp.dense_h_to_4h.quant_input, range_parm:41.21875
```
In this example, the value of range_parm is 41.21875, which is much larger than that of other layers in the log. This indicates that the layer is sensitive and needs to be rolled back.

Quantization rollback methods: There are two methods: manual rollback and automatic rollback. You are advised to perform manual rollback first. If you are not sure about which model layers need to be rolled back or the accuracy of manual rollback is poor, perform automatic rollback.

Note: Quantization rollback will cause performance loss.

#### Manual rollback — disable_names 
disable_names=[]: [] indicates the name of the layer to be manually rolled back. If this parameter is not added, the rollback is not performed.

Perform the rollback in the following sequence: 
1. Roll back the down_proj layer (precision-sensitive): sampling layer of the MLP. If down_proj is not identified, check out_features. The layer with a smaller value is the downsample layer. 
2. Roll back the o_proj layer (usually precision-sensitive): the last linear layer in self_attention. (The order displayed in the model is only the initialization order. You need to check the actual calling order in the model code.) 
3. Based on the theoretical experience or the value of range_parm in the logs printed by the terminal, find the quantization-sensitive layer and roll it back.

The following example shows how to manually roll back all down_proj layers of chatglm2-6b.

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

#### Automatic rollback — disable_level
During automatic rollback, the linear layers that have a greater impact on the accuracy are rolled back in descending order of the values of the range_parm parameter.
If disable_level='Lx' is set, x indicates the number of linear layers to be automatically rolled back. The names of the rolled-back layers are displayed on the terminal. If disable_level='L0' is set, no rollback is performed. If the number of layers specified by x exceeds the number of model layers, all layers are rolled back, and no error is reported.

### 5 KV Cache int8 quantization

You can call the kv_quant function after QuantConfig to enable KV Cache int8 quantization. 
```python
quant_config = QuantConfig(
    a_bit=8,
    w_bit=8,
    disable_names=disable_names,
    dev_type='npu',
    dev_id=device_id
).kv_quant()

```
In long-sequence scenarios, the KV cache occupies a large amount of GPU memory. The KV cache quantization can reduce the GPU memory usage and increase the number of concurrent requests. 
Calling the kv_quant function automatically sets use_kvcache_quant in QuantConfig to True. 
If use_kvcache_quant is set to True, KV cache quantization is enabled. It can be used together with W8A8, W8A16, and sparse quantization.

### 6. FA3 quantization

[FA quantization usage description](../feature_guide/traditional_quantization_v0/foundation_model_quantization_and_calibration.md#fa3 quantization) 


### 7. The following uses chatglm2-6b as an example to describe the accuracy changes after step-by-step optimization.
The accuracy in the table is obtained by performing the following steps in sequence. (The accuracy is for reference only.)
  | Step                | Parameter Change Description                                                                                                                                                               | Accuracy|
  | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
  | Accuracy of the original floating-point model          |     None                    | 0.794   |
  | Add the QuantConfig quantization parameter.         | disable_names = [], act_method = 3, disable_level = "L0", and the number of dataset_calib data records is 2.                                                                                                          | 0.519   |
  | Add outlier suppression.            | anti_method = "m2"|  0.497 |
  | Add BoolQ calibration data.           | Increase from 2 to 50.|  0.505 |
  | Add unquantization (manual rollback).          | Manually roll back mlp.down_proj in all layers.                         | 0.793   |
  | Add unquantization (automatic rollback).         |        disable_names = [], set disable_level = "L28"                                                                                            | 0.791  |
  | Add unquantization (manual rollback + automatic rollback).            | Manually roll back 10 layers of disable_names, disable_level = "L28".|  0.795 |


### 8. Model inference after quantization
After model quantization, you can deploy and perform inference on the model based on MindIE and vLLM.
