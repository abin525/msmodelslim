# Compression and structure optimization (mainly for large models)

## Foundation Model Quantization

The foundation model quantization tool converts high-bit floating-point numbers into low-bit fixed-point numbers, for example, from 16 bits to 8 bits, to directly reduce the model weight volume and generate quantization parameters and weight files. On the premise that no training cost is required, compress a foundation model after training and and maintain its accuracy to the maximum extent.

### Preparations

- This feature is supported only by the following products.
    - Atlas inference products (Atlas 300I Duo inference card)
    - Atlas training series products
    - Atlas A2 training products/Atlas 800I A2 inference products/A200I A2 Box heterogeneous components

- Install the msModelSlim tool. For details, see the msModelSlim Tool Installation Guide (../../getting_started/install_guide.md).
- You have installed the following dependencies.
  If you run the following commands as a non-root user, add --user to the end of each command, for example, pip3 install onnx --user. In some development environments, the dependencies may not be completely matched. In this case, modify the dependency version based on the error message displayed on the GUI.
```
pip3 install numpy==1.25.2
pip3 install transformers       # The version must be 4.29.1 or later. For the LLaMA model, the 4.29.1 version must be installed.
pip3 install accelerate==0.21.0 # If you need to quantize the model using the NPU multi-card parallel mode, the version must be 0.28.0 or later.
pip3 install tqdm==4.66.1
```
- (Optional) If you need to quantize the model using the NPU multi-card parallel mode in the large model quantization tool, disable the virtual memory of the NPU device and manually configure the environment of the device sequence where quantization will be performed.
```
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False # Disable the virtual memory of the NPU.
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 # Configure the environment of the device sequence where quantization will be performed.
```
Description
Only Atlas training products and Atlas A2 training products/Atlas 800I A2 inference products/A200I A2 Box heterogeneous components support this function.

- (Optional) If you need to use the requantization mode of the NF in the large model quantization tool,
Description
Only Atlas training products and Atlas A2 training products/Atlas 800I A2 inference products/A200I A2 Box heterogeneous components support this function.
- (Optional) If the W4A4_FLATQUANT_DYNAMIC quantization mode is required in the large model quantization tool, only the Atlas training products, Atlas A2 training products, Atlas 800I A2 inference products, and A200I A2 Box heterogeneous components support this function.

### Function Description

For details, see the [Verified Model List](../../model_support/foundation_model_support_matrix.md).

### Description

The large model compression technology is mainly used to quantize and compress common large language models. However, when quantizing models with special structures, the msModelSlim tool may have the following restrictions:

The MoE model supports W8A8_per-token, W8A16 per-channel, and W8A16 per-group quantization scenarios, but does not support low-bit sparse quantization.
The multimodal model supports only the W8A16 quantization scenario, but does not support the W8A8 quantization scenario or low-bit sparse quantization.

### Implementation Process
Figure 1 Quantization API call sequence

! [Quantization API call sequence](../figures/[pytorch]quantization_api_calling.png)

The key steps are as follows:

1. Prepare the original model and calibration data.

2. (Optional) Use the outlier suppression function to suppress outliers in the LLM model. You can determine whether to enable this function based on the accuracy retention policy.
    - Use AntiOutlierConfig to generate the outlier suppression configuration.
    - Call the AntiOutlier API to pass the model and calibration data to generate a suppressor.
    - Call the process() method of the suppressor to suppress outliers in the original model.

3. Use QuantConfig to generate the quantization configuration.

4. Call the Calibrator API to build a quantization calibration object based on the original model, quantization configuration, and calibration data.

5. Call the run() method of the generated quantization calibration object to quantize the original model.

6. Call the save() API of the generated quantization calibration object to save the quantized model, including the model quantization weights and model-related parameters, for subsequent quantization model deployment. For details, see the section about the models that have been adapted to quantization in the [Supported Models](https://www.hiascend.com/document/detail/zh/mindie/20RC1/modellist/mindie_modellist_0001.html) of MindIE.

### Quantization Procedure (ChatGLM2-6B As an Example)

1. Prepare the model, weight file, and calibration data. This example uses ChatGLM2-6B as an example. The following is an example directory:
```
├── config.json
├── configuration_chatglm.py
├── modeling_chatglm.py
├── pytorch_model-00001-of-00007.bin
├── pytorch_model-00002-of-00007.bin
├── pytorch_model-00003-of-00007.bin
├── pytorch_model-00004-of-00007.bin
├── pytorch_model-00005-of-00007.bin
├── pytorch_model-00006-of-00007.bin
├── pytorch_model-00007-of-00007.bin
├── pytorch_model.bin.index.json
├── quantization.py
├── README.md
├── tokenization_chatglm.py
├── tokenizer.model
├── tokenizer_config.json
```

2. Before quantizing the ChatGLM2-6B model, install the required dependencies. If a message is displayed indicating that a dependency is missing during the running of the quantization tool, install it as prompted.
```
pip3 install protobuf==4.24.1
pip3 install sentencepiece==0.1.99
pip3 install sympy==1.11.1
pip3 install transformers==4.43.0 # For details, see the version requirements in the chatglm2-6b/config.json file in the ChatGLM2-6B repository.
```

3. Create the quant.py quantization script of the model, edit the quant.py file, import the sample code based on the actual quantization scenario, and modify the code as required.

    - The following is an example of the code to be imported in the W8A8 per_channel quantization scenario. For details about the code to be imported in the kvcache, lowbit, and per_token quantization scenarios, see the [w8a8 quantization scenario](quantization_and_sparse_quantization_scenario_import_code_examples.md).

```
# Importing related dependencies
import torch 
import torch_npu   # Skip this step if quantization is performed on the CPU.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True) # If there is custom code, set trust_remote_code to True. Ensure that the loaded modeling file is secure.
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
  ).npu() # If multi-device quantization is performed on the NPU, you need to configure the device_map='auto' parameter based on the prerequisites and remove the .npu() parameter when creating the model. If quantization is performed on the CPU, you need to configure the torch_dtype=torch.float32 parameter and remove the .npu() parameter when creating the model. If there is custom code, set trust_remote_code to True. Ensure that the loaded modeling file is secure.
# Prepare calibration data. Modify it based on your requirements.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "How can I learn Python?",
              "Please help me write a report on the optimization of foundation model inference:",
              "Top tourist attractions in China"]
#Function definition for obtaining calibration data
def get_calib_dataset(tokenizer, calib_list):
    calib_dataset = []
    for calib_data in calib_list:
        inputs = tokenizer([calib_data], return_tensors='pt').to(model.device)   
        print(inputs)
        calib_dataset.append([inputs.data['input_ids'], inputs.data['attention_mask']])     
    return calib_dataset

dataset_calib = get_calib_dataset(tokenizer, calib_list)  # Obtain calibration data.

# Quantization configuration. Modify it based on your requirements.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import quantization configuration APIs.
# Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance.
quant_config = QuantConfig(
    a_bit=8, 
    w_bit=8,       
    disable_names=['transformer.encoder.layers.0.self_attention.query_key_value','transformer.encoder.layers.0.self_attention.dense', 'transformer.encoder.layers.0.mlp.dense_h_to_4h'], 
    dev_id=model.device.index, 
    dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and cancel the setting of the dev_id=model.device.index parameter.
    act_method=3,
    pr=0.5, 
    mm_tensor=False
  )  
#Use the Calibrator API to input the loaded original model, quantization configuration, and calibration data, and define calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')  
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=[ 'numpy', 'safe_tensor']) # Use save() to save the model quantization parameters. Change the path as required.
print('Save quant weight success!')
```

The following is an example of the code imported in the W8A16 or W4A16 per_channel quantization scenario. For details about the code imported in the MinMax, HQQ, GPTQ, AWQ, and w4a16 per-group quantization scenarios, see the W8A16 or W4A16 quantization scenario.
```
# Import related dependencies.
import torch
import torch_npu   # Skip this step if quantization is performed on the CPU.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True) 
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
    ).npu() # If multi-device quantization is performed on the NPU, you need to configure the environment based on the prerequisites and set device_map to auto. When creating a model, remove .npu(). If quantization is performed on the CPU, you need to set torch_dtype=torch.float32 and remove .npu() when creating a model.
# Prepare the calibration data. Modify the data based on your requirements. In W8A16 Label-Free mode, skip this step.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "How can I learn Python?",
              "Please help me write a report on the optimization of foundation model inference:",
              "Top tourist attractions in China"]
#Function definition for obtaining calibration data
def get_calib_dataset(tokenizer, calib_list):
    calib_dataset = []
    for calib_data in calib_list:
        inputs = tokenizer([calib_data], return_tensors='pt').to(model.device)
        print(inputs)
        calib_dataset.append([inputs.data['input_ids'], inputs.data['attention_mask']])
    return calib_dataset

dataset_calib = get_calib_dataset(tokenizer, calib_list)  # Obtain calibration data.

# Quantization configuration. Modify it based on your requirements.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import quantization configuration APIs.
# Uses the QuantConfig API to configure quantization parameters and returns a quantization configuration instance.
quant_config = QuantConfig(
    In the w_bit=8, # W4A16 scenario, set w_bit to 4. In the per_group scenario of W4A16, set this parameter by referring to the parameter settings in the per_group scenario of W4A16.
    a_bit=16,         
    disable_names=[], 
    dev_id=model.device.index, 
    dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and delete the dev_id=model.device.index parameter.
    w_sym=False, 
    mm_tensor=False
  )  
#Uses the Calibrator API to input the loaded original model, quantization configuration, and calibration data, and defines calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')  
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=[ 'numpy', 'safe_tensor']) # Use save() to save the model quantization parameters. Change the path as required.
print('Save quant weight success!')
```

4. Starts the model quantization task and obtains the model quantization parameters from the specified output directory. For details about the quantized weight file, see the post-quantization weight file. If you want to use MindIE for subsequent inference and deployment, save the file in the safetensors format. For details, see the section about models that have been adapted to quantization in https://www.hiascend.com/software/mindie/modellist.
```
python3 quant.py
```
After the quantization task is complete, the model accuracy may decrease. You can optimize the configuration by referring to the accuracy retention policies to reduce accuracy loss.
### Sample Code in Quantization and Sparse Quantization Scenarios
For details about other scenarios, see [here](quantization_and_sparse_quantization_scenario_import_code_examples.md).
### Quantized Weight File
- npy format
When [save_type](../../python_api_v0/foundation_model_compression_apis/foundation_model_quantization_apis/pytorch_save%28%29.md) is set to ['numpy'] or is not set, the quantized weights are saved as an .npy file. The .npy file is stored in dictionary format, where the key is the name of each Linear layer, for example, transformer.encoder.layers.0.self_attention.query_key_value of the ChatGLM2-6B model, and the value is the Linear weight of the query_key_value at layer 0.
> Note: The w4a8_dynamic quantization type does not support the saving in the ['numpy'] format. Therefore, when save_type is set to ['numpy'], an error message will be displayed. When save_type is set to ['numpy', 'safe_tensor'], the data in `safe_tensor` format is saved. For the data in `numpy` format, the saving is skipped and an error message is displayed in the log.
```
├── anti_fp_norm.npy # This file is generated when the outlier suppression function is enabled for the LLaMA model. For details, see Using the Outlier Suppression Function. The antioutlier algorithm generates the norm layer weight file in the floating-point weights, which is used to adapt the input and post-norm weights of the quantization layer.
├── deq_scale.npy      #Weight file of quantization parameters for W8A8 quantization and sparse quantization. The data type of tensor is int64. **deq_scale** has converted its data type based on the quantization operator so that it can adapt to the operator directly. When the BF16 model is quantized, the data type is not converted to int64 but float32.
├── input_offset.npy   #Activation quantization offset weight file for W8A8 quantization and sparse quantization. The data type of tensor is float32.
├── input_scale.npy    #Weight file of the activation quantization scaling factor for W8A8 quantization and sparse quantization. The data type of tensor is float32.
├── kv_cache_offset.npy    #File of **kv cache** quantization parameters and activation quantization offset weight file for KV linear. The data type of tensor is float32.
├── kv_cache_scale.npy   #File of **kv cache** quantization parameters and activation quantization scaling factor weight file of KV linear. The data type of tensor is float32.
├── quant_bias.npy     #Weight file of quantization parameters for W8A8 quantization and sparse quantization. The data type of tensor is int32. The bias value of the linear layer of the original floating-point model has been considered by **quant_bias**.
├── quant_weight.npy   # Quantization weight file. The data type of tensor is int8.
Requantization parameter file for ├── weight_offset.npy #w8a16 and w4a16 weights. The tensor data type is float32.
Requantization parameter file for ├── weight_scale.npy #w8a16 and w4a16 weights. The tensor data type is float32.
```
The following is an example of reading the preceding files during inference deployment: quant_param_dict = np.load("xxx.npy", allow_pickle=True).item().

- safetensors format
When [save_type](../../python_api_v0/foundation_model_compression_apis/foundation_model_quantization_apis/pytorch_save%28%29.md) is set to ['safe_tensor'], the quantized weights are saved as a .safetensors file and a .json description file.
**Note**: If the value of [part_file_size](../../python_api_v0/foundation_model_compression_apis/foundation_model_quantization_apis/pytorch_save%28%29.md) is greater than 0, the PyTorch framework supports the function of saving model shards. The msModelSlim tool collects statistics on the size of the traversed weight file. If the size of the weight file is greater than the value of part_file_size, the tool collects statistics on the weight as a part and then performs statistics collection again. After the statistics collection is complete, the weight segments are saved and the weight index file (xxx.safetensors.index.json) is generated. The names of the weights and indexes can be the same as those of the weights of the open source model, for example, xxx-0000x-of-0000x.safetensors. When the number of parts is greater than 99999, the names of the weights and indexes are named xxx-x-of-x.safetensors.

    - The content in safetensors is stored in a dictionary, including quantization weights and floating-point weights that are not modified during quantization. The key value of quantization weights is the linear name of each layer plus the corresponding weight name. For example, **module.weight** and **module.bias** correspond to **anti_fp_norm.npy**, **weight** corresponds to **quant_weight.npy**, and **quant_bias** corresponds to **quant_bias.npy**. For the ChatGLM2-6B, **transformer.encoder.layers.0.self_attention.query_key_value.deq_scale** corresponds to **transformer.encoder.layers.0.self_attention.query_key_value** in **deq_scale.npy** of weights in npy format.
```
# Part of the weight file generated by sparse quantization of the Llama model
{
  "model.embed_tokens.weight": tensor([...]),
  "model.layers.0.self_attn.q_proj.weight": tensor([...]),
  "model.layers.0.self_attn.q_proj.input_scale": tensor([...]),
  "model.layers.0.self_attn.q_proj.input_offset": tensor([...]),
  "model.layers.0.self_attn.q_proj.quant_bias": tensor([...]),
  "model.layers.0.self_attn.q_proj.deq_scale": tensor([...]),
  "model.layers.0.self_attn.k_proj.weight": tensor([...]),
 ...
}
```
> Note: When the w4a8_dynamic quantization type is used, the keys weight_scale_second and weight_offset_second and their corresponding tensor values are generated for the safe_tensor.
    
- The overall type of the quantized weights stored in the JSON description file is model_quant_type, whether to enable kvcache quantization is kv_cache_type, and the type of each weight is as follows: FLOAT (from the original floating-point weights), W8A8 (from W8A8 quantization), W8A8S (from sparse quantization), W8A8SC (from compression), NF4 (from NF4 quantization), and W4A4_FLATQUANT_DYNAMIC (from W4A4 Flatquant quantization).
```
# Part of the JSON description file generated by sparse quantization of the LLaMA model
{
  The overall quantization type of "model_quant_type": "W8A8S", # is sparse quantization.
  "model.embed_tokens.weight": "FLOAT", # is the embed_tokens weight from the original floating-point model.
  quant_weight of the 0th layer self_attn.q_proj added in "model.layers.0.self_attn.q_proj.weight": "W8A8S", # quantization.
  input_scale of the 0th layer self_attn.q_proj added in "model.layers.0.self_attn.q_proj.input_scale": "W8A8S", # quantization.
  input_offset of the 0th layer self_attn.q_proj added in "model.layers.0.self_attn.q_proj.input_offset": "W8A8S", # quantization.
  quant_bias of the 0th layer self_attn.q_proj added in "model.layers.0.self_attn.q_proj.quant_bias": "W8A8S", # quantization.
  deq_scale of the 0th layer self_attn.q_proj added in "model.layers.0.self_attn.q_proj.deq_scale": "W8A8S", # quantization.
  Quantization weight of self_attn.k_proj at layer 0 added for "model.layers.0.self_attn.k_proj.weight": "W8A8S", # quantization
 ...
}
```
> Note: When the w4a8_dynamic quantization type is used, the keys model_quant_type_second and kv_cache_type_second and the corresponding quantization type W4A8_DYNAMIC are generated in the JSON description file.

- ascendV1 format
<br>When [save_type](../../python_api_v0/foundation_model_compression_apis/foundation_model_quantization_apis/pytorch_save%28%29.md)['ascendV1'], the quantized weights are saved as a .safetensors file and a .json description file. The .safetensors file varies according to the configured format. When the format is set to ['ascendV1'] and abnormal value suppression is enabled, *norm.module.bias/weight is not exported. When the format is set to ['safe_tensor'], *norm.module.bias/weight is exported. The name of the JSON description file is changed from quant_model_description_{quant_type}.json to quant_model_description.json, and the version parameter is added.

> Note: When the w4a16 quantization type is used, the weights are packed by default.

```
# Part of the JSON description file generated by sparse quantization of the Llama model
{
  "version": "1.0.0", # Indicates the version of the existing weight format.
  The overall quantization type of "model_quant_type": "W8A8S", # is sparse quantization.
  "kv_cache_type": "C8", # Quantization of KVCache
  "fa_quant_type": "FAQuant", # FA3 quantization type. For other models, the FA3 quantization type is FAQuant. However, for DeepSeek, the FA3 quantization type is FAKQuank.
  "group_size": "256", # Number of groups for per-group quantization
  "kv_quant_type": "C8", # Quantization type of KV
  "reduce_quant_type": "per_channel", # Communication quantization type
  "model.embed_tokens.weight": "FLOAT", # Embed_tokens weight from the original FP32 model
  "model.layers.0.self_attn.q_proj.weight": "W8A8S", # Quantization weight of the new layer 0 self_attn.q_proj
  "model.layers.0.self_attn.q_proj.input_scale": "W8A8S", # Input scale of the new layer 0 self_attn.q_proj
  "model.layers.0.self_attn.q_proj.input_offset": "W8A8S", # Input offset of the new layer 0 self_attn.q_proj
  "model.layers.0.self_attn.q_proj.quant_bias": "W8A8S", # Quantization bias of the new layer 0 self_attn.q_proj
  "model.layers.0.self_attn.q_proj.deq_scale": "W8A8S", # Dequantization scale of the new layer 0 self_attn.q_proj
  "model.layers.0.self_attn.k_proj.weight": "W8A8S", # Quantization weight of the new layer 0 self_attn.k_proj
 ...
}
```

### Accuracy Retention Policies

After quantization weights are generated, the fake-quantization model can be used for inference to check whether the fake-quantization precision is normal. Fake-quantization refers to the process of using torch to complete the quantization model operation logic through floating-point operations. The data in the operation process is different from the actual quantized data only in terms of operator accuracy. In addition, the accuracy error introduced during the access to the inference framework can be avoided. If the fake-quantization precision does not meet the expectation, the actual quantization result cannot meet the expectation. After the Calibrator.run() method is called, the model passed to the Calibrator during construction is replaced with the fake-quantized model, which can be directly called for forward inference to test the dialog effect. If the fake-quantization result is not ideal, you can use the [Accuracy Analysis Method](#Accuracy-Analysis-Method) to locate the problem and then optimize the model by referring to the following methods. Generally, W8A16 quantization is easier to optimize than W8A8 quantization and sparse quantization.

#### Accuracy Analysis Method
(1) Upload the .safetensors file and .json description file to the FakeQuantizeCalibrator (../../python_api_v0/foundation_model_compression_apis/foundation_model_quantization_apis/FakeQuantizeCalibrator.md). The model passed to the FakeQuantizeCalibrator during construction is replaced with the fake-quantized model, which can be directly called for forward inference to test the dialog effect. In addition, the accuracy test API can be called to test the accuracy of the quantized model weights.

- Note: The W8A8 (per_channel) and W8A16 per-channel (MinMax, GPTQ, and HQQ) scenarios are supported.

(2) Call the [Calibrator.run()](../../ python_api_v0/foundation_model_compression_apis/foundation_model_quantization_apis/pytorch_run%28%29.md) method. The model passed to the Calibrator during construction is replaced with the fake-quantized model, which can be directly called for forward inference to test the dialog effect.

#### The dataset accuracy drops severely, and the dialog contains garbled characters or nonsense.

1. In the label-free calibration scenario, check whether the floating-point model can be properly inferred using the torch NPU. Quantization calibration depends on the inference of the floating-point model. If the floating-point model inference is abnormal, the data distribution information obtained during quantization calibration is incorrect, and the calibration result is incorrect.

2. Increase the number of rollback layers. Some linear layers in some models have a significant impact on the accuracy. For example, for the ChatGLM2-6B model, the layers.0.mlp.dense_4h_to_h layer is used for W8A8 quantization. According to the tuning experience and related paper data, the decoder layers at the front and back of the model and the mlp down layers of each decoder layer have a great impact on the accuracy. Therefore, you can preferentially roll back these layers. If the rollback effect is not ideal, you can try a more radical rollback policy. For example, you can roll back 1/4 or 1/2 of the Linear layers until the model is completely rolled back to the floating-point model, and the model accuracy is also completely rolled back to the accuracy of the floating-point model. The more the rollback, the higher the accuracy, and the worse the performance.

3. Use the mixed quantization function. In some scenarios, if the accuracy requirements for some layers are not high and the performance needs to be improved, you can use mixed quantization to quantize some sensitive Linear layers in the model, such as the down layer in the Qwen model, to a higher-precision data type, such as w8a16 or w8a8_dynamic, instead of rolling them back to floating-point. This can help maintain the overall INT8 performance as much as possible and reduce the risk of garbled characters or nonsense in conversations.

#### The accuracy of the dataset is partially reduced, but the conversation is normal.

1. Adjust the quantization parameters. For example, adjust the activation method for W8A8 quantization, or change the w_method for W8A16 quantization. The default value of act_method is 1. The value can be 1, 2, or 3. 1: min-max quantization. 2: histogram quantization. 3: automatic hybrid quantization of min-max and histogram. 3 is recommended in LLM scenarios. (In sparse quantization, only methods 1 and 2 are supported.)

2. In sparse quantization, you can adjust the fraction, which is used to limit the protection range of outliers. You are advised to increase the value of this parameter to improve the accuracy. The recommended value range is from 0.01 to 0.1. In the low-bit scenario, in addition to the preceding parameter fine-tuning, you can also use sigma to adjust sigma_factor, which is also used to limit the protection range of outliers. You are advised to decrease the value of this parameter to improve the accuracy. The recommended value range is from 3.0 to 4.0.

3. Use the outlier suppression algorithm and set do_smooth to True. For W8A8 quantization, set anti_method to m1 or m2. For W8A16 quantization, set anti_method to m3. This suppresses outliers during quantization to improve the accuracy of the quantized model. In the low-bit scenario, you only need to enable this function and do not need to set the method type.

4. Adjust the calibration data. Generally, the number of calibration data records is 20 to 40. When selecting the calibration data, consider the specific inference scenario during model deployment. For example, for a Chinese model, Chinese input needs to be used as the calibration dataset; for an English model, English input needs to be used; for a code generation model, code generation tasks need to be used; for a model that supports both Chinese and English, a mixed calibration dataset of Chinese and English needs to be used. Generally, the accuracy can be improved by increasing the data volume. However, after a certain amount of data is reached, the impact of increasing the data volume on the accuracy is limited. In some scenarios, reducing the data volume can improve the accuracy. (For example, in long data scenarios)<br>
    To obtain the hybrid calibration dataset, you can use the CalibrationData module. For details, see "Usage of the Hybrid Calibration Dataset" in foundation_model_quantization_and_calibration.md.

5. You can add a rollback layer and use the disable_level function to automatically roll back the Linear layer that has a great impact on the accuracy based on certain criteria. Alternatively, you can manually set the rollback layer using disable_name based on experience.

6. Use the hybrid quantization function. In some scenarios, if only a few key layers need to retain higher accuracy, you can first perform hybrid quantization only on these layers, and then observe the metrics and dialog quality. If the accuracy is not high enough, you can further expand the scope to more layers. If the performance loss is too large, you can narrow down the scope to a more simplified set of key layers.

## Sparse Quantization and Weight Compression

### Overview
To compress a foundation model, perform sparsification, quantization, and weight compression.

### Preparations

The sparsity and quantization tools can be used in the following products:

Atlas inference products.

Atlas training series products

Atlas A2 training products/Atlas 800I A2 inference products/A200I A2 Box heterogeneous components.

The weight compression tool can be used only on Atlas inference products.

Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (../../getting_started/install_guide.md).

Install the following dependencies before using the sparsification and quantization tools.

If the following commands are executed by a non-root user, add --user to the end of each command, for example, pip3 install onnx --user.
```
pip3 install numpy==1.25.2
pip3 install transformers       # The version must be 4.29.1 or later. For the LLaMA model, the 4.29.1 version must be installed.
pip3 install torch==2.1.0        # Install PyTorch 2.1.0.
pip3 install accelerate==0.21.0 # If you need to quantize the model in NPU multi-card parallel mode, the version must be 0.28.0 or later.
pip3 install tqdm==4.66.1 
pip3 install tensorboard      # The version must be 2.11.2 or later.
pip3 install typepy           # The version must be 1.3.1 or later.
pip3 install sacrebleu        # The version must be 2.3.1 or later.
pip3 install datasets         # The version must be 2.13.1 or later.
pip3 install sqlitedict       # The version must be 2.1.0 or later.
pip3 install omegaconf        # The version must be 2.3.0 or later.
pip3 install pycountry        # The version must be 22.3.5 or later.
pip3 install rouge_score      # The version must be 0.1.2 or later.
pip3 install peft             # The version must be 0.5.0 or later.
```
(Optional) If you need to use the NPU multi-card parallel mode to quantize the model in the large model quantization tool, disable the virtual memory in the NPU device and manually configure the device sequence environment where quantization will be performed.
```
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False # Disable the virtual memory of the NPU.
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 # Configure the device sequence environment where quantization will be performed.
```

Description

Only the Atlas training products, Atlas A2 training products, Atlas 800I A2 inference products, and A200I A2 Box heterogeneous components support this function.

### Function Description

### Pytorch
Currently, the large models listed in Table 1 can be quantized (including but not limited to).

Table 1 Verified models 

| Model | Framework|  
|----------|-------|
| ChatGLM2-6B | PyTorch |  
| LLaMA2-7B | PyTorch |  
| LLaMA-13B | PyTorch |

### Key steps for sparsification and quantization

Figure 1 Process of calling the sparse quantization APIs

! [Process of calling the sparse quantization APIs](./figures/[pytorch]sparse_quantization_api_calling.png)

Prepare the original model and calibration data.

Use QuantConfig to generate sparse quantization configurations.

Call the Calibrator API to build the sparse and quantization calibration object based on the original model, sparse quantization configurations, and calibration data.

Call the run() method of the generated sparse and quantization calibration object to perform sparse and quantization on the original model.

Call the save() API of the generated sparse and quantization calibration object to save the quantized model, including the weights and parameters related to the model. The model weight file quant_weight.npy will be used for weight compression.

Key steps for weight compression

Figure 2 Quantization API call sequence

! [Weight compression API call sequence](./figures/[pytorch]weight_compression_api_calling.png)

Use CompressConfig to generate the weight compression configuration.

Prepare the model weight file quant_weight.npy that has been sparsified and quantized.

Call the Compressor API to construct a weight compression object based on the model weight file and compression configuration.

Call the run() method of the weight compression object to compress the model weights.

Call the export() method of the weight compression object to save the compression result for subsequent model inference and deployment.

Description

When the weight compression tool loads the input weight file, deserialization attacks may occur. The weight compression tool displays a message on the GUI to warn such risks. Only after the user confirms that the loaded weight file has no risks, the tool starts to operate on the file.

### Sparse Quantization Steps (ChatGLM2-6B)

You need to prepare the model, weight file, and calibration data. In this example, the ChatGLM2-6B model is used. Click the link to download the weight file and upload it to a folder on the server, for example, the chatglm2 folder. The following is an example of the directory:
```
├── config.json
├── configuration chatglm.py
├── modeling_chatglm.py
├── pytorch_model-00001-of-00007.bin
├── pytorch_model-00002-of-00007.bin
├── pytorch_model-00003-of-00007.bin
├── pytorch_model-00004-of-00007.bin
├── pytorch_model-00005-of-00007.bin
├── pytorch_model-00006-of-00007.bin
├── pytorch_model-00007-of-00007.bin
├── pytorch_model.bin.index.json
├── quantization.py
├── README.md
├── tokenization_chatglm.py
├── tokenizer.model
├── tokenizer_config.json
```
Description

It is recommended that the large model quantization tool be used when the downstream task evaluation process of the large model is streamlined. You can debug the source code and then perform the following quantization configuration.

Before quantizing the ChatGLM2-6B model, install the required dependencies. If a message is displayed indicating that a dependency is missing during the running of the quantization tool, install it as prompted.
```
pip3 install protobuf==4.24.1
pip3 install sentencepiece==0.1.99
pip3 install sympy==1.11.1
```
Create a sparse quantization script **sparse_quant.py**, and edit the script.

The following is an example of importing code in the sparse quantization scenario. For details about the code example imported in the sparse quantization scenario of the low-bit algorithm, see [Sparse Quantization Scenario of the Low-bit Algorithm](quantization_and_sparse_quantization_scenario_import_code_examples.md). Modify the code based on the actual situation.

```python
# Importing related dependencies
import torch
import torch_npu   # Skip this step if quantization is performed on the CPU.
import torch.utils.data
from transformers import AutoTokenizer, AutoModel
# for local path
tokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', 
    local_files_only=True
) 
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2',
    torch_dtype=torch.float16, 
    local_files_only=True
  ).npu() # If multi-device quantization needs to be performed on the NPU, you need to configure the parameters by referring to the prerequisites and set the following parameters: device_map='auto' and torch_dtype to the default data type of the current model. When performing quantization on the NPU, you need to move the model to the NPU for single-device calibration (model = model.npu()). This parameter is not required for multi-device calibration.
# Prepare calibration data. Modify the data based on the actual situation.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "How can I learn Python?",
              "Please help me write a report on the optimization of foundation model inference.",
              "Top tourist attractions in China"]
#Function definition for obtaining calibration data.
def get_calib_dataset(tokenizer, calib_list):
    calib_dataset = []
    for calib_data in calib_list:
        inputs = tokenizer([calib_data], return_tensors='pt').to(model.device) 
        print(inputs)
        calib_dataset.append([inputs.data['input_ids'], inputs.data['attention_mask']])
    return calib_dataset
dataset_calib = get_calib_dataset(tokenizer, calib_list)  # Obtain calibration data.

# Sparse quantization configuration. Modify it based on the actual situation.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import sparse quantization configuration APIs.
# Use the QuantConfig API to configure sparse quantization parameters and return the configuration instance.
quant_config = QuantConfig(
    w_bit=4, 
    disable_names=['transformer.encoder.layers.0.self_attention.query_key_value','transformer.encoder.layers.0.self_attention.dense', 'transformer.encoder.layers.0.mlp.dense_h_to_4h'], 
    act_method=3,
    dev_type='npu', # When quantization is performed on the CPU, set dev_type to 'cpu' and cancel the setting of dev_id=model.device.index.
    dev_id=model.device.index,
    pr=2.0, 
    fraction=0.011, 
    nonuniform=False, 
    mm_tensor=False, 
    co_sparse=True
 )  
#Use the Calibrator API to input the loaded original model, sparse quantization configuration, and calibration dataset, and define the calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight') # Use save() to save the model quantization parameters. Change the path as required.
print('Save quant weight success!')
```

Description

Deserialization risks exist during quantization parameter storage. To mitigate such risks, in the storage process, the permission on the saved quantization result folder has been set to **750**, the permission on the quantization weight file has been set to **400**, and the permission on the quantization weight description file has been set to **600**.

Starts the model quantization task and obtains the model quantization parameters from the specified output directory.
```
python3 sparse_quant.py
```
Description

The generated model weight file quant_weight.npy will be used in step 2 of the compression procedure (using ChatGLM2-6B as an example).

### Compression Steps (ChatGLM2-6B)

Compile a compression function.

The development environment has been configured by referring to the prerequisites.

For details about how to build the **quantization and compression scenario**, see the section "Installation on Atlas 300I Duo Series Products" in the installation guide (see../../getting_started/install_guide.md#).

After the compilation is complete, a **build** directory is generated in the current path. Run the following command to view the compilation result **compress_executor**.
```
cd build
```
After the ChatGLM2-6B model is quantized and sparsified, the sparsified and quantized parameters of the model are obtained in the specified output directory chatglm2. The following is an example of the directory:
```
├── deq_scale.npy
├── input_offset.npy
├── input_scale.npy
├── quant_bias.npy
├── quant_weight.npy
```
Description

The weight compression tool only needs to compress the weight file quant_weight.npy generated in step 4.

Create a compression script **compress.py**, edit the script, import the following sample code, and modify it as required.

```python
# Importing related dependencies
import sys
import os
import numpy as np
# Importing the weight compression API.
from msmodelslim.pytorch.weight_compression import CompressConfig, Compressor
def make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, mode=0o750, exist_ok=True)
    return path

# Prepare the weight file to be compressed and related compression configurations. Modify the configurations as required.
weight_path = "./chatglm2/quant_weight.npy"       # Path of the weight file to be compressed
save_path = "./compress"                          # Path for saving the compressed weight file
index_root = make_dir(os.path.join(save_path, 'index'))
weight_root = make_dir(os.path.join(save_path, 'weight'))
info_root = make_dir(os.path.join(save_path, 'info'))

# Use the CompressConfig API to configure compression parameters and return the configuration instance.
compress_config = CompressConfig(do_pseudo_sparse=False, sparse_ratio=1, is_debug=True, record_detail_root=save_path, multiprocess_num=8)

#Use the Compressor API to input the loaded compression configuration and the weight file to be compressed.
compressor = Compressor(compress_config, weight_path)
compress_weight, compress_index, compress_info = compressor.run()

#Use the export() API to save the compressed result file.
compressor.export(compress_weight, weight_root)
compressor.export(compress_index, index_root)
compressor.export(compress_info, info_root, dtype=np.int64)
```

Run the compression script and obtain the compressed weight file from the specified output directory for subsequent inference deployment tasks. For details, see the models that have been adapted to quantization in the section "Models Supported by MindIE" (https://www.hiascend.com/document/detail/zh/mindie/10RC3/whatismindie/mindie_what_0003.html).
```
python3 compress.py
```
### MindSpore

### Prerequisites

The sparsity and quantization tools can be used in the following products:

Atlas inference products.

Atlas training series products

Atlas A2 training products/Atlas 800I A2 inference products/A200I A2 Box heterogeneous components.

The weight compression tool can be used only on Atlas inference products.

You have configured the development environment by referring to the installation guide. For details, see../../getting_started/install_guide.md.

Install the following dependencies before using the sparsification and quantization tools.

If you run the following commands as a non-root user, add --user to the end of each command, for example, pip3 install onnx --user.
```
pip3 install numpy==1.25.2
pip3 install tqdm==4.66.1 
pip3 install typepy           # The version must be 1.3.1 or later.
pip3 install sacrebleu        # The version must be 2.3.1 or later.
pip3 install datasets         # The version must be 2.13.1 or later.
pip3 install sqlitedict       # The version must be 2.1.0 or later.
pip3 install omegaconf        # The version must be 2.3.0 or later.
pip3 install pycountry        # The version must be 22.3.5 or later.
pip3 install rouge_score      # The version must be 0.1.2 or later.
pip3 install peft             # The version must be 0.5.0 or later.
```
### Implementation Process
To compress a foundation model, perform sparsification, quantization, and weight compression.

Key steps for sparsification and quantization

Figure 3 Process of calling the sparsity and quantization APIs

![Sparse quantization API call sequence](./figures/[pytorch]sparse_quantization_api_calling.png)

Prepare the original model and calibration data.

Use QuantConfig to generate sparse quantization configurations.

Call the Calibrator API to build the sparse and quantization calibration object based on the original model, sparse quantization configurations, and calibration data.

Call the run() method of the generated sparse and quantization calibration object to perform sparse and quantization on the original model.

Call the save() API of the generated sparse and quantization calibration object to save the quantized model, including the weights and parameters related to model sparsity and quantization. The model weight file .ckpt will be used for weight compression.

Key steps for weight compression

Figure 4 Quantization API call sequence

![Weight compression API call sequence](./figures/[pytorch]weight_compression_api_calling.png)

Use CompressConfig to generate weight compression configurations.

Prepare the .ckpt file obtained after sparsity and quantization.

Call the Compressor API to build the weight compression object based on the model weight file and compression configurations.

Call the run() method of the weight compression object to compress the model weights.

Call the export() method of the weight compression object to save the compression result for subsequent model inference and deployment.

Description

When the weight compression tool loads the input weight file, deserialization attacks may occur. The weight compression tool displays a message on the GUI to warn such risks. Only after the user confirms that the loaded weight file has no risks, the tool starts to operate on the file.

### Sparse Quantization Procedure

Description

This example describes how to perform sparse quantization on a foundation model based on the MindSpore framework.

You need to prepare the model, weight file, and calibration data. The weight format is .ckpt.

Description

It is recommended that the foundation model quantization tool be used when the downstream task evaluation process of the foundation model is streamlined. You can debug the source code and then perform the following quantization configurations.

Create a sparse quantization script **sparse_quant.py**, and edit the script.

The sample code for importing the sparse quantization scenario is as follows:

```python
# Importing related dependencies
import mindspore as ms
model, tokenizer = load_model_and_tokenizer() # Load MindSpore components based on the actual application scenario.

# Prepare the calibration data. Modify the data based on the actual situation.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "How can I learn Python?"]
              "Please help me write a C&Q report on foundation model inference optimization. ",
              "Top tourist attractions in China"]

#Definition of the function for obtaining calibration data
def get_calib_dataset(tokenizer, calib_list):
    calib_dataset = []
    for calib_data in calib_list:
        inputs = tokenizer(calib_data, return_tensors='np', padding=True) 
        calib_dataset.append([inputs.data['input_ids']])
    return calib_dataset
dataset_calib = get_calib_dataset(tokenizer, calib_list)  # Obtain calibration data.

# Sparse quantization configuration. Modify it based on the actual situation.
from msmodelslim.mindspore.llm_ptq import Calibrator, QuantConfig # Import the sparse quantization configuration.
# Use the QuantConfig API to configure sparse quantization parameters and return the configuration instance.
quant_config = QuantConfig(
    disable_names=[], # Configure the rollback layers as required.
    fraction=0.03, # Set the fraction parameter as required.
)

#Use the Calibrator API to input the loaded original model, sparse quantization configuration, and calibration data, and define calibration.
calibrator = Calibrator(
    cfg=quant_config,
    model=model,
    model_ckpt="./model.ckpt",
    calib_data=dataset_calib
)
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight.ckpt') # Use save() to save the model quantization parameters. Change the path as required.
print('Save quant weight success!')
```

Description

Deserialization risks exist during quantization parameter storage. To mitigate such risks, in the storage process, the permission on the saved quantization result folder has been set to **750**, the permission on the quantization weight file has been set to **400**, and the permission on the quantization weight description file has been set to **600**.

Start the model sparse quantization task and obtain the model quantization parameters from the specified output directory for subsequent inference and deployment tasks.
```
python3 sparse_quant.py
```
### Compression Procedure

Compile a compression function.

You have configured the development environment by referring to the prerequisites.

For details about how to compile the **sparse quantization and compression scenario**, see "Installation on Atlas 300I Duo Series Products" in the installation guide (see../../getting_started/install_guide.md#).

After the compilation is complete, a **build** directory is generated in the current path. Run the following command to view the compilation result **compress_executor**.
```
cd build
```
After the specified model is sparsified and quantized, a CKPT file is generated in the specified weight saving path (./quant_weight.ckpt), and the weights to be compressed are compressed.

```python
import re
import mindspore as ms
import numpy as np

from ascend_utils.common.security import SafeWriteUmask # Import the library file of the corresponding framework based on the actual situation.

linear_weight_pattern = r"^(?=.{1,100}$)model\.layers\.\d+\.(attention[^_]|feed_forward|augs_attn\d+).*\.weight$" # Filter the weight key values based on the actual situation.
reg = re.compile(linear_weight_pattern)
sparse_ckpt = ms.load_checkpoint(f"./quant_weight.ckpt") #./quant_weight.ckpt is the path for saving the sparse quantization result.
compressed_weight_dict = {}
for k, v in sparse_ckpt.items():
   if reg.search(k):
        if k in disable_names:
            continue
        compressed_weight_dict[k] = v.numpy() 
with SafeWriteUmask():
    np.save(f"quant_weight.npy", compressed_weight_dict)
```

Description

The weight compression tool only needs to compress the weight file CKPT.

Create a compression script **compress.py**, edit the script, import the following sample code, and modify it as required.

```python
# Importing related dependencies
import sys
import os
import numpy as np
# Importing the weight compression API
from msmodelslim.pytorch.weight_compression import CompressConfig, Compressor
def make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, mode=0o750, exist_ok=True)
    return path

# Prepare the weight file to be compressed and related compression configurations. Modify the configurations as required.
weight_path = "./quant_weight.npy" # Path of the weight file to be compressed
save_path = "./compress"                          # Path for saving the compressed weight file
index_root = make_dir(os.path.join(save_path, 'index'))
weight_root = make_dir(os.path.join(save_path, 'weight'))
info_root = make_dir(os.path.join(save_path, 'info'))

# Use the CompressConfig API to configure compression parameters and return the configuration instance.
compress_config = CompressConfig(do_pseudo_sparse=False, sparse_ratio=1, is_debug=True, record_detail_root=save_path, multiprocess_num=8)

#Use the Compressor API to input the loaded compression configuration and the weight file to be compressed.
compressor = Compressor(compress_config, weight_path)
compress_weight, compress_index, compress_info = compressor.run()

#Use the export() API to save the compressed result file.
compressor.export(compress_weight, weight_root)
compressor.export(compress_index, index_root)
compressor.export(compress_info, info_root, dtype=np.int64)
```

Run the compression script to obtain the compressed weight file from the specified output directory for subsequent inference deployment tasks.
```
python3 compress.py
```
Description

You need to integrate the compressed weight files (compress_weight, compress_index, and compress_info) into the CKPT file, which can then be used for subsequent inference and deployment tasks.

## Long-sequence compression

### Introduction to Alibi Encoding

Alibi encoding is a positional encoding method that is used in conjunction with RazorAttention. It identifies which attention heads are more sensitive to positional information, and determines which heads can be compressed. Instead of directly adding explicit positional encodings to the network, Alibi encoding models positional information by applying an offset proportional to the distance to the query-key attention scores.

The KV cache management needs to consider four dimensions: batch, seq_len, num_heads, and head_size. The seq_len dimension is usually the focus of compression, because the memory usage of the KV cache increases rapidly as the sequence length increases. Traditional compression methods may ignore the differences between different attention heads. However, the RazorAttention acceleration technology provides a finer-grained memory compression method, which is optimized for models using Alibi encoding. This allows for more effective identification of which attention heads are more sensitive to positional information, and the compression strategy can be adjusted accordingly. The RazorAttention acceleration technology supports full acceleration and incremental acceleration.

Full acceleration: The compressed KV cache can be directly used for model inference, achieving full acceleration.

Incremental acceleration: Only the KV cache corresponding to the new token can be updated and compressed.

Currently, long-sequence compression is supported for the foundation models with Alibi encoding listed in Table 1.

The following models have been verified:

|Model|Framework|
|----|-----|
|baichuan2-13b|PyTorch|

### Preparations
Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (../../getting_started/install_guide.md).
Run the following commands to install the dependencies.
If you run the following commands as a non-root user, add --user to the end of each command, for example, pip3 install numpy==1.26.4 --user.
```
pip3 install numpy==1.26.4
pip3 install transformers==4.43.1 
pip3 install torch==2.1.0 # Install the CPU version of PyTorch 2.1.0 (not depending on torch_npu).
```
### Function Description

Figure 1 Compression API call sequence
! [Alibi compression API call sequence](./figures/[pytorch]alibi_compress_api_calling.png)

The key steps are as follows:

Prepare the original model.
Call the RACompressConfig API to generate the compression configuration and create the compression script run.py of the model.

Run the compression algorithm RACompressor to start the long sequence compression task and compress the long sequence.

Call the get_alibi_windows API to export the compression window and obtain the .pt file from the specified path. For details, see the models that have been adapted to quantization in the [Models Supported by the Acceleration Library](https://www.hiascend.com/document/detail/zh/mindie/20RC1/modellist/mindie_modellist_0001.html) section of MindIE.

### Compression procedure (using baichuan2-13b as an example)

Prepare the original model.

You need to prepare the model and weight files by yourself. This example uses baichuan2-13b as an example. Download the weight file from the website and upload it to the baichuan2-13b folder on the server. The following is an example of the directory:
```
config.json
configuration_baichuan.py
cut_utils.py
generation_config.json
generation_utils.py
handler.py
model-00001-of-00003.safetensors
model-00002-of-00003.safetensors
model-00003-of-00003.safetensors
modeling_baichuan_cut.py
modeling_baichuan.py
model.safetensors.index.json
pytorch_model.bin.index.json
quantizer.py
special_tokens_map.json
tokenization_baichuan.py
tokenizer_config.json
tokenizer.model
```

Create the compression script run.py for the new model, import the following sample code to the run.py file, and execute the script.

```python
from msmodelslim.pytorch.ra_compression import RACompressConfig, RACompressor
from transformers import AutoTokenizer, AutoModelForCausalLM
config = RACompressConfig(theta=0.00001, alpha=100) # Compression class configuration. Modify it based on the actual situation.
input_model_path = "/data1/models/baichuan/baichuan2-13b/float_path/" # Path for storing the model weight file. Change it based on the actual situation.
save_path = "./win.pt" # Path for generating the compression window. Change it based on the actual situation.
tokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path=input_model_path, 
    local_files_only=True
    ) 
model = AutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path=input_model_path, 
    local_files_only=True
    ).float().cpu() # The NPU loading mode is not supported.
ra = RACompressor(model, config) 
ra.get_alibi_windows(save_path)
```
Run the following command to start the long sequence compression task and obtain the .pt file from the baichuan2-13b folder:
python3 run.py
The .pt file can be used for subsequent inference and deployment tasks. For details, see the models that have been adapted to quantization in the section "Models Supported by the Acceleration Library" in https://www.hiascend.com/document/detail/zh/mindie/20RC1/modellist/mindie_modellist_0001.html.

### Introduction to RoPE Encoding Types

Rotary Position Embedding (RoPE) is an efficient positional encoding method with the following features:

Rotary encoding: Position information is encoded into the embedding vector of each token through rotation. This rotation operation ensures that models can capture the relative position information of elements in the sequence, without depending on the absolute position.
Dimension retention: The rotation operation is performed independently in each dimension, helping models capture position information in different feature dimensions.
Computational efficiency: Positional information is encoded through mathematical rotation operations, without requiring additional parameters. This improves computational efficiency.
By combining RoPE with RazorAttention, the dependency of attention heads on positional encoding can be analyzed to determine which heads can be compressed, thereby optimizing the model's storage, transmission, and computational efficiency, and enhancing the model's deployability and practicality in real-world applications.

Using positional information encoded by RoPE: Since RoPE has effectively encoded positional information into each token, the RA algorithm can leverage this to better identify which attention heads are more sensitive to positional information, thus enabling more targeted compression.
Optimizing the compression strategy: By combining RoPE with the RA algorithm, a more refined compression strategy can be implemented for different attention heads while maintaining model performance. For example, for the retrieval head that depends on positional information, the integrity of its KV cache can be maintained, while for the non-retrieval head that does not depend on positional information, compression can be performed.
Currently, long sequence compression is supported for the foundation models using RoPE encoding listed in Table 1 (including but not limited to).

Table 1 Verified models

| Model             | Framework   |
|----------------------|--------|
| Qwen2-72b-instruct   | PyTorch|
| llama3.1-70b         | PyTorch|

### Preparations

You have configured the development environment by referring to the [Installation Guide](../../getting_started/install_guide.md).
Run the following commands to install the dependencies:
If you are not using the root user to install the following commands, add --user to the end of each installation command. For example, pip3 install numpy==1.26.4 --user.

> **Note**: Select the xxx of torch_npu based on the actual situation. For details, see the torch_npu version in the [Installation Guide](../../getting_started/install_guide.md).

```
pip3 install numpy==1.26.4
pip3 install transformers==4.43.1 
pip3 install torch==2.1.0 # Install PyTorch 2.1.0 (CPU version) that depends on torch_npu.
pip3 install torch_npu-2.1.0.xxx.whl
```

### Function Description

Figure 2 Compression API call sequence

! [RoPE compression API call sequence](./figures/[pytorch]rope_compress_api_calling.png)

The key steps are as follows:

Prepare the original model.

Call the RARopeCompressConfig API to generate the compression configuration and create the compression script run.py for the model.

Call the RARopeCompressor to start the long sequence compression task and compress the long sequence.

Call the get_compress_heads API to export the head information to be retained and obtain the .pt file from the specified path.

You can perform compression based on the .pt file.

The compressed file can be used for subsequent inference and deployment. For details, see the models that have been adapted to quantization in the [Acceleration Library Supported Models](https://www.hiascend.com/document/detail/zh/mindie/20RC1/modellist/mindie_modellist_0001.html) section of MindIE.

### Compression procedure (using Qwen2-72b-instruct as an example)

Prepare the original model.

You need to prepare the model and weight files by yourself. This example uses Qwen2-72b-instruct as an example. Download the weight file from the website and upload it to the Qwen2-72b-instruct folder on the server. The following is an example of the directory:
```
config.json
generation_config.json
merges.txt
model-00001-of-00037.safetensors
......
model-00037-of-00037.safetensors
model.safetensors.index.json
tokenizer.json
tokenizer_config.json
vocab.json
```

Create the quantization script run.py for the model, import the following sample code to the run.py file, and run the following command:

```python
import torch
from msmodelslim.pytorch.ra_compression import RARopeCompressConfig, RARopeCompressor
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch_npu
torch.npu.set_compile_mode(jit_compile=False)
config = RARopeCompressConfig(induction_head_ratio=0.14, echo_head_ratio=0.01)
save_path = "./win.pt" 
model_path = "./Qwen2-72B-Instruct/"
 
model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_path,
        torch_dtype=torch.bfloat16, 
        device_map="auto", 
        local_files_only=True
    ).eval()
 
tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_path,
        pad_token='<|extra_0|>',
        eos_token='<|endoftext|>',
        padding_side='left',
        local_files_only=True
    ) 
ra = RARopeCompressor(model, tokenizer, config) 
ra.get_compress_heads(save_path)
```
Start the long-sequence compression task and obtain the .pt file that contains the head information of the KV cache to be retained from the Qwen2-72b-instruct folder.

You can perform compression based on the .pt file.

The compressed file can be used for subsequent inference deployment. For details, see the models that have been adapted to quantization in the [Supported Models](https://www.hiascend.com/document/detail/zh/mindie/20RC1/modellist/mindie_modellist_0001.html) section of MindIE.
```
python3 run.py
```

## Basic Workflow of Weight Compression

### Compiling the Compression Function
- Go to the site-packages package management path in the Python environment. The following uses /usr/local/ as the user's home directory and Python 3.11.10 as an example.
```
cd /usr/local/lib/python3.11/site-packages/msmodelslim/pytorch/weight_compression/compress_graph/
```
- Compile the weight_compression component. `sudo bash build.sh {CANN package installation path}/ascend-toolkit/latest`
- The build folder is generated after the compilation in the previous step. Grant related permissions to the build folder. `chmod -R 550 build`

### Importing the tool
from msmodelslim.pytorch.weight_compression import CompressConfig, Compressor

### Setting the compression tool
The compression function called by the compression tool has fixed most of the configuration parameters. Therefore, you do not need to set many parameters at the tool level.
```python
class CompressConfig:
    """ The configuration for LLM weight compression """
    def __init__(self,
        do_pseudo_sparse=False,  # whether to do pseudo sparse before compression
        sparse_ratio=1,  # percentile of non-zero values after pseudo sparse
        is_debug=False,  # print the compression ratio for each weight if is_debug is True
        compress_disable_layers=[],  # the layers in compress_disable_layers will not be compressed and directly saved in compress_output
        record_detail_root='./',  # the save path for the temporary data
        multiprocess_num=1) -> object:  # multiprocess num

save_path = "./compress"
compress_config = CompressConfig(do_pseudo_sparse=False, sparse_ratio=1, is_debug=True, record_detail_root=save_path, multiprocess_num=8)
```

### Define the compression task class and start it.
```python
compressor = Compressor(compress_config, path_save)
compress_weight, compress_index, compress_info = compressor.run()
```
Note:
1. `compressor.run()` has a parameter `bool: weight_transpose`, which is set to `False` by default, indicating whether to enable weight transpose. Currently, weight transpose does not need to be enabled for chatGLM2-6B.
2. When the multi-process weight compression mode is enabled, you need to manually set the maximum number of files that can be opened in the current environment. For details, see the following command:
    ```bash
    #check current limit
    ulimit -n

    #raise limit to 65535
    ulimit -n 65535
    ```

### After the startup, the weight of each layer is converted to NumPy, then to Nz, and then compressed and saved.
Call the compressed function compiled by C and interact with the function through files to complete the weight compression process.

### Export the compression result.
```python
compressor.export(compress_weight, weight_root)
compressor.export(compress_index, index_root)
If the compressor.export(compress_info, info_root, dtype=np.int64) # info data is in int64 format, you need to specify the format. Otherwise, the data will be saved in int8 format by default.
```
Note: When the weight compression tool loads the input weight file, there is a certain risk of deserialization attacks. The weight compression tool warns that deserialization attacks may occur. You need to confirm that the weight file to be loaded is secure before performing subsequent operations.

## Low-rank Model Factorization

### Overview
Deep learning computing, especially computing for computer vision (CV) and natural language processing (NLP) tasks, involves a large number of matrix operations. Low-rank decomposition breaks down a large matrix into the product of several low-rank matrices, reducing the storage space, computing workload, and inference overhead.

### Preparations
Currently, low-rank decomposition can be performed on models under the MindSpore and PyTorch frameworks on the training server. 
Install the msModelSlim tool. For details, see the msModelSlim Installation Guide (see../../getting_started/install_guide.md).

### Function Description
1. You need to prepare the model, training script, and dataset. This example uses the ResNet50 model and ImageNet dataset under the PyTorch framework.

2. Edit the model training script **pytorch_resnet50_apex.py** and import the low-rank factorization library file.
```python
from msmodelslim.pytorch import low_rank_decompose
# Import the library file of the corresponding framework as required.
from ascend_utils.common.utils import count_parameters 
from ascend_utils.common.security import SafeWriteUmask
```
- Description
The library file path in the MindSpore framework is msmodelslim.mindspore.low_rank_decompose, and that in the PyTorch framework is msmodelslim.pytorch.low_rank_decompose.

3. (Optional) Adjust the log output level. After the training job is started, set the log output level to the corresponding level so that the corresponding log information can be displayed during training. [Log level description](../../python_api_v0/common_apis.md#Parameter Description)
```
from msmodelslim import set_logger_level
set_logger_level("info")        # Set this parameter as required.
```
4. (Optional) After a model is created, use the count_parameters API to configure the log content to be displayed on the screen. After a tuning task is started, the number of parameters of the original model is displayed on the screen. For details, see the count_parameters configuration.
```
print("Original model parameters:", count_parameters(model))
```

5. After a model is created, use the Decompose class API to configure the low-rank decomposition mode. For details, see Decompose.
```
decomposer = low_rank_decompose.Decompose(model).from_ratio(0.5) 
```

6. Use the decompose_network API of the Decompose class to perform low-rank decomposition and return the decomposed model. For details, see decompose_network.
```
model = decomposer.decompose_network()    # Replace the original model with the decomposed model.
```

7. (Optional) Configure the log content to be displayed. After a tuning task is started, the parameter quantity of the decomposed model is displayed on the screen.
```
print("Decomposed model parameters:", count_parameters(model))
```

8. In multi-device training, you need to save the model weight on a single device. (Skip this step and directly start the tuning task in single-device training.)
```
state_dict_file = "/home/xxx/decompose_state_dict.ckpt" # Set the path and name of the model weight file to be saved as required.
with SafeWriteUmask():
    torch.save(model.state_dict(),state_dict_file)
```

9. During multi-device training, specify **do_decompose_weight** to **False** to convert the model structure into a low-rank factorization model, instead of decompressing the model weight. Then, load the weight saved during single-device training. (Skip this step and directly start the tuning task in single-device training.)
```
from ascend_utils.common.security.pytorch import safe_torch_load
model = decomposer.decompose_network(do_decompose_weight=False)
model.load_state_dict(state_dict = safe_torch_load(state_dict_file, map_location="cpu"))
```

10. Start the training job. Invoke different execution scripts based on the single-device or multi-device training mode, and specify **data_path** as the dataset path.
- For single-device training, run the following command to start the training job.
```
bash ./test/train_full_1p.sh --data_path=./datasets/imagenet  # Set the dataset path as required.
```
- For multi-device training, run the following command to start the training job. The model weight file is generated in the path specified in step 8. The following uses 8-device training mode as an example. Replace the startup script as required.
```
bash ./test/train_full_8p.sh --data_path=./datasets/imagenet   # Set the dataset path as required.
```

11. View the result.
After the training is complete, the information about the model training accuracy and performance is output.
