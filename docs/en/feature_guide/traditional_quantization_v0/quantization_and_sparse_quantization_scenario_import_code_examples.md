# Quantization Code Example

## Sample Code in Quantization and Sparse Quantization Scenarios

### W8A8_kvcache Quantization Scenario

The following is an example of the code to be imported in the W8A8_kvcache quantization scenario:
```python
# Importing dependencies
import torch  
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True)
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
).npu() # If multi-device quantization is performed on the NPU, you need to configure the device first by referring to the prerequisites and set device_map='auto'. When creating a model, remove .npu() from the code. If quantization is performed on the CPU, set torch_dtype=torch.float32 and remove .npu() from the code when creating a model.
# Prepare the calibration data. Modify it based on the actual situation.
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

# Quantization configuration. Change it based on your requirements.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import quantization configuration APIs.
# Uses the QuantConfig API to configure quantization parameters and returns a quantization configuration instance.
quant_config = QuantConfig(
    a_bit=8,
    w_bit=8,       
    disable_names=['transformer.encoder.layers.0.self_attention.query_key_value','transformer.encoder.layers.0.self_attention.dense', 'transformer.encoder.layers.0.mlp.dense_h_to_4h'], 
    dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and cancel the setting of dev_id=model.device.index.
    dev_id=model.device.index,
    act_method=3,
    pr=1.0, 
    mm_tensor=False,
    use_kvcache_quant=True
  )  
#Uses the Calibrator API to input the loaded original model, quantization configuration, and calibration data, and defines the calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')  
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=['numpy', 'safe_tensor']) # Use save() to save the model quantization parameters. Change the path and save format as required.
print('Save quant weight success!')
```

### Quantization with the W8A8_lowbit algorithm

The following is an example of importing the sample code for quantization with the W8A8_lowbit algorithm:

```python
# Import related dependencies.
import torch 
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True)
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
  ).npu() # If multi-device quantization is performed on the NPU, you need to configure the device_map='auto' based on the prerequisites and remove .npu() when creating the model function. If quantization is performed on the CPU, you need to configure torch_dtype=torch.float32 and remove .npu() when creating the model.
# Prepare the calibration data. Modify it based on your requirements.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "How can I learn Python?",
              "Please help me write a report on foundation model inference optimization:",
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
    dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and cancel the setting of dev_id=model.device.index.
    act_method=2,
    sigma_factor=3.0,
    do_smooth=False,                          
    is_lowbit=True,                          
    use_sigma=False,
  )  
#Use the Calibrator API, input the loaded original model, quantization configuration, and calibration data, and define the calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0') 
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=['numpy', 'safe_tensor']) # Use save() to save the model quantization parameters. Change the path and format to be saved as required.
print('Save quant weight success!')
```

### Quantization scenarios of the W8A8_per_token algorithm
Description
The W8A8_per_token algorithm does not support quantization of MoE model weights in the Atlas inference series products.
The sample code for importing the W8A8_per_token algorithm in the quantization scenario is as follows:
```python
# Import related dependencies.
import torch 
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True)
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
  ).npu()
# If multi-device quantization is performed on the NPU, you need to configure the device_map='auto' based on the prerequisites and remove .npu() when creating a model. If quantization is performed on the CPU, you need to configure torch_dtype=torch.float32 and remove .npu() when creating a model.
# Prepare the calibration data. Modify it based on your requirements.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "I want to learn Python. How should I learn it?",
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
    dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and cancel the configuration of dev_id=model.device.index.
    act_method=1,
    w_sym=True, 
    mm_tensor=False,   
    is_dynamic=True
  )  
#Use the Calibrator API to input the loaded original model, quantization configuration, and calibration data, and define the calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0') 
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=['numpy', 'safe_tensor']) # Use save() to save the model quantization parameters. Change the path and save format as required.
print('Save quant weight success!')
```

### Quantization with the W8A16 per-channel_MinMax algorithm

The following is the sample code for importing the quantization with the W8A16 per-channel_MinMax algorithm:
```python
# Import related dependencies.
import torch
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True) 
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
    ).npu() # If multi-device quantization is performed on the NPU, you need to configure the device_map='auto' based on the prerequisites and remove .npu() when creating the model. If quantization is performed on the CPU, you need to configure torch_dtype=torch.float32 and remove .npu() when creating the model.

# Prepare the calibration dataset. Modify the following code as required. In W8A16 Data-Free mode, skip this step.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "How can I learn Python?",
              "Please help me write a report on the optimization of foundation model inference:",
              "Top tourist attractions in China"]
#Function definition for obtaining the calibration dataset
def get_calib_dataset(tokenizer, calib_list):
    calib_dataset = []
    for calib_data in calib_list:
        inputs = tokenizer([calib_data], return_tensors='pt').to(model.device)
        print(inputs)
        calib_dataset.append([inputs.data['input_ids'], inputs.data['attention_mask']])
    return calib_dataset

dataset_calib = get_calib_dataset(tokenizer, calib_list)  # Obtain calibration data.

# Quantization configuration. Modify it as required.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import quantization configuration APIs.
# Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance.
quant_config = QuantConfig(
    w_bit=8,    
    a_bit=16,         
    disable_names=[], 
    dev_id=model.device.index, 
    dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and cancel the setting of dev_id=model.device.index.
    w_sym=True,
    mm_tensor=False, 
    w_method='MinMax'
  )  
#Use the Calibrator API to input the loaded original model, quantization configuration, and calibration data, and define the calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')  # calib_data=[] in data-free scenario.
calibrator.run() # Use the run() function to perform quantization.
calibrator.save('./quant_weight', save_type=['numpy', 'safe_tensor']) # Use the save() function to save the model quantization parameters. Change the path and format as required.
print('Save quant weight success!')
```

### Quantization with the W8A16 per-channel_HQQ algorithm
The following is the sample code for importing the quantization with the W8A16 per-channel_HQQ algorithm:
```python
# Import related dependencies.
import torch
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True) 
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
    ).npu() # If multi-device quantization is performed on the NPU, you need to configure the device_map='auto' based on the prerequisites and remove .npu() when creating the model. If quantization is performed on the CPU, you need to configure torch_dtype=torch.float32 and remove .npu() when creating the model.
# Prepare the calibration dataset. Modify the following code as required. In W8A16 Data-Free mode, skip this step.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "How can I learn Python?",
              "Please help me write a report on foundation model inference optimization:",
              "Top tourist attractions in China"]
#Function definition for obtaining the calibration dataset
def get_calib_dataset(tokenizer, calib_list):
    calib_dataset = []
    for calib_data in calib_list:
        inputs = tokenizer([calib_data], return_tensors='pt').to(model.device)
        print(inputs)
        calib_dataset.append([inputs.data['input_ids'], inputs.data['attention_mask']])
    return calib_dataset

dataset_calib = get_calib_dataset(tokenizer, calib_list)  # Obtain calibration data.

# Quantization configuration. Modify it as required.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import quantization configuration APIs.
# Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance.
quant_config = QuantConfig(
    w_bit=8,    
    a_bit=16,         
    disable_names=[], 
    dev_id=model.device.index, 
    dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and delete the dev_id=model.device.index parameter.
    w_sym=True, 
    mm_tensor=False, 
    w_method='HQQ'
  )  
#Use the Calibrator API to input the loaded original model, quantization configuration, and calibration data, and define the calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')  # calib_data=[] in data-free scenario.
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=['numpy', 'safe_tensor']) # Use save() to save the model quantization parameters. Change the path and save format as required.
print('Save quant weight success!')
```

### Quantization scenarios of the W8A16 per-channel_GPTQ algorithm
Description
When the GPTQ algorithm is used to process the MoE model, the MinMax algorithm is used to quantize the linear layers that are not reached by the calibration dataset by default.
When the GPTQ algorithm is used to process the MoE model, the low-bit algorithm is not supported.
Quantization example of the W8A16 per-channel_GPTQ algorithm
```python
# Import the required dependencies.
import torch
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True) 
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
    ).npu() # If multi-device quantization is performed on the NPU, you need to configure the device first and set device_map to auto. When creating a model, remove .npu() from the model. If quantization is performed on the CPU, set torch_dtype=torch.float32 and remove .npu() from the model.
# Prepare the calibration data. Modify it as required.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "I want to learn Python. How should I learn it?"
              "Please help me write a report on foundation model inference optimization."
              "Top tourist attractions in China"
#Function definition for obtaining calibration data
def get_calib_dataset(tokenizer, calib_list):
    calib_dataset = []
    for calib_data in calib_list:
        inputs = tokenizer([calib_data], return_tensors='pt').to(model.device)
        print(inputs)
        calib_dataset.append([inputs.data['input_ids'], inputs.data['attention_mask']])
    return calib_dataset

dataset_calib = get_calib_dataset(tokenizer, calib_list)  # Obtain calibration data.

# Quantization configuration. Modify it based on the actual situation.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import quantization configuration APIs.
# Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance.
quant_config = QuantConfig(
    w_bit=8,    
    a_bit=16,         
    disable_names=[], 
    dev_id=model.device.index, 
    dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and cancel the setting of dev_id=model.device.index.
    w_sym=True, 
    mm_tensor=False, 
    w_method='GPTQ'
  )  
#Use the Calibrator API to input the loaded original model, quantization configuration, and calibration data, and define calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')  
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=['numpy', 'safe_tensor']) # Use save() to save the model quantization parameters. Change the path based on the actual situation.
and saving format as required.
print('Save quant weight success!')
```

### Quantization scenarios of the W8A16 per-channel_AWQ algorithm
Description
When the MOE model is processed in AWQ mode, the expert structure is not processed.
The following is the sample code for importing the W8A16 per-channel_AWQ algorithm for quantization:
```python
# Import related dependencies.
import torch
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True) 
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
    ).npu() # If multi-device quantization is performed on the NPU, you need to configure the device first by referring to the prerequisites and set device_map='auto'. When creating a model, remove .npu(). If quantization is performed on the CPU, you need to set torch_dtype=torch.float32 and remove .npu() when creating a model.

# Prepare calibration data. Modify it based on the actual situation.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "How can I learn Python?",
              "Please help me write a report on the optimization of foundation model inference:",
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

# Perform outlier suppression.
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlier, AntiOutlierConfig
w_sym = False
anti_config = AntiOutlierConfig(
    a_bit=16, 
    w_bit=8,
    anti_method='m3', 
    dev_id=model.device.index,
    dev_type='npu', # When quantization is performed on the CPU, set dev_type to 'cpu' and delete the dev_id=model.device.index parameter.
    w_sym=w_sym
)
anti_outlier = AntiOutlier(model, calib_data=dataset_calib, cfg=anti_config)
anti_outlier.process()

# Quantization configuration. Change it based on your requirements.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import quantization configuration APIs.
# Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance.
quant_config = QuantConfig(
    w_bit=8,    
    a_bit=16,         
    disable_names=[],
    dev_id=model.device.index, 
    dev_type='npu', # When quantization is performed on the CPU, set dev_type to 'cpu' and delete the dev_id=model.device.index parameter.
    w_sym=w_sym,
    mm_tensor=False, 
    w_method='MinMax'
  )  
#Use the Calibrator API to input the loaded original model, quantization configuration, and calibration dataset, and define the calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')  
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=['numpy', 'safe_tensor']) # Use save() to save the model quantization parameters. Change the path as required.
and saving format as required.
print('Save quant weight success!')
```

### W8A16_kvcache Quantization Scenario
The following is the sample code for importing the W8A16_kvcache quantization scenario:
```python
# Import related dependencies.
import torch  
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True)
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
).npu() # If multi-device quantization is performed on the NPU, you need to configure the environment by referring to the prerequisites and set device_map='auto'. When creating a model, remove .npu() from the code. If quantization is performed on the CPU, set torch_dtype=torch.float32 and remove .npu() from the code when creating a model.
# Prepare calibration data. Modify it as required.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "How can I learn Python?",
              "Please help me write a report on foundation model inference optimization:",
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

# Quantization configuration. Modify it based on the actual situation.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import quantization configuration APIs.
# Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance.
quant_config = QuantConfig(
    a_bit=16,
    w_bit=8,       
    disable_names=['transformer.encoder.layers.0.self_attention.query_key_value','transformer.encoder.layers.0.self_attention.dense', 'transformer.encoder.layers.0.mlp.dense_h_to_4h'], 
    dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and cancel the setting of dev_id=model.device.index.
    dev_id=model.device.index,
    act_method=3,
    pr=1.0, 
    mm_tensor=False,
    use_kvcache_quant=True
  ).kv_quant(kv_sym=True)
#Use the Calibrator API to input the loaded original model, quantization configuration, and calibration dataset, and define calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')  
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=['numpy', 'safe_tensor']) # Use save() to save the model quantization parameters. Change the path and save format as required.
print('Save quant weight success!')
```

### W8A16 per-group quantization scenario
Description
W8A16 supports per-group quantization using the MinMax, HQQ, GPTQ, or AWQ algorithm.
The sample code imported in the W8A16 per-group scenario is as follows:
```python
# Import related dependencies.
import torch
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True) 
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
).npu() # If multi-device quantization is performed on the NPU, you need to configure the device first by referring to the prerequisites and set device_map to auto. When creating a model, remove .npu(). If quantization is performed on the CPU, set torch_dtype=torch.float32 and remove .npu() when creating a model.

# Prepare calibration data. Modify the data as required. Skip this step in the W8A16 Data-Free mode of HQQ and MinMax.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "How can I learn Python?",
              "Please help me write a report on foundation model inference optimization:",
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

"""
# This step is required in the quantization scenario of the AWQ algorithm.
# Perform outlier suppression.
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlier, AntiOutlierConfig
anti_config = AntiOutlierConfig(
    w_bit=8, 
    a_bit=16, 
    anti_method='m3', 
    dev_id=model.device.index,
    dev_type='npu', # When quantization is performed on the CPU, set dev_type to 'cpu' and delete the dev_id=model.device.index parameter.
    w_sym=True
)
anti_outlier = AntiOutlier(model, calib_data=dataset_calib, cfg=anti_config)
anti_outlier.process()
# Optional configurations are complete.
"""   

# Quantization configuration. Modify it based on the actual situation.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import quantization configuration APIs.
# Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance.
quant_config = QuantConfig(
    w_bit=8,     
    a_bit=16,         
    disable_names=[], 
    dev_id=model.device.index, 
    dev_type='npu', # When quantization is performed on the CPU, set dev_type to 'cpu' and delete the dev_id=model.device.index parameter.
    w_sym=True,
    mm_tensor=False,     
    w_method='MinMax', # For the MinMax and AWQ algorithms, use the default value 'MinMax'. For the GPTQ algorithm, set this parameter to 'GPTQ'. For the HQQ algorithm, set this parameter to 'HQQ'.     
    is_lowbit=True,
    open_outlier=False,
    group_size=64
)  
#Use the Calibrator API to input the loaded original model, quantization configuration, and calibration data, and define calibration.
calibrator = Calibrator(model, quant_config, disable_level='L0')
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=['numpy', 'safe_tensor']) # Use save() to save the model quantization parameters. Change the path and save format as required.
print('Save quant weight success!')
```

### low-bit Sparse Quantization
The following is the low-bit sparse quantization sample code.
```python
# Import related dependencies.
import torch
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel
# for local path
tokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
) 
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2',
    torch_dtype=torch.float16, 
    local_files_only=True
  ).npu() # If multi-device quantization needs to be performed on the NPU, you need to configure the parameters by referring to the prerequisites and set device_map='auto' and torch_dtype to the default data type of the current model. When performing quantization on the NPU, you need to move the model to the NPU for single-device calibration (model = model.npu()) and do not need to move the model for multi-device calibration.
# Prepare calibration data. Modify it as required.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "I want to learn Python. How should I learn it?",
              "Please help me write a report on foundation model inference optimization:",
              "Top tourist attractions in China"]
#Definition of the function for obtaining calibration data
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
    dev_type='npu', # When quantization is performed on the CPU, set dev_type to 'cpu' and cancel the configuration of dev_id=model.device.index.
    dev_id=model.device.index,
    act_method=2,
    mm_tensor=False, 
    sigma_factor=3.0,
    do_smooth=False,
    is_lowbit=True,
    use_sigma=True
 )  
#Use the Calibrator API to input the loaded original model, sparsity quantization configuration, and calibration data, and define the calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight') # Use save() to save the model quantization parameters. Change the path as required.
print('Save quant weight success!')
```

### W4A8 dynamic Quantization Scenario
 The following is an example of importing code in the W4A8 dynamic quantization scenario:
```python
# Import related dependencies.
import torch
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path='./Llama3.1-8B-Instruct', local_files_only=True
    ) 
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./Llama3.1-8B-Instruct', local_files_only=True
    ).npu() # If multi-device quantization is performed on the NPU, you need to configure the device first by referring to the prerequisites and set device_map='auto'. When creating a model, remove .npu() from the model. If quantization is performed on the CPU, set torch_dtype=torch.float32 and remove .npu() from the model.

# Quantization configuration. Change it based on the actual situation.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import quantization configuration APIs.
# Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance.
quant_config = QuantConfig(
    a_bit=8, 
    w_bit=4,
    dev_id=model.device.index,
    dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and delete the dev_id=model.device.index parameter.
    w_sym=True,
    is_lowbit=True,
    mm_tensor=False,
    is_dynamic=True,
    group_size=32,
    open_outlier=False,
  )  
#Use the Calibrator API, input the loaded original model, quantization configuration, and calibration data, and define the calibration.
calibrator = Calibrator(model, quant_config, disable_level='L0')  
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=['safe_tensor']) # Use save() to save the model quantization parameters. Change the path and save format as required.
print('Save quant weight success!')
```
### W4A4 dynamic Quantization Scenario
 The following is an example of the code for importing the W4A4 dynamic quantization scenario:
```python
# Import related dependencies.
import torch
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path='./Qwen3-32B', local_files_only=True
    ) 
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./Qwen3-32B', local_files_only=True
    ).npu() # If multi-device quantization is performed on the NPU, you need to configure the environment by referring to the prerequisites and set device_map='auto'. When creating a model, remove .npu() from the code. If quantization is performed on the CPU, set torch_dtype=torch.float32 and remove .npu() from the code when creating a model.

# Quantization configuration. Change it based on your requirements.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import quantization configuration APIs.
# Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance.
quant_config = QuantConfig(
    a_bit=4, 
    w_bit=4,
    dev_id=model.device.index,
    dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and delete the dev_id=model.device.index parameter.
    w_sym=True,
    is_dynamic=True,
  )  
#Use the Calibrator API to input the loaded original model, quantization configuration, and calibration data, and define calibration.
calibrator = Calibrator(model, quant_config, disable_level='L0')  
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=['safe_tensor']) # Use save() to save the model quantization parameters. Change the path and save format as required.
print('Save quant weight success!')
```
### Quantization with the NF4 algorithm
The following is the sample code for importing the quantization with the NF4 algorithm:
```python
# Import related dependencies.
import torch
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel

# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True)
# If multi-device quantization is performed on the NPU, you need to configure the environment by referring to the prerequisites and set device_map='auto'. When creating a model, remove .npu(). If quantization is performed on the CPU, set torch_dtype=torch.float32 and remove .npu() when creating a model.
model = AutoModel.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True).npu() 

# Quantization of NF4 is commonly used in training scenarios such as QLoRA. It is not recommended to use AntiOutlier, which is used to suppress outliers, in this scenario.

# Quantization configuration. Change it based on the actual situation.
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig    # Import quantization configuration APIs.
# Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance.
quant_config = QuantConfig(
    w_bit=4,    
    a_bit=16,         
    dev_id=model.device.index,
    dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and cancel the configuration of dev_id=model.device.index.
  ).weight_quant(w_method='NF', block_size=64)
#Use the Calibrator API to input the loaded original model, quantization configuration, and calibration data, and define calibration.
calibrator = Calibrator(model, quant_config, calib_data=[], disable_level='L0') # Data Free scenario: calib_data=[]
calibrator.run() # Use run() to perform quantization.
calibrator.save('./quant_weight', save_type=['safe_tensor']) # Use save() to save the model quantization parameters. Change the path and save format as required.
print('Save quant weight success!')
```

### Simulating the multi-device quantization scenario
Description
The simulated multi-device quantization is applicable only to the TensorParallel multi-device inference deployment scenario. Other inference deployment modes are not supported.
The following is an example of importing code in the simulated multi-device quantization scenario:
```python
# Import related dependencies.
import torch 
import torch_npu # If quantization needs to be performed on the CPU, skip this step.
from transformers import AutoTokenizer, AutoModel
# for local path
tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path='./chatglm2', local_files_only=True)
model = AutoModel.from_pretrained(
    pretrained_model_name_or_path='./chatglm2', local_files_only=True
 ).npu() # If multi-device quantization is performed on the NPU, you need to configure the device_map='auto' based on the prerequisites and remove .npu() when creating the model. If quantization is performed on the CPU, you need to configure torch_dtype=torch.float32 and remove .npu() when creating the model.
# Prepare the calibration data. Modify it based on your requirements.
calib_list = ["Where is the capital of China?",
              "Please write a poem:",
              "How can I learn Python?",
              "Please help me write a report on foundation model inference optimization:",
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
    dev_type='npu', # When quantization is performed on the CPU, set dev_type to 'cpu' and cancel the setting of the dev_id=model.device.index parameter.
    act_method=3,
    pr=0.5, 
    mm_tensor=False
  ).simulate_tp(tp_size=4, enable_communication_quant=True, enable_per_device_quant=True)
#Use the Calibrator API, input the loaded original model, quantization configuration, and calibration data, and define the calibration.
calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')  
calibrator.run() # Use the run() function to perform quantization.
calibrator.save('./quant_weight', save_type=['numpy', 'safe_tensor']) # Use the save() function to save the model quantization parameters. Change the path as required.
print('Save quant weight success!')
```
