# Quantization and Calibration of Traditional Models

This document focuses on traditional model scenarios, including PyTorch/ONNX/MindSpore post-training quantization and QAT.

## PTQ (PyTorch)

### Overview
The PTQ tool requires you to provide a PyTorch training script or .pth file. It can automatically identify and quantize the convolutional and linear layers (**torch.nn.Linear** and **torch.nn.Conv2d**) in a model, and export the quantized ONNX model to run on an inference server, thereby improving inference performance. During quantization, you need to provide a model and dataset and call APIs to quantize and tune the model.

### Function Description
### Quantization Algorithm with Automatic Mixed Precision
To improve the quantization accuracy, the PTQ algorithm (PyTorch) has an automatic mixed precision module, which automatically identifies and rolls back quantization-sensitive layers to floating-point calculations. This prevents quantization-sensitive layers from causing accuracy loss. The core of the algorithm is to calculate the MSE output by each quantization layer before and after quantization, measure the quantization sensitivity of each quantization layer based on the MSE sequence, and automatically roll back the sensitive layers with the largest MSE to improve the quantization accuracy.

### Accuracy Retention Policies
To further reduce the accuracy drop, the PyTorch post-training quantization tool integrates multiple accuracy preservation policies to optimize the weight quantization parameters and rounding mode.
- Easy Quant (weight optimization): It uses output similarity to tune quantization parameters and reduces quantization errors of input and output tensors. You are advised to use this method in data-free mode.
- ADMM (weight optimization): It uses an alternate tuning method to iteratively update and tune quantization parameters of weights. You are advised to use this method in label-free mode.
- Rounding: It uses the adaptive rounding method to tune weight rounding and further improve quantization accuracy, instead of using common rounding methods. You are advised to use this method in label-free mode.

### Example

```python
import torchvision

from msmodelslim.pytorch.quant.ptq_tools import QuantConfig, Calibrator

from ascend_utils.common.security import SafeWriteUmask

if __name__ == '__main__':
    MODEL_ARCH = "resnet50"
    SAVE_PATH = "./output"
    INPUTS_NAMES = ["input.1"]

    model = torchvision.models.resnet50(pretrained=True)
    model.eval()

    disable_names = []
    input_shape = [1, 3, 224, 224]
    keep_acc = {'admm': [False, 1000], 'easy_quant': [False, 1000], 'round_opt': False}

    quant_config = QuantConfig(
        disable_names=disable_names, # Names of the layers to be manually rolled back. The format must be list[str]. If the accuracy is poor, you are advised to roll back quantization-sensitive layers, such as the classification layer, input layer, and detection head layer.
        amp_num=0, # Number of layers to be rolled back in mixed precision quantization. The value must be an integer. The default value is 0.
        input_shape=input_shape, # Input shape of the model, which is used to construct virtual data for data-free quantization.
        keep_acc=keep_acc, # Accuracy retention policy.
        sigma=25, # If the value is greater than 0, the sigma statistics method is used. If the value is 0, the min-max statistics method is used.
    )

    calibrator = Calibrator(model, quant_config)

    calibrator.run() # Run the quantization algorithm.

    calibrator.export_quant_onnx("resnet50", "./output", ["input.1"]) # is used to export the quantized ONNX model that can be deployed on Ascend.

```
### Multimodal quantization scenario
Description
Multimodal quantization. Currently, the hardware supports only the Atlas 800I A2, 800T A2, and 900 A2. The current quantization supports SD3 and opensora1.2 and more.
Sample code for importing the multimodal quantization scenario:
```python
import torch
from diffusers import StableDiffusion3Pipeline

from ascend_utils.common.security.pytorch import safe_torch_load
from msmodelslim.pytorch.quant.ptq_tools import Calibrator, QuantConfig

pipe = StableDiffusion3Pipeline.from_pretrained(
    "/stable-diffusion-3-medium-diffusers/", 
    torch_dtype=torch.float16, 
    local_files_only=True
    ).to("npu") # Model path
pipe.set_progress_bar_config(disable=True)
base = pipe
model = pipe.transformer

calib_dataset = safe_torch_load("sd3_calib_data_v3.pth", map_location="npu")
quant_config = QuantConfig(
    w_bit=8,
    a_bit=8,
    w_signed=True,
    a_signed=True,
    w_sym=True,
    a_sym=False,
    act_quant=True,
    act_method=1,
    quant_mode=1,
    disable_names=None,
    amp_num=0,
    keep_acc=None,
    sigma=25,
    device="npu" # Set the device for running the model.
)
calibrator = Calibrator(model, quant_config, calib_dataset)
calibrator.run()
calibrator.export_quant_safetensor("/output_path/")
```

### Method of Obtaining Calibration Data
In the preceding example, the calibration data is sd3_calib_data_v3.pth. The method of obtaining the calibration data is as follows:
Load the SD3 pre-trained model. Add a listener class to capture the model input parameters. Configure calib_prompts. Traverse calib_prompts and enter the listener class to perform forward inference. (num_inference_steps is used to configure the number of data records generated by a prompt.) Save the calibration data.

The reference code is as follows:
```python
import torch
from diffusers import StableDiffusion3Pipeline

calib_data = []

class Listener(torch.nn.Module):
    def __init__(self, module):
        super(Listener, self).__init__()
        self.module = module
        self.inputs = []
    
    def forward(self, *args, **kwargs):
        sample = {}
        for k in kwargs:
            if isinstance(kwargs[k], torch.Tensor):
                sample[k] = kwargs[k].cpu()
            else:
                sample[k] = kwargs[k]
        self.inputs.append(sample)
        return self.module(*args, **kwargs)

pipe = StableDiffusion3Pipeline.from_pretrained(
    "path_to_stable-diffusion-3-medium-diffusers", 
    torch_dtype=torch.float16, 
    local_files_only=True
    )
pipe.to("npu") # If the GPU is used, use pipe.to("cuda").

pipe.transformer = Listener(pipe.transformer)

# Calibrate prompts. You can configure multiple prompts as required.
calib_prompts = ['a photo of a cat holding a sign that says hello world']

for prompt in calib_prompts:
    image = pipe(
        prompt=prompt,
        negative_prompt="",
        num_inference_steps=28, # If this parameter is set to 28, 28 pieces of calibration data will be generated for each prompt.
        height=1024,
        width=1024,
        guidance_scale=7.0,
    ).images[0]

calib_data = pipe.transformer.inputs

with SafeWriteUmask(umask=0o377):
    torch.save(calib_data, "path_to_save/sd3_calib_data.pth")
```

## PTQ (ONNX)

### Overview

The current PTQ tool automatically identifies and quantizes the convolution (Conv) and matrix multiplication (Gemm) in an ONNX model, and saves the quantized model as an .onnx file. The quantized model can run on an inference server to improve inference performance. During quantization, you need to provide a model and dataset and call APIs to quantize and tune the model.

The quantization of an ONNX model can be performed in different modes, including label-free and data-free modes. These modes differ in whether a dataset is required during quantization and how the dataset is used. The sqant_ptq and post_training_quant APIs provided by the msModelSlim tool support both quantization modes and can process models with static and dynamic shapes.

- Data-free
    In data-free mode, no dataset is required for quantization calibration. This model usually uses the statistics of the model itself or other techniques that do not require actual data to estimate quantization parameters. The advantage of this mode is that it can be used in scenarios where actual data is difficult to obtain or cannot be obtained. The following uses the data-free mode (using the sqant_ptq API as an example) as an example to describe the quantization procedure. In this mode, no calibration dataset is required.

- Label-free
    In label-free mode, a small amount of dataset is required to calibrate quantization factors. This mode allows the quantization tool to adjust quantization parameters based on the actual data distribution, thereby improving the accuracy of the quantized model. The following uses the label-free mode (using the post_training_quant API as an example) to describe the quantization procedure.
    
### Preparations

Install the msModelSlim tool. For details, see the msModelSlim Tool Installation Guide (../../getting_started/install_guide.md).

Note: Currently, the ONNX quantization function does not support Python 3.12 or later. If you want to use the ONNX quantization function, ensure that the Python version is earlier than 3.12.

Before performing PTQ, you need to install related dependencies.

### Function Description

### Data-Free Mode (squant_ptq)

This section describes how to configure quantization in static shape, dynamic shape, and subgraph quantization scenarios and describes how to call Python APIs to identify and quantize a model in data-free mode, and save the quantized model as an .onnx file. The quantized model can run on an inference server.

Implementation Process
You need to prepare an ONNX model, call the **squant_ptq** API to generate a quantization configuration script, run the script to output the quantized ONNX model, convert the model, and perform inference.

Figure 1 Implementation process of the sqant_ptq API

![Schematic diagram of the sqant_ptq API implementation process](./figures/[onnx]squant_ptq_api_implementation.png)

The key steps are as follows:

You can prepare an ONNX model and use QuantConfig to configure quantization parameters based on the following scenarios:

Model quantization in static or dynamic shape mode: Configure related parameters and the accuracy retention policy based on the quantization requirements. In the dynamic-shape scenario, you need to manually enable the is_dynamic_shape parameter and configure the input shape of the model.

Graph optimization: For static shape models, the quantization tool provides multiple built-in graph structure optimization methods and supports graph optimization for floating-point models and quantized models. Use the graph_optimize_level parameter to enable and specify the graph optimization level. In addition,
the shut_down_structures parameter can be used to specify the graph structures to be disabled. During graph optimization, the ONNX model needs to be converted into an OM model. You can use the om_method parameter to specify the conversion tool.

The quantization algorithm is encapsulated based on the ONNX model and OnnxCalibrator. You can configure the accuracy retention policy based on the model quantization status.

After initializing OnnxCalibrator, run the run() function to perform quantization.

Call export_quant_onnx to save the quantized model.

Convert the model.

Convert the ONNX model into an OM model and perform inference. For details, see the ATC Instructions or use other conversion tools.

If you run the following commands as a non-root user, add --user to the end of each command, for example, pip3 install onnx --user.

```
pip3 install numpy # If the Python version is 3.7.5 or 3.8 (including 3.7.5), the NumPy version must be 1.21.6 or later. If the Python version is 3.8 or later, the NumPy version must be 1.23.0 or later.
pip3 install onnx # Some versions have security vulnerabilities. You are advised to use version 1.16.2 or later.
pip3 install onnxruntime        # The version must be 1.14.1 or later.
pip3 install torch==2.1.0 # Only the CPU version of 2.1.0 is supported.
pip3 install onnx-simplifier    # The version must be 0.3.10 or later.
```
Quantization Procedure of the Static Shape Model (ResNet-50 as an Example)

You need to prepare a model. This sample uses ResNet-50 as an example. Export the ONNX file by referring to section "Model Inference" in the corresponding [README](https://gitee.com/ascend/ModelZoo-PyTorch/tree/master/ACL_PyTorch/built-in/cv/Resnet50_Pytorch_Infer#%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86).

Create a quantization script **resnet50_quant.py** of the model, modify the **resnet50_quant.py** file, and import the following sample code:

```python
from msmodelslim.onnx.squant_ptq import OnnxCalibrator, QuantConfig  # Import squant_ptq quantization API.
from msmodelslim import set_logger_level  # (Optional) Import the log configuration API.
set_logger_level("info") # (Optional) Set the log output level. If the log output level is set to info, the quantization tuning log information will be displayed on the screen after the quantization task is started.

config = QuantConfig() # Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance. In this example, the default configuration is used.
input_model_path = "./resnet50_official.onnx" # Configure the input path of the model to be quantized. Change it as required.
output_model_path = "./resnet50_official_quant.onnx" # Configure the name and output path of the quantized model. Change it as required.
calib = OnnxCalibrator(input_model_path, config) # Use the OnnxCalibrator API to input the path of the model to be quantized and the quantization configuration data to generate a calib quantization task instance. calib_data is optional. You can refer to method 3 in the accuracy retention policy to input real data.
calib.run() # Performs quantization.
calib.export_quant_onnx(output_model_path) # Export the quantized model.
```
Start the model quantization and tuning task and obtain a quantized model from the specified output directory.
```
python3 resnet50_quant.py
```
For details about how to convert the quantized ONNX model into an OM model and verify the accuracy, see section "Model Inference" in the [README](https://gitee.com/ascend/ModelZoo-PyTorch/tree/master/ACL_PyTorch/built-in/cv/Resnet50_Pytorch_Infer#%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86). If the accuracy drop exceeds the expectation, reduce the accuracy drop by referring to the accuracy preservation policies.

Quantization Procedure of the Dynamic Shape Model (YOLOv5m as an Example)

Prepare a model by yourself. Take YOLOv5m as an example. You can obtain the weight file of the YOLOv5m model of version 6.1 by referring to section "Model Inference" in the corresponding [README](https://gitee.com/ascend/ModelZoo-PyTorch/tree/master/ACL_PyTorch/built-in/cv/Resnet50_Pytorch_Infer#%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86), set the model inference mode to nms_script, and export the ONNX file with dynamic shape. The export command is as follows:
```
bash pth2onnx.sh --tag 6.1 --model yolov5m --nms_mode nms_script
```
Create the quantization script **yolov5m_quant.py** of the model, modify the **yolov5m_quant.py** file, and import the following sample code:

```python
from msmodelslim.onnx.squant_ptq import OnnxCalibrator, QuantConfig  # Import squant_ptq quantization API.
from msmodelslim import set_logger_level  # (Optional) Import the log configuration API.
set_logger_level("info") # (Optional) Adjust the log output level. If this parameter is set to info, the log information about quantization and optimization is displayed on the screen after the quantization task is started.

config = QuantConfig(is_dynamic_shape = True, input_shape = [[1,3,640,640]]) # Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance. The is_dynamic_shape and input_shape parameters must be configured in the dynamic shape scenario. Other parameters use the default values.
input_model_path = "./yolov5m.onnx" # Configure the input path of the model to be quantized. Change it as required.
output_model_path = "./yolov5m_quant.onnx" # Configure the name and output path of the quantized model. Change it as required.
calib = OnnxCalibrator(input_model_path, config) # Use the OnnxCalibrator API to generate a calibration instance. The input parameters include the path of the model to be quantized and the quantization configuration data. The calib_data parameter is optional. You can refer to method 3 in the accuracy preservation policies to input real data.
calib.run() # Performs quantization.
calib.export_quant_onnx(output_model_path) # Export the quantized model.
```

Start the model quantization and tuning task and obtain a quantized model from the specified output directory.
```
python3 yolov5m_quant.py
```
For details about how to convert the quantized ONNX model into an OM model and verify the accuracy, see section "Model Inference" in the [README](https://gitee.com/ascend/ModelZoo-PyTorch/tree/master/ACL_PyTorch/built-in/cv/Resnet50_Pytorch_Infer#%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86). If the accuracy drop exceeds the expectation, refer to the accuracy preservation policies to reduce the accuracy drop.

Accuracy Retention Policies

To further reduce the quantization accuracy drop, the data-free mode integrates multiple accuracy retention methods, which are as follows:

Method 1 (recommended): To address unqualified quantization accuracy issues, you can adopt the accuracy retention policies. The tool integrates multiple accuracy preservation policies to optimize the quantization parameters and rounding mode of weights. You can configure the optimization policy in the keep_acc parameter to restore the accuracy. When the sigma parameter is set to 0, activation min-max quantization is enabled. It is not recommended that the optimization policy configured by the keep_acc parameter be used at the same time. The following is a configuration example of **keep_acc**:
```
config = QuantConfig(quant_mode=0,
                     keep_acc={'admm': [False, 1000], 'easy_quant': [True, 1000], 'round_opt': False}
)
```

Method 2: To ensure accuracy, it is not recommended that the classification layer and input layer of the model be quantized. You can configure the names of the classification layer and input layer in disable_names.

Method 3: If the accuracy of virtual data after data-free quantization does not meet the requirement, you can input random real data for quantization. You can input an image or a statement of another dataset as the random real data. In this case, the accuracy will be improved because the distribution of the real data is better. The following example uses a real image as the input. You can preprocess the data by referring to the following code and pass the data to **calib_data** for quantization.

```python
def get_calib_data():
    import cv2
    import numpy as np

    img = cv2.imread('/xxx/cat.jpg')
    img_data = cv2.resize(img, (224, 224))
    img_data = img_data[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)
    img_data /= 255.
    img_data = np.expand_dims(img_data, axis=0)
    return [[img_data]]
```
### Label-Free Mode (post_training_quant)

This section describes how to configure quantization in static shape and dynamic shape scenarios. ResNet-50 is used as an example of the static shape model, and YOLOv5m is used as an example of the dynamic shape model to describe how to call Python APIs to identify and quantize a model in label-free mode, and save the quantized model as an .onnx file. The quantized model can run on an inference server.

This section uses the post_training_quant API as an example to describe how to configure label-free quantization. If you need to customize the accuracy retention policy, you can call the sqant_ptq API to perform label-free quantization. For details, see the configuration procedure in data-free mode (using the sqant_ptq API as an example) and modify the quant_mode and calib_data parameters.

Prerequisites
The development environment has been set up by referring to the [Installation Guide](../../getting_started/install_guide.md).
Before performing PTQ, you need to install related dependencies.
If you run the following commands as a non-root user, add --user to the end of each command, for example, pip3 install onnx --user.
```
pip3 install onnx==1.13.0
pip3 install onnxruntime==1.14.1
```
Implementation Process
You need to prepare an ONNX model and a dataset, call the **post_training_quant** API to generate a quantization configuration script, run the script to output the quantized ONNX model, convert the model, and perform inference.

The key steps are as follows:

Figure 2 Implementation process of the post_training_quant API

! [Implementation process of the post_training_quant API](../figures/[onnx]post_training_quant_api_implementation.png)

Prepare the original ONNX model and dataset, and use QuantConfig to configure quantization parameters. You can customize the configuration based on the static shape and dynamic shape scenarios. For details about how to configure the input of calibration data, see the two methods provided in the data preprocessing.

Call run_quantize to save the quantized model.

Convert the model.

Convert the ONNX model to an OM model and perform inference. For details, see the ATC tool guide or use other conversion tools.

Quantization Procedure of the Static Shape Model (ResNet-50 as an Example)

This sample uses ResNet-50 as an example. You can obtain the ImageNet dataset by referring to section "Dataset Preparation" in the [README](https://gitee.com/ascend/ModelZoo-PyTorch/tree/master/ACL_PyTorch/built-in/cv/Resnet50_Pytorch_Infer#%E5%87%86%E5%A4%87%E6%95%B0%E6%8D%AE%E9%9B%86) and export the ONNX file by referring to section "Model Inference".

Create a quantization script **resnet50_quant.py** of the model, modify the **resnet50_quant.py** file, and import the following sample code:

```python
from msmodelslim.onnx.post_training_quant import QuantConfig, run_quantize  # Import the post_training_quant quantization API.
from msmodelslim.onnx.post_training_quant.label_free.preprocess_func import preprocess_func_imagenet  # Import the preprocessing function preprocess_func_imagenet that is preconfigured for the ImageNet dataset.
from msmodelslim import set_logger_level  # (Optional) Import the log configuration API.
set_logger_level("info") # (Optional) Set the log output level. If the log output level is set to info, the quantization tuning log information will be displayed on the screen after the quantization task is started.

# You need to prepare a small batch of calibration dataset, read the dataset, preprocess the data, and save the data to calib_data.
def custom_read_data():
    calib_data = preprocess_func_imagenet("./data_path/") # Call the dataset preprocessing function. Set the path based on the actual dataset path. If this preprocessing function is not used, configure the path by referring to the data preprocessing.
    return calib_data
calib_data = custom_read_data()

quant_config = QuantConfig(calib_data = calib_data, amp_num = 5) # Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance.

input_model_path = "./resnet50_official.onnx" # Configure the input path of the model to be quantized. Change it as required.
output_model_path = "./resnet50_official_quant.onnx" # Configure the name and output path of the quantized model. Change it as required.

run_quantize(input_model_path,output_model_path,quant_config) # Use the run_quantize API to perform quantization, and configure the paths and names of the model to be quantized and the quantized model.
```

Start the model quantization and tuning task and obtain a quantized model from the specified output directory.

python3 resnet50_quant.py

For details about how to convert the quantized ONNX model into an OM model and verify the accuracy, see section "Model Inference" in the [README](https://gitee.com/ascend/ModelZoo-PyTorch/tree/master/ACL_PyTorch/built-in/cv/Resnet50_Pytorch_Infer#%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86).

Quantization Procedure of the Dynamic Shape Model (YOLOv5m as an Example)

This sample uses YOLOv5m as an example. Export the ONNX file of the dynamic-shape model by referring to section "Model Inference" in the corresponding [README](https://gitee.com/ascend/ModelZoo-PyTorch/tree/master/ACL_PyTorch/built-in/cv/Resnet50_Pytorch_Infer#%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86).

Create the quantization script **yolov5m_quant.py** of the model, modify the **yolov5m_quant.py** file, and import the following sample code:

```python
from msmodelslim.onnx.post_training_quant import QuantConfig, run_quantize  # Import the post_training_quant quantization API.
from msmodelslim import set_logger_level  # (Optional) Import the log configuration API.
set_logger_level("info") # (Optional) Set the log output level. If the log output level is set to info, the quantization tuning log information will be displayed on the screen after the quantization task is started.

# You need to prepare a small calibration dataset, read the dataset, preprocess the data, and save the data to calib_data. If the current configuration example is empty, calibration data is randomly generated.
def custom_read_data():
    calib_data = []
    # Read the dataset, preprocess the data, and save the data to calib_data.
    return calib_data
calib_data = custom_read_data()

quant_config = QuantConfig(calib_data = calib_data, amp_num = 5, is_dynamic_shape = True, input_shape = [[1,3,640,640]]) # uses the QuantConfig API to configure quantization parameters and returns a quantization configuration instance. In this example, the is_dynamic_shape and input_shape parameters must be configured in the dynamic shape scenario.

input_model_path = "./yolov5m.onnx" # Configure the input path of the model to be quantized. Change it as required.
output_model_path = "./yolov5m_quant.onnx" # Configure the name and output path of the quantized model. Change it as required.

run_quantize(input_model_path,output_model_path,quant_config) # Use the run_quantize API to perform quantization, and configure the paths and names of the model to be quantized and the quantized model.
```

Start the model quantization and tuning task and obtain a quantized model from the specified output directory.
```
python3 yolov5m_quant.py
```
For details about how to convert the quantized ONNX model into an OM model and verify the accuracy, see section "Model Inference" in the [README](https://gitee.com/ascend/ModelZoo-PyTorch/tree/master/ACL_PyTorch/built-in/cv/Resnet50_Pytorch_Infer#%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86).

Data preprocessing

When the post_training_quant API is used to configure label-free quantization, you need to prepare a small calibration dataset, read the dataset for data preprocessing, and return the preprocessed calibration data for quantization. Currently, you can use either the dataset preprocessing function preconfigured in the msModelSlim tool or prepare your own calibration data.

Method 1: The msModelSlim tool provides the preprocess_func_imagenet and preprocess_func_coco functions to preprocess the ImageNet and COCO datasets. For details, see the corresponding API calling example.

Method 2: Prepare a calibration dataset and return the calibration data for quantization configuration. For details about the configuration requirements, see the calib_data parameter of QuantConfig. The following uses a single image as an example:

```python
import cv2
import numpy as np
import torch
import torch_npu   # Skip this step if quantization is performed on the CPU.
...

calib_data = []
    image = cv2.imdecode(np.fromfile("./random_image.jpg", dtype=np.uint8), 1) # Set the path to the actual dataset path.
    image = cv2.resize(image, (640, 640), interpolation=cv2.INTER_CUBIC)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(image).permute(2, 0, 1) / 255
    image = image.unsqueeze(0)
    calib_data.append([np.array(image)])
```

### Verified Models

Currently, PTQ is supported for models including but not limited to those listed in Table 1 and Table 2.

[Table 1 Verified models (Atlas A2 training products/Atlas 800I A2 inference products/A200I A2 Box heterogeneous components or Atlas inference products)](onnx/onnx_verification_table_1.xlsx)

[Table 2 Verified models (Atlas 200/500 A2 inference products)](onnx/onnx_verification_table_2.xlsx)

## PTQ (MindSpore)

### Overview
During PTQ, you need to provide a trained weight file and a small batch of calibration datasets to calibrate quantization factors and call APIs for model tuning. Currently, only quantization of models under the MindSpore framework is supported. During model quantization, you can manually configure parameters and use some data to calibrate the model to obtain a quantized model.

### Preparations
Install the msModelSlim tool. For details, see the msModelSlim Tool Installation Guide.

### Function Description
1. Prepare a pre-trained model and dataset. This example uses the ResNet-50 model as an example. You can obtain the model definition script and download the required dataset by referring to [README](https://gitee.com/mindspore/models/blob/master/official/cv/ResNet/README_CN.md). The CIFAR-10 dataset is used as an example. You can set data_path and checkpoint_file_path in the config/resnet50_cifar10_config.yaml file and modify the eval.py file.

2. Create the model quantization script resnet50_quant.py, copy the content of eval.py to the file, and delete the code for defining the loss, defining the metric, and calculating the metric in the eval_net() function. Retain the following code related to model initialization and weight loading:

The configuration items to be modified are as follows:
- **config.data_path**: dataset path
- **config.batch_size**: batch size
- **config.eval_image_size**: image size for evaluation
- **config.class_num**: number of classes
- **config.checkpoint_file_path**: path of the pre-trained weight file.

```python
target = config.device_target
# init context
ms.set_context(mode=ms.GRAPH_MODE, device_target=target, save_graphs=False)
if target == "Ascend":
    device_id = int(os.getenv('DEVICE_ID'))
    ms.set_context(device_id=device_id)
# create dataset
dataset = create_dataset(dataset_path=config.data_path, do_train=False, batch_size=config.batch_size,
                            eval_image_size=config.eval_image_size,
                            target=target)
# define net
model = resnet(class_num=config.class_num)
# load checkpoint
param_dict = ms.load_checkpoint(config.checkpoint_file_path)
ms.load_param_into_net(model, param_dict)
model.set_train(False)
```

3. Import the quantization API to resnet50_quant.py.
```
from msmodelslim.mindspore.quant.ptq_quant.quantize_model import quantize_model
from msmodelslim.mindspore.quant.ptq_quant.create_config import create_quant_config
from msmodelslim.mindspore.quant.ptq_quant.save_model import save_model
```

4. (Optional) Adjust the log output level. After the tuning task is started, the quantization tuning log information is displayed.
```
import logging
logging.getLogger().setLevel(logging.INFO)    # Set this field as required.
```

5. Prepare a pre-trained model.
The current script already contains the code for loading the pre-trained model, so you can skip this step. For other models, configure their scripts as follows:
```
model = get_user_network() # Load the model structure and return the model instance.
load_checkpoint(ckpt_file_path, model)    # Load pre-trained model parameters. Set this field as required.
```

6. Use the **create_quant_config** API to generate a configuration file.
```
config_file = "./quant_config.json"    # Path and name of the quantization configuration file to be generated. Set this field as required.
create_quant_config(config_file, model)
```

7. Use the **quantize_model** API to modify the original model and insert the quantization operator. The shape of **input_data** must be the same as that of the input to the pre-trained model.
```
import mindspore as ms
from mindspore import dtype as mstype
input_data = ms.Tensor(np.random.uniform(size=[256, 3, 224, 224]), dtype=mstype.float32)    # Set this field as required.
model_calibrate = quantize_model(config_file, model, input_data)    # Quantized model generated by calling the **quantize_model** API
```

8. Calibrate the quantized model. A small number of datasets are used for forward propagation to calibrate the parameters in the quantization operator, thereby improving the accuracy after quantization.
```
for i, data in enumerate(dataset.create_dict_iterator(num_epochs=1)):
    model(data['image'])
    if i >= 2:
        break
```

9. Use the **save_model** API to save the quantized model.
```
file_name = "./quantized_model"    # Specify the path and file name for saving the quantified model.
save_model(file_name, model_calibrate, input_data, file_format="AIR")    # Configure the format of the quantized model as required.
```

10. Start the model quantization and tuning task and obtain a quantized model from the directory specified in step 9.
```
python3 resnet50_quant.py
```

## QAT

### Overview

This technique can reduce model size and speed up inference by retraining a model. Currently, the CNN model of the PyTorch framework can be quantized and saved as an .onnx file. During the quantization, you need to provide a model and dataset and call APIs to tune the model quantization.

### Preparations

Install the msModelSlim tool. For details, see [msModelSlim Tool Installation Guide] (../../getting_started/install_guide.md).
Before performing QAT, install related dependencies.
If you run the following command as a non-root user, add --user to the end of the command, for example, pip3 install onnx --user.

### Function Description
### Procedure

1. Prepare a model, training script, and dataset. The following uses ResNet-50 and ImageNet of the PyTorch framework as examples.

2. Edit the training script **pytorch_resnet50_apex.py** and import the following APIs:

3. Before the optimizer is initialized, call the qsin_qat function to replace the quantized model with the output model of qsin_qat. For details, see QatConfig and qsin_qat. In addition, you need to save the CKPT file of the fake-quantized model weight in the training code, which will be used when the quantized ONNX model is exported.
```
quant_config = QatConfig(grad_scale=0.001)
quant_logger = get_logger()
model = qsin_qat(model, quant_config, quant_logger).to(model.device) # Set the model instance to be quantized, quantization configuration, and quantization output log based on the actual situation. Note that the model must be deployed on the NPU according to the original training process.
```

4. Execute **train_full_1p.sh** to start the single-card training job.
```
bash ./test/train_full_1p.sh --data_path=/datasets/imagenet  # Set the dataset path as required.
```

5. Export the quantized ONNX model. After the CKPT file of the fake-quantized model weight is saved, create the quant_deploy.py file, add the following code to the file, and call the save_qsin_qat_model function. For details, see save_qsin_qat_model.
```
import argparse
import os
import torch
from ascend_utils.common.security.pytorch import safe_torch_load
import models.image_classification.resnet as nvmodels

# Initialize the model.
parser = argparse.ArgumentParser(description='PyTorch ImageNet Training')
parser.add_argument('-b', '--batch-size', default=1, type=int,
                    metavar='N',
                    help='onnx bs')
parser.add_argument('--pretrained', default="./org_model_best.pth.tar", type=str,
                    help='use pre-trained model')
parser.add_argument('--quant_ckpt', default="./checkpoint_77.244_asym.pth.tar", type=str,
                    help='use pre-trained model')

args = parser.parse_args()

model = nvmodels.build_resnet("resnet50", "classic", is_training=False)
pretrained_dict = safe_torch_load(args.pretrained, map_location='cpu')["state_dict"]
model.load_state_dict(pretrained_dict, strict=False)
#Save the quantized ONNX model.
from msmodelslim.pytorch.quant.qat_tools import save_qsin_qat_model
#Set the name of the exported model file (the file name extension must be .onnx), input shape, fake-quantized model weight, and ONNX input name based on the actual situation.
save_onnx_name='./resnet50.onnx'
dummy_input = torch.ones([args.batch_size, 3, 224, 224]).type(torch.float32)
saved_ckpt = args.quant_ckpt
input_names=['input1']
save_qsin_qat_model(model, save_onnx_name, dummy_input, saved_ckpt, input_names)  
```

6. Run the quantization script to generate the quantized ONNX model.
```
python3 quant_deploy.py
```
