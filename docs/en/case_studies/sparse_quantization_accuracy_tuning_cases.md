# Sparse Quantization Accuracy Debugging Cases

## Overview
This document provides sample code for sparse quantization and introduces the tuning policies for sparse quantization.

## Preparation

The `precision_tool` tool is also used in the code example. For details about how to configure the tool, see [Accuracy Test Tool](../feature_guide/traditional_quantization_v0/foundation_model_compression.md#Accuracy Locating Method).

Install the msModelSlim tool. For details, see [msModelSlim Installation Guide](../getting_started/install_guide.md).

## Sample Code

```
import json
import torch
import argparse
import torch_npu # If you need to use the NPU for quantization,
from transformers import AutoTokenizer, AutoModelForCausalLM
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlierConfig, AntiOutlier
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig
from precision_tool.precision_tool import PrecisionTest # precision_tool is used to test the accuracy of fake-quantization.

def parse_args():
    parser = argparse.ArgumentParser(description="Sparse quant demo")
    parser.add_argument("--model_path", type=str, default="/path/to/model", help="The path to model float weights")
    parser.add_argument("--save_path", type=str, default="./path/to/save", help="The path to save quant weights")
    parser.add_argument("--device", type=str, default="npu:0", help="The device to execute quant process")
    parser.add_argument("--calib_dataset_path", type=str, default="/path/to/dataset", help="The path to calibrate dataset, eg. boolq")
    parser.add_argument("--calib_dataset_count", type=int, default=50, help="The count of data to do calibration")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size when run precision tool")
    parser.add_argument("--fraction", type=float, default=0.01, help="Fraction to control sparse ratio")
    parser.add_argument("--do_smooth", type=bool, default=True, help="Enable the antioutlier for lowbit sparse quant mode")
    parser.add_argument("--co_sparse", type=bool, default=False, help="Enable the co_sparse mode sparse quant mode")
    parser.add_argument("--is_lowbit", type=bool, default=True, help="Enable the lowbit sparse quant mode")
    parser.add_argument("--use_sigma", type=bool, default=False, help="Enable sigma antioutlier protection in the lowbit sparse quant mode")
    return parser.parse_args()

def test_generate_oneshot(tokenizer, model):
    test_prompt = "Where is the capital of China?"
    test_input = tokenizer(test_prompt, return_tensors="pt")
    print("model is inferring...")
    model.eval()
    generate_ids = model.generate(
        test_input.input_ids.to(f"npu:{model.device.index}"), 
        attention_mask=test_input.attention_mask.to(f"npu:{model.device.index}"), 
        max_new_tokens=SEQ_LEN_OUT
    )
    out_str = tokenizer.decode(generate_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    print(out_str)


args = parse_args()

SEQ_LEN_OUT = 100

# If the NPU is used for quantization, enable binary compilation to avoid online operator compilation.
torch.npu.set_compile_mode(jit_compile=False)
option = {}
option["NPU_FUZZY_COMPILE_BLACKLIST"] = "ReduceProd"
torch.npu.set_option(option)

"""
1. Import the related model.
"""
tokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path=args.model_path,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path=args.model_path, 
    local_files_only=True,
    torch_dtype=torch.float16, 
    device_map=args.device)

"""
2. (Optional) Measure the floating-point precision of the original model in the dataset. (In this example, boolq is selected.)
"""
# precision_test = PrecisionTest(model, tokenizer, "boolq", args.batch_size, "npu")
# precision_test.test()

print("testing float weights...")
test_generate_oneshot(tokenizer, model)

"""
3. Obtain calibration data.
"""
def build_prompt(title, text, passage):
    prompt = f"{title} -- {passage}\nQuestion:{text}?\nAnswer:"
    return prompt

# The generated input must be consistent with that of the model. Otherwise, an error is reported.
def get_calib_dataset(tokenizer, calib_list, device):
    calib_dataset = []
    for calib_data in calib_list:
        inputs = tokenizer(calib_data, return_tensors='pt')
        calib_dataset.append([inputs.data['input_ids'].to(device), inputs.data['attention_mask'].to(device)])     
    return calib_dataset

calib_set = [] # Initialize it as an empty list. The corresponding calibration data will be read from the calibration dataset file and appended to the list.
# Generate calibration data from the calibration dataset folder.
with open(args.calib_dataset_path, encoding="utf-8") as file:
    i = 0
    for line in file:
        if i == args.calib_dataset_count:
            break
        data = json.loads(line) # Convert the string into a dictionary.
        calib_set.append(build_prompt(data["title"], data["question"], data["passage"]))
        i += 1

dataset_calib = get_calib_dataset(tokenizer, calib_set, device=args.device)

"""
4. Setting the rollback layers
"""
"""
Some quantized layers have great impact on the accuracy. Therefore, these layers need to use floating-point weights for computation. The disable_names parameter specifies the layers to be rolled back.
"""
disable_names = [f"model.layers.{i}.mlp.down_proj" for i in range(model.config.num_hidden_layers)]

"""
5. Perform PTQ calibration and store quantization parameters for deployment.
"""
quant_config = QuantConfig(
    a_bit=8,
    w_bit=4, # w_bit=4 a_bit=8 indicates that sparse quantization is enabled.
    disable_names=disable_names, # Rollback layer configuration
    dev_type='npu', # Device for running quantization.
    dev_id=model.device.index, # ID of the device for running quantization. This parameter is required when the NPU or CUDA is used.
    is_lowbit=args.is_lowbit, # Enable the low-bit mode.
    co_sparse=args.co_sparse, # Enable the co_sparse mode.
    fraction=args.fraction, # Control the sparsity rate.
    do_smooth=args.do_smooth, # If True, outlier suppression in low-bit mode can be enabled.
    use_sigma=args.use_sigma, # If True, outlier protection based on Gaussian distribution in low-bit mode can be enabled.
)

calibrator = Calibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0') # disable_level: Automatically rolls back n linear layers.
calibrator.run() # Perform PTQ calibration.
calibrator.save(args.save_path, save_type=["safe_tensor"]) # "safe_tensor" corresponds to the weights in the safetensors format.

"""
6. (Optional) Perform fake-quantization to verify one round of inference. You can run a round of dialog to quickly determine whether obvious accuracy exceptions occur, such as garbled characters.
"""
print("testing quantized weights...")
test_generate_oneshot(tokenizer, model)

"""
7. (Optional) Test the accuracy of the fake-quantized model on the dataset. (In this example, boolq is selected.) It takes a long time to run the fake-quantized model on the dataset for verification.
"""
precision_test = PrecisionTest(model, tokenizer, "boolq", args.batch_size, "npu")
precision_test.test()
```

# msModelSlim Sparse Quantization Accuracy Debugging Guide

## Basic Accuracy Tuning Policies

The basic accuracy tuning policies of sparse quantization are the same as those of other quantization modes provided by msModelSlim. The policies are as follows: **adjusting the calibration dataset**, **suppressing outliers**, and **adding a fallback layer**.

### Adjusting the calibration dataset

You can adjust the calibration dataset from the **quantity** and **quality** dimensions.

**The quality of the calibration dataset should be able to fully represent the dataset that the quantized model will face.** You are advised to use the test dataset as the calibration dataset for quantization. For example, if the target dataset is boolq, you can randomly select some samples as the calibration dataset. If there are multiple test datasets, you can extract several samples from each dataset to form the calibration dataset.

**The number of calibration dataset samples can improve the calibration accuracy to some extent.** However, this improvement is limited. After the number of samples reaches a certain value, the calibration accuracy will not be improved. Therefore, you are advised to use 20 to 50 samples as the calibration dataset.

### Suppressing outliers

Suppressing outliers can improve the quantization accuracy. In sparse quantization, there are two outlier suppression modes.

#### Low-bit outlier suppression

In low-bit mode (see [Sparse Mode] (#sparse-mode)), you can enable the built-in outlier suppression method of this mode by setting `do_smooth=True` in QuantConfig. This method contains an automatic tuning mechanism, and therefore, **the effect is slightly better than that of the AntiOutlier module. Therefore, you are advised to use this method preferentially**.

#### AntiOutlier

You can use the independent outlier suppression module AntiOutlier to suppress outliers in the model.

**For sparse quantization, the main difficulty lies in weight quantization. Therefore, you are advised to use the AWQ outlier suppression algorithm**, which has a better effect on requantization. You can specify the `anti_method=m3` parameter in AntiOutlierConfig.

### Adding a rollback layer

After some layers are quantized, the accuracy of the entire model may be greatly reduced. For such layers, **you can choose not to quantize them, which is called a rollback layer**.

#### Manual rollback

The selection of rollback layers usually depends on experience. For example, in the Llama model, the down layer in the MLP is usually rolled back. You can manually control the layers to be rolled back by specifying the `disable_names` parameter in `QuantConfig`.

#### Automatic rollback

The quantization tool also provides the automatic rollback function. You can specify the `disable_level` parameter in `Calibrator` to control the number of layers to be automatically rolled back. For example, if `disable_level='L5'` is set, the quantization tool will roll back a maximum of five layers (the number of layers to be rolled back may be less than five, depending on the specific model and input, and the layers specified by disable_names are not included).

Currently, there is no effective algorithm for determining the quantization loss. Therefore, this function cannot ensure positive benefits. You are advised to adjust the settings.

## Unique Tuning Parameters

In addition to the basic accuracy tuning policies, there are some **unique tuning parameters for sparse quantization**.

### Sparse mode

You can specify `use_sigma=True` in `QuantConfig`.

Currently, the tool provides two sparse quantization modes, which correspond to two different algorithm backends.

**Note that the two sparse modes are mutually exclusive. You can only select one of them.**

#### Low-bit sparse mode

You can specify the low-bit sparse mode by setting `is_lowbit=True` in `QuantConfig`.

#### Co-sparse mode

You can set the `co_sparse=True` parameter in `QuantConfig` to use the co_sparse sparse mode.

#### How to Choose

If the outlier suppression function is required, you are advised to use the lowbit sparse mode. In this mode, the lowbit outlier suppression function (see #Lowbit Outlier Suppression) supports automatic tuning, which is slightly better than the co_sparse mode with the same configuration.

### Adjusting the Sparsity Rate

You can adjust the sparsity rate to optimize the accuracy.

For sparse quantization, the following principle applies: **Higher sparsity rate leads to lower accuracy but better performance. Conversely, lower sparsity rate leads to higher accuracy but poorer performance.**

Currently, the quantization tool provides two methods to adjust the sparsity rate.

**These two methods are mutually exclusive. You need to select either of them.**

#### fraction

You can adjust the sparsity rate by modifying the `fraction` parameter in `QuantConfig`.

This parameter is in a negative linear relationship with the sparsity rate.

**Therefore, increasing the fraction value will decrease the sparsity rate, thereby improving the model accuracy but decreasing the model performance. The opposite is also true.**

**You are advised to adjust this parameter within the range of 0.01 to 0.1.**

#### use_sigma + sigma_factor

You can enable the sparsity rate control based on the Gaussian distribution by setting the `use_sigma=True` parameter in `QuantConfig`. **This parameter is supported only in lowbit mode.**

After this function is enabled, the sparsity rate is no longer a fixed ratio, but is determined by the distribution of the weights to be quantized. You can adjust the sparsity rate by modifying the `sigma_factor` parameter in `QuantConfig`. **A smaller sigma_factor value indicates a lower sparsity rate and higher model accuracy. The opposite is also true.**
