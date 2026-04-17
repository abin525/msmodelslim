# Pseudo-quantization accuracy test tool

## Precision Tool

### Overview

The Precision Tool is a pseudo-quantization accuracy test tool, which is used to test the accuracy in the torch_npu path.

### Preparations

1. Install the CANN package. Install the Ascend AI inference driver, firmware, and CANN package in the operating environment. For details, see the Ascend documentation (https://www.hiascend.com/zh/document).
2. Set Python environment variables.
```bash
# work_dir is the project working directory, that is, the root directory of the msmodelslim project.
# For example, if the project path is /home/user/projects/msit/msmodelslim, the value of work_dir is /home/user/projects.
export PYTHONPATH=${work_dir}/msmodelslim:$PYTHONPATH
```
(Optional) If you need to use multiple NPUs for parallel accuracy tests, disable the NPU virtual memory and set the used NPUs.
```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False # Disable the NPU virtual memory.
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 # Specify the NPU cards to be used.
```
3. Write a test script. Example:
```python
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
from precision_tool import PrecisionTest
import torch

if __name__ == '__main__':
    model_path = "meta-llama/Llama-2-7b-chat-hf"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.float16, 
        device_map="auto", 
        use_safetensors=True, 
        local_files_only=True
        ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    precision_test = PrecisionTest(model, tokenizer, "truthfulqa", 1, "npu")
    precision_test.test()

```
### Function Description

### API Description
#### Instance creation API
```python
def __init__(self, model, tokenizer, dataset, batch_size, hardware_type,
             tokenizer_return_type_id=False, shot=5):
    """
    @param model:
        llm to run the test, should be an instance of transformers.PreTrainedModel
    @param dataset:
        dataset to test precision
    @param batch_size:
        batch_size to run inference
    @param hardware_type:
        currently only npu is supported
    @param tokenizer_return_type_id:
        tokenizer return token type id
    @param shot:
        shot to test precision
    """
```
Where:
  + model: model to be tested, which must be able to be loaded using the Transformers library.
  + tokenizer: tokenizer that matches the model.
  + dataset: dataset to be tested. Currently, BoolQ, HumanEval, MMLU, and TruthfulQA are supported.
  + hardware_type: Currently, only **npu** is supported.
  + tokenizer_return_type_id: When the API of the Bert type is input, the value must be True. You can determine the value based on the API running feedback.
  + shot: shot value used in the precision test. Currently, this parameter is valid only for the MMLU dataset.
#### Test result API
```python
def test(self):
```

### Usage
1. Download the dataset and modify it as follows:
```
|-- dataset
    |-- boolq
    |   `-- dev.jsonl
    |-- mmlu
    |   |-- possibly_contaminated_urls.txt
    |   |-- dev
    |   |-- test
    |   `-- val
    |-- truthfulqa
    |   `-- TruthfulQA.csv
    |-- humaneval
    |   `-- human-eval-v2-20210705.jsonl
```
Keep the folder name and structure consistent. 
Dataset download link:
```
https://storage.cloud.google.com/boolq/dev.jsonl
http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/humaneval.zip
http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mmlu.zip
https://github.com/sylinrl/TruthfulQA/blob/main/data/v0/TruthfulQA.csv
```
2. Place the dataset in the same path as precision_tool.py, as shown in the following figure. 
![Schematic diagram of the accuracy test dataset directory](./figures/[pytorch]accuracy_testing_dataset_directory_structure.png) 
3. If you want to test HumanEval, install https://github.com/openai/human-eval.
