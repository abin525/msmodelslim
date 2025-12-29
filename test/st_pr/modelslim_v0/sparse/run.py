# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import os
import torch.utils.data
from transformers import AutoTokenizer, AutoModel

from modelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator as SparseQuantCalibrator
from modelslim.pytorch.llm_ptq.llm_ptq_tools import QuantConfig as SparseQuantConfig

# -------------------------- 获取脚本自身所在目录（不受执行目录影响） --------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))

model_resource_path = os.environ.get("MODEL_RESOURCE_PATH")
if not model_resource_path:
    raise Exception("获取不到模型路径，请先检查环境变量 MODEL_RESOURCE_PATH")

fp16_path = os.path.join(model_resource_path, "chatglm2-6b")
save_path = os.path.join(script_dir, "output_sparse")
tokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path=fp16_path,
    trust_remote_code=True,
    local_files_only=True)

model = AutoModel.from_pretrained(
    pretrained_model_name_or_path=fp16_path,
    torch_dtype='auto',
    device_map='auto',
    trust_remote_code=True,
    local_files_only=True).eval()

calib_list = ["Where is the capital of China?",
              "Please make a poem:"]


def get_calib_dataset(tokenizers, calib_lists):
    calib_dataset = []
    for calib_data in calib_lists:
        inputs = tokenizers([calib_data], return_tensors='pt')
        print(inputs)
        calib_dataset.append([inputs.data['input_ids'].npu(), inputs.data['attention_mask'].npu()])
    return calib_dataset


dataset_calib = get_calib_dataset(tokenizer, calib_list)

w_bit = 4
fraction = 0.011
powerquant = False
mm_tensor = False

quant_config = SparseQuantConfig(w_bit=w_bit,
                                 disable_names=['transformer.encoder.layers.0.self_attention.query_key_value',
                                                'transformer.encoder.layers.0.self_attention.dense',
                                                'transformer.encoder.layers.0.mlp.dense_h_to_4h',
                                                'transformer.encoder.layers.0.mlp.dense_4h_to_h',
                                                'transformer.output_layer'],
                                 dev_type='cpu',
                                 act_method=3,
                                 pr=2.0,
                                 fraction=fraction,
                                 nonuniform=powerquant,
                                 mm_tensor=mm_tensor,
                                 co_sparse=True)

calibrator = SparseQuantCalibrator(model, quant_config, calib_data=dataset_calib, disable_level='L0')
calibrator.run(int_infer=False)
calibrator.save(save_path, save_type=["safe_tensor"])
print('Save quant weight success!')
