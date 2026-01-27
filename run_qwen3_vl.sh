pip install -e .   # 使 config.ini 的 entry_points 生效

msmodelslim quant \
  --model_path /path/to/Qwen3-VL-4B-Instruct \
  --save_path /path/to/qwen3_vl_4b_w8a8_mindie_weights \
  --device npu \
  --model_type Qwen3-VL-4B-Instruct \
  --config_path ./msmodelslim/lab_practice/qwen3_vl/qwen3_vl_4b_w8a8_mindie.yaml \
  --trust_remote_code True