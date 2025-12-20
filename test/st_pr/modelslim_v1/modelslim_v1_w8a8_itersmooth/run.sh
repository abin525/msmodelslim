#!/usr/bin/env bash

rm -rf ${OUTPUT_RESOURCE_PATH}/Qwen3-14B-w8a8-itersmooth

msmodelslim quant \
  --model_path ${MODEL_RESOURCE_PATH}/Qwen3-14B \
  --save_path ${OUTPUT_RESOURCE_PATH}/Qwen3-14B-w8a8-itersmooth \
  --device npu \
  --model_type Qwen3-14B \
  --config_path ./dense-w8a8-itersmooth-v1.yaml \
  --trust_remote_code True
