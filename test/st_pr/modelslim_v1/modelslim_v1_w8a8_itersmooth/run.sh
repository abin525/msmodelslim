#!/usr/bin/env bash

rm -rf /home/msmodelslim/smoke_test_output/Qwen3-14B-w8a8

msmodelslim quant \
  --model_path /data/msmodelslim/models/Qwen3-14B \
  --save_path /home/msmodelslim/smoke_test_output/Qwen3-14B-w8a8-itersmooth \
  --device npu \
  --model_type Qwen3-14B \
  --config_path ./dense-w8a8-itersmooth-v1.yaml \
  --trust_remote_code True
