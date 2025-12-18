#!/usr/bin/env bash

msmodelslim quant \
  --model_path /home/msmodelslim/Qwen3-14B \
  --save_path /home/msmodelslim/smoke_test_output/Qwen3-14B-w8a8 \
  --device npu \
  --model_type Qwen3-14B \
  --quant_type w8a8 \
  --trust_remote_code True
