#!/usr/bin/env bash

#rm -rf $PROJECT_PATH/output/llm_ptq_w4a16_pergroup_hqq
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
rm -rf /home/msmodelslim/smoke_test_output/output/llm_ptq_w4a16_pergroup_hqq
python run.py