# ParetoQ in msmodelslim

This directory contains the ParetoQ (LSQ-based weight fake-quant) implementation migrated from MindSpeed.

## 1. Install

Install `msmodelslim` in editable mode:

```bash
cd /data/yhw/msmodelslim
pip install -e .
```

If you run ParetoQ with Megatron/MindSpeed patching, make sure your runtime also has:

- `megatron-core`
- `mindspeed`
- `mindspeed_llm`

## 2. One-click training via `mindspeed_qat_train_v1`

For delegated MindSpeed QAT training via one command, use:

- `apiversion: mindspeed_qat_train_v1`
- config template: `test/smoke/configs/qwen3_4b_paretoq_train.yaml`
- command:
  - `msmodelslim quant --config_path <train_yaml> --model_path <model_dir> --save_path <save_dir> --device npu:0,1,...`

## 3. Optional direct integration helper

For MindSpeed feature-based integration, `register_paretoq_patches` is available:

- `msmodelslim.pytorch.mindspeed_adapter.register_paretoq_patches`

It registers:

- TP linear patch (`ColumnParallelLinear`, `RowParallelLinear`)
- MoE overlap linear patch (`SEColumnParallelLinear`, `SERowParallelLinear`)
- checkpoint load wrapper for missing `weight_clip_val`

## 4. Code layout

- `ops.py`: autograd fake-quant ops
- `weight_quant.py`: fake-quant dispatch and clip initialization
- `linear.py`: HF-style `QuantizeLinear`
- `parallel_linear.py`: Megatron/MindSpeed TP/MoE adapters
- `checkpoint.py`: missing `weight_clip_val` load compatibility
- `config.py`: args/runtime config resolution for ParetoQ

