# MindSpeed Adapter

## Overview
The original llm_ptq module supports quantization and compression of foundation models based on the Transformers framework. This module provides a quantization adapter for the ModelLink model, which can directly quantize the MindSpeed-LLM model.

## Preparations
- This feature is supported only by the following products.
    - Atlas training series products
    - Atlas A2 training products/Atlas 800I A2 inference products/A200I A2 Box heterogeneous components.

- Install the msModelSlim tool. For details, see the msModelSlim Tool Installation Guide (../../getting_started/install_guide.md).
- You have installed the following dependencies.
  If you run the following commands as a non-root user, add --user to the end of each command, for example, pip3 install onnx --user.
```
pip3 install numpy==1.25.2
pip3 install transformers       # The version must be 4.29.1 or later. For the LLaMA model, the 4.29.1 version must be installed.
pip3 install accelerate==0.21.0 # If you need to use the NPU multi-card parallel mode to quantize the model, the version must be 0.28.0 or later.
pip3 install tqdm==4.66.1
```
- Install the MindSpeed-LLM library. For details, see the https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/pytorch/install_guide.md.

## Function Description

## Function constraint
Currently, the model adapter has been verified to support only the w8a8 quantization and the m3 and m5 algorithms of the abnormal value suppression module. Only the NPU can be used for quantization. The CPU is not supported.

## Quantization procedure (using llama2-7b legacy as an example)
1. Obtain the open source weights and convert them into a model supported by MindSpeed-LLM. You can use the MindSpeed-LLM weight conversion script (https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/convert_ckpt.py) and https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/docs/pytorch/solutions/checkpoint/checkpoint_convert.md for details.
```
python convert_ckpt.py \
    --model-type GPT \
    --load-model-type hf \
    --save-model-type mg \
    --target-tensor-parallel-size 1 \
    --target-pipeline-parallel-size 1 \
    --load-dir ./model_from_hf/llama-2-7b-hf/ \
    --save-dir ./model_weights/llama-2-legacy/ \
    --tokenizer-model ./model_from_hf/llama-2-7b-hf/tokenizer.model \
    --model-type-hf llama2
```
2. Design the quantization function. The following uses w8a8 as an example:
```
def quant(model):
    # Prepare the calibration data. Modify the data based on the actual situation. Skip this step in W8A16 Label-Free mode.
    dataset_calib = [ ["Where is the capital of China?"],
                ["Please write a poem: "],
                ["How can I learn Python?"]]

    from msmodelslim.pytorch.mindspeed_adapter import ModelAdapter, CalibratorAdapter, Linear # Import the quantization configuration API.
    from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import QuantConfig
    #Convert the model to adapt to mindspeed-llm.
    model = ModelAdapter(model)
    # Configure the rollback layer. The following uses mlp.dense_4h_to_h as an example.
    disable_names = []
    from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear
    for name, mod in model.named_modules():
        if isinstance(mod, Linear) and "mlp.dense_4h_to_h" in name:
            disable_names.append(name)
    # Quantization configuration. Modify it based on the actual situation.
    # Use the QuantConfig API to configure quantization parameters and return the quantization configuration instance.
    quant_config = QuantConfig(
        w_bit=8,  
        a_bit=8,         
        disable_names=disable_names, 
        dev_type='npu', # When quantization is performed on the CPU, set dev_type='cpu' and cancel the configuration of dev_id=model.device.index.
        mm_tensor=False
    )  
    #Use the CalibratorAdapter API, input the loaded original model, quantization configuration, and calibration data, and define the calibration.
    calibrator = CalibratorAdapter(model, quant_config, calib_data=dataset_calib, disable_level='L0')  
    calibrator.run() # Use run() to perform quantization.
    calibrator.save('./quant_weight', save_type=[ 'numpy', 'safe_tensor']) # Use save() to save the model quantization parameters. Change the path as required.
    print('Save quant weight success!')
```

3. Insert the preceding quantization function into the inference script. The following uses the built-in inference accuracy test script [evaluation.py](https://gitcode.com/Ascend/MindSpeed-LLM/blob/master/evaluation.py) of MindSpeed-LLM as an example to describe how to insert the quantization function into the main function. If `trust_remote_code` is set to `True`, the code file in the floating-point model weights may be executed. Ensure that the floating-point model is from a secure and reliable source.
```
 ...
def main():
    initialize_megatron(extra_args_provider=add_text_generate_args,
                        args_defaults={'no_load_rng': True,
                                       'no_load_optim': True})
    args = get_args()
    model = MegatronModuleForCausalLM.from_pretrained(
        model_provider=model_provider,
        pretrained_model_name_or_path=args.load, 
        local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name_or_path, trust_remote_code=True, local_files_only=True)
    quant(model) # Insert the written quantization function.
    rank = dist.get_rank()
    if 'mmlu' in args.task:
        a = time.time()
        mmlu(args, LLMChat(args, model, tokenizer))
        if rank == 0:
            logger.info(f'MMLU Running Time:, {time.time() - a}')
 ...

```

4. Modify the MindSpeed-LLM inference script evaluate_llama2_7B_ptd.sh to perform the preceding quantization. The following uses legacy startup as an example. Modify the script model path.
```
 ...
 TOKENIZER_PATH=./model_from_hf/llama-2-7b-hf/ #huggingface open source model path
 CHECKPOINT=./model_weights/llama-2-legacy/ # Path of the converted weight file.
 ...
 python -m torch.distributed.launch $DISTRIBUTED_ARGS evaluation.py   \
 ...
 --tensor-model-parallel-size 1  \
 --pipeline-model-parallel-size 1  \
 --padded-vocab-size 32000 \ # Set the model parameters based on the model.
 ...
```
5. Run the inference script to complete quantization and verify the pseudo-quantization accuracy.
```
bash examples/legacy/llama2/evaluate_llama2_7B_ptd.sh
```
