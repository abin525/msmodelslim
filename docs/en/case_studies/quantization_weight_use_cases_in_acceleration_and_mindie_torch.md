# Usage Case of W8A8 Quantized Weights in the Acceleration Library Scenario

## Overview
Relationship between the quantization tool and MindIE: msmodelslim is used as a quantization tool to provide quantization capabilities, and the MindIE acceleration library can call the quantized weights for inference.

## Preparation
Install MindIE by referring to the MindIE Installation Guide (https://www.hiascend.com/document/detail/zh/mindie/10RC3/envdeployment/instg/mindie_instg_0001.html) and configure MindIE LLM by referring to the section "Configuring MindIE > Configuring MindIE LLM" in the MindIE Installation Guide.

Install the msModelSlim tool. For details, see the msModelSlim Tool Installation Guide.

## Quantized weight generation

  The following uses Llama2-13b-hf as an example.

  (1) Prepare a model weight data.
```
├── config.json
├── model-00001-of-00003.safetensors
├── model-00002-of-00003.safetensors
├── model-00003-of-00003.safetensors
├── model.safetensors.index.json
├── pytorch_model-00001-of-00006.bin
├── ...
├── pytorch_model-00006-of-00006.bin
├── pytorch_model.bin.index.json
├── special_tokens_map.json
├── tokenizer_config.json
├── tokenizer.json
├── tokenizer.model
```

  (2) Run the following command to generate W8A8 quantized weights:
```
# Go to the path of the acceleration library.
cd ${ATB_SPEED_HOME_PATH}
# Run the script to generate quantized weights.
bash examples/models/llama/generate_quant_weight.sh -src {Floating-point weight path } -dst {W8A8 Quantized weight save path } -type llama2_13b_w8a8

# The preceding command is used to generate Llama2-13b-hf W8A8 weights. The parameter settings vary according to models. For details, see the README file of the model.
# The **config.json** file of W8A8-quantized weights must contain the **quantize** field whose value is **w8a8**.
# In addition to calling the msmodelslim quantization tool to generate weights and weight description, the MindIE quantization script also copies the tokenizer file and copies and modifies the config.json file to the path for saving quantized weights.
```

  (3) Directory structure of the quantized weights:
```
├─ config.json
├─ quant_model_weight_w8a8.safetensors
├─ quant_model_description_w8a8.json
├─ tokenizer_config.json
├─ tokenizer.json
└─ tokenizer.model
```
Quantization outputs: the weight file **quant_model_weight_w8a8.safetensors** and the weight description file **quant_model_description_w8a8.json**.

Other files in the directory are configuration files required for inference. The files vary depending on the model.

In the safetensors, data is stored in dictionary format, including two parts: quantized weights and floating-point weights that are not quantized. The key of the quantized weight is named in the following format: name of the linear layer + name of the corresponding weight.

The following shows part of the quantized weight file quant_model_weight_w8a8.safetensors:

```
{
  "model.embed_tokens.weight": tensor([...]),
  "model.layers.0.self_attn.q_proj.weight": tensor([...]),
  "model.layers.0.self_attn.q_proj.input_scale": tensor([...]),
  "model.layers.0.self_attn.q_proj.input_offset": tensor([...]),
  "model.layers.0.self_attn.q_proj.quant_bias": tensor([...]),
  "model.layers.0.self_attn.q_proj.deq_scale": tensor([...]),
  "model.layers.0.self_attn.k_proj.weight": tensor([...]),
 ...
}
```
The following shows part of the content in the weight description file **quant_model_description_w8a8.json**:

```
{
  The overall quantization type of "model_quant_type": "W8A8", # is W8A8.
  Weight of "model.embed_tokens.weight": "FLOAT", # from the original FP model embed_tokens.
  Quantized weight of the new layer 0 self_attn.q_proj in "model.layers.0.self_attn.q_proj.weight": "W8A8", # quantization.
  Input scale of the new layer 0 self_attn.q_proj in "model.layers.0.self_attn.q_proj.input_scale": "W8A8", # quantization.
  Input offset of the new layer 0 self_attn.q_proj in "model.layers.0.self_attn.q_proj.input_offset": "W8A8", # quantization.
  Quantized bias of the new layer 0 self_attn.q_proj in "model.layers.0.self_attn.q_proj.quant_bias": "W8A8", # quantization.
  Dequantized scale of the new layer 0 self_attn.q_proj in "model.layers.0.self_attn.q_proj.deq_scale": "W8A8", # quantization.
  Quantized weight of the new layer 0 self_attn.k_proj in "model.layers.0.self_attn.k_proj.weight": "W8A8", # quantization.
 ...
}
```

3. Run inference.
The following uses Llama2-13b-hf as an example. You can run the following command to perform a dialog test, with the inference content being "What's deep learning". For details, see the Ascend community development guide at https://www.hiascend.com/document/detail/zh/mindie/10RC3/mindiellm/llmdev/mindie_llm0281.html.

```
# Go to the path of the acceleration library.
cd ${ATB_SPEED_HOME_PATH}
# Run the inference script.
bash examples/models/llama/run_pa.sh {W8A8 Quantized weight path} 20
# Parameter 20 indicates the maximum length of the inference result.
```

Expected inference result:

```
Question: "What's deep learning"
Answer: Deep learning is a subset of machine learning that uses artificial neural networks to learn from data.
```
