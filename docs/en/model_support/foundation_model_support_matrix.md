# Foundation Model Support Matrix

**NOTE**
- Click the link in the Model Type column to go to the best practice page recommended by msModelSlim, which describes the quantization commands and configurations in detail.
- √ indicates that the quantization policy has been officially verified by msModelSlim, with complete functions and stable performance. You are advised to use this policy.
- \- indicates that the quantization policy has not been officially verified by msModelSlim. You can configure and try the policy as required, but the quantization effect and function stability cannot be guaranteed.
- The model name-quantization mode (such as w8a8s) combination marked with "One-click quantization" can be used to execute the following command to perform model quantization after installation. For details, see the [Installation](../getting_started/install_guide.md) and [One-click quantization](../feature_guide/quick_quantization_v1/usage.md) sections.
- As the Qwen series has released more powerful new versions, the Qwen1.5-14B/32B/72B models have exceeded the maintenance period. Therefore, the old models in this series will be sunset, and the quantization modes of the live-network versions will no longer be maintained.
```bash
msmodelslim quant --model_path ${MODEL_PATH} --save_path ${SAVE_PATH} --device npu --model_type ${ model name} --quant_type ${quantization mode} --trust_remote_code True
```
- For best practices that are not marked with "One-click quantization", read the best practice page of the corresponding model type and run the corresponding command in the subdirectory of the model type in the [example](https://gitcode.com/Ascend/msmodelslim/tree/master/example) directory, such as [DeepSeek](https://gitcode.com/Ascend/msmodelslim/tree/master/example/DeepSeek) and [Qwen3](https://gitcode.com/Ascend/msmodelslim/tree/master/example/Qwen).
## List of supported large language models

!!! info "Prompt"
    The following table contains a large amount of information. If the information is not completely displayed, you can **hold down the mouse wheel** or use the **scroll bar at the bottom** to scroll left or right.

<div class="custom-table">

<table>
  <thead>
    <tr>
      <th>Model Type</th>
      <th>Model Name</th>
      <th>Dependency Library</th>
      <th>w8a16<sup>1</sup></th>
      <th>w8a8</th>
      <th>w4a8</th>
      <th>w4a16</th>
      <th>w8a8c8<sup>2</sup></th>
      <th>w4a8c8<sup>2</sup></th>
      <th>w8a8s (sparse quantization)<sup>3</sup></th>
      <th>w16a16s (floating-point sparse quantization)<sup>3</sup></th>
      <th>w4a4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="9"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/DeepSeek/README.md">DeepSeek series</a></strong></td>
      <td>DeepSeek-V2-16B</td>
      <td>-</td>
      <td>√</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-V2-236B</td>
      <td>-</td>
      <td>√</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-Coder-33B</td>
      <td>-</td>
      <td>√</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-V3</td>
      <td>transformers==4.48.2</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-V3.1</td>
      <td>transformers==4.48.2</td>
      <td>-</td>
      <td>√</td>
      <td>√</td>
      <td>-</td>
      <td>√</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-V3.2-Exp</td>
      <td>transformers==4.48.2</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-V3.2</td>
      <td>transformers==4.48.2</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-R1</td>
      <td>transformers==4.48.2</td>
      <td>-</td>
      <td>√</td>
      <td>√</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-R1-0528</td>
      <td>transformers==4.48.2</td>
      <td>-</td>
      <td>√</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>√</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="6"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/DeepSeek/DeepSeek-R1-Distill/README.md">DeepSeek-R1-Distill series</a></strong></td>
      <td>DeepSeek-R1-Distill-Llama-8B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-R1-Distill-Llama-70B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-R1-Distill-Qwen-1.5B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-R1-Distill-Qwen-7B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-R1-Distill-Qwen-14B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>DeepSeek-R1-Distill-Qwen-32B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="3"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/Qwen/README.md">Qwen3 series </a></strong></td>
      <td>Qwen3-8B</td>
      <td>transformers==4.51.0</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen3-14B</td>
      <td>transformers==4.51.0</td>
      <td>-</td>
      <td>√ (one-click quantization, supported only by MindIE) <sup>4</sup></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen3-32B</td>
      <td>transformers==4.51.0</td>
      <td>-</td>
      <td>√ (one-click quantization, supported only by MindIE)</sup>4</sup></td>
      <td>-</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>√ (one-click quantization)</td>
      <td>√</td>
    </tr>
    <tr>
      <td rowspan="3"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/Qwen3-MOE/README.md">Qwen3-MOE series</a></strong></td>
      <td>Qwen3-30B-A3B</td>
      <td>transformers==4.51.0</td>
      <td>-</td>
      <td>√</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen3-235B-A22B</td>
      <td>transformers==4.51.0</td>
      <td>-</td>
      <td>√</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen3-Coder-480B-A35B</td>
      <td>transformers==4.51.0</td>
      <td>-</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="1"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/Qwen3-Next/README.md">Qwen3-Next series</a></strong></td>
      <td>Qwen3-Next-80B-A3B-Instruct</td>
      <td>transformers>=4.57.0</td>
      <td>-</td>
      <td>√ (one-click quantization, supported only by vLLM Ascend)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="5"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/Qwen/README.md">Qwen2.5 series </a></strong></td>
      <td>Qwen2.5-7B-Instruct</td>
      <td>-</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen2.5-14B-Instruct</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen2.5-32B-Instruct</td>
      <td>-</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen2.5-72B-Instruct</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen2.5-Coder-7B-Instruct</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="2"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/Qwen/README.md">Qwen2 series</a></strong></td>
      <td>Qwen2-7B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen2-72B</td>
      <td>-</td>
      <td>√</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="7"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/Qwen/README.md">Qwen series </a></strong></td>
      <td>Qwen-7B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen-14B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen-72B</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen1.5-14B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen1.5-32B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen1.5-72B</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen1.5-110B</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="1"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/Qwen/README.md">QwQ series </a></strong></td>
      <td>QwQ-32B</td>
      <td>-</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="1"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/GLM/README.md">GLM series </a></strong></td>
      <td>GLM-4-9B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="1"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/HunYuan/README.md">HunYuan series </a></strong></td>
      <td>Hunyuan-A52B-Instruct</td>
      <td>transformers>=4.48.2</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="1"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/InternLM2/README.md">InternLM series </a></strong></td>
      <td>InternLM2-20B</td>
      <td>-</td>
      <td>√</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="8"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/Llama/README.md">LLaMA series </a></strong></td>
      <td>LLaMA-33B</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>LLaMA-65B</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>LLaMA2-13B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>LLaMA2-7B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>LLaMA2-70B</td>
      <td>-</td>
      <td>√</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>LLaMA3-70B</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>LLaMA3.1-8B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>LLaMA3.1-70B</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr> 
  </tbody>
</table>

</div>

**Note:**
- <sup>1</sup> Only MindIE supports the w8a16 quantization mode.
- <sup>2</sup> Both kvcache quantization and fa3 quantization are included in c8. Both of them quantize the k and v caches in the LLM. Only MindIE supports the c8 quantization mode, including w8a8c8 and w4a8c8.
- <sup>3</sup> The compression feature works better with the decompression feature of the Atlas 300I Duo series. Only MindIE supports the sparse quantization mode, including w8a8s and w16a16s.
- <sup>4</sup> Only MindIE supports the best practice of using the PDMIX quantization solution. To use vllm-ascend to deploy a quantized model, see the [Qwen quantization case](https://gitcode.com/Ascend/msmodelslim/blob/master/example/Qwen/README.md) and specify the non-PDMIX quantization solution through config_path.

## Supported multimodal models

<div class="custom-table">

<table>
  <thead>
    <tr>
      <th>Model Type</th>
      <th>Model Name</th>
      <th>Dependency Library</th>
      <th>w8a8</th>
      <th>w8a8c8</th>
      <th>w8a8s (sparse quantization) <sup>1</sup></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/multimodal_vlm/Qwen3-VL/README.md">Qwen3-VL series</a></strong></td>
      <td>Qwen3-VL-4B-Instruct</td>
      <td>transformers==4.57.1</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen3-VL-8B-Instruct</td>
      <td>transformers==4.57.1</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
    </tr>
    <tr>
      <td>Qwen3-VL-32B-Instruct</td>
      <td>transformers==4.57.1</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="1"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/multimodal_vlm/Qwen3-VL-MoE/README.md">Qwen3-VL-MoE series </a></strong></td>
      <td>Qwen3-VL-235B-A22B</td>
      <td>transformers==4.57.1, flax</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="2"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/multimodal_vlm/Qwen2.5-VL/README.md">Qwen2.5-VL series </a></strong></td>
      <td>Qwen2.5-VL-7B</td>
      <td>transformers==4.49.0, qwen_vl_utils</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen2.5-VL-72B</td>
      <td>transformers==4.49.0, qwen_vl_utils</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="2"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/multimodal_vlm/Qwen2-VL/README.md">Qwen2-VL series </a></strong></td>
      <td>Qwen2-VL-7B</td>
      <td>transformers==4.46.0, qwen_vl_utils</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Qwen2-VL-72B</td>
      <td>transformers==4.46.0, qwen_vl_utils</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="1"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/multimodal_vlm/Qwen-VL/README.md">Qwen-VL series </a></strong></td>
      <td>Qwen-VL</td>
      <td>transformers-stream-generator</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="2"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/multimodal_vlm/InternVL2/README.md">InternVL2 series </a></strong></td>
      <td>InternVL2-8B</td>
      <td>transformers==4.46.0, timm, fastchat</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>InternVL2-40B</td>
      <td>transformers==4.46.0, timm, fastchat</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="1"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/multimodal_vlm/LLaVA/README.md">LLaVA series </a></strong></td>
      <td>LLaVA-1.5-7B</td>
      <td>transformers==4.37.2</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td rowspan="1"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/multimodal_vlm/GLM-4.1V/README.md">GLM-4.1V series </a></strong></td>
      <td>GLM-4.1V-9B-Thinking</td>
      <td>transformers==4.53.0</td>
      <td>-</td>
      <td>-</td>
      <td>√</td>
    </tr>
    <tr>
      <td rowspan="5"><strong><a href="https://gitcode.com/Ascend/msmodelslim/blob/master/example/multimodal_sd/README.md"> multimodal generation model</a></strong></td>
      <td>SD3-Medium</td>
      <td>diffusers</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Open-Sora-Plan v1.2</td>
      <td>huggingface_hub==0.25.2</td>
      <td>√</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>FLUX.1-dev</td>
      <td>-</td>
      <td>√</td>
      <td>√</td>
      <td>-</td>
    </tr>
    <tr>
      <td>HunyuanVideo</td>
      <td>-</td>
      <td>√</td>
      <td>√</td>
      <td>-</td>
    </tr>
    <tr>
      <td>Wan2.1</td>
      <td>-</td>
      <td>√ (one-click quantization)</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

</div>

**Note:**
- <sup>1</sup> The decompression feature of the Atlas 300I Duo series products is better after compression. Only MindIE supports sparse quantization.
