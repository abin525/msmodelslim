# Multimodal Understanding Model Integration Guide

## Overview

This document is intended for developers who need to integrate their own vision-language models (VLMs) into msModelSlim.

A multimodal understanding model typically consists of a visual encoder, a visual feature projection layer, and a language model, and can process both image and text inputs. Compared with pure language models, the quantization access of multimodal understanding models requires additional considerations:
- **Multimodal calibration data preparation**: Supports calibration data types that combine images and text prompts.
- **Integration of visual and language features**: Adapts to special architectures such as Merger and DeepStack.
- **Complete processing of the visual part**: The visual part is loaded and processed at a time, simplifying the multimodal fusion logic.
- **Layer-by-layer loading of the language model**: The language model is loaded and quantized layer by layer to avoid excessive memory and GPU memory usage.

### Prerequisites

Before starting, you are advised to read the [Model Integration Guide](integrating_models.md) to understand the basic concepts of APIs and model adapter design.

## Concepts

### Multimodal model architecture

A typical multimodal understanding model consists of the following components:

```mermaid
flowchart TD
    A [image input] --> B [visual encoder]
    B --> C [visual feature projection]
    D [text input] --> E [text embedding]
    C & E --> F [language model]
    F --> G [output]
```

- **Visual encoder**: Converts images into visual features (such as ViT and CLIP).
- **Visual feature projection**: Projects visual features into the hidden space of the language model (such as PatchMerger).
- **Language model**: Processes the fused multimodal features (such as Qwen and GLM series).

### Multimodal model adapter

The multimodal model adapter is inherited from `VlmBaseModelAdapter` and provides some general multimodal processing capabilities.
- `_load_config`: loads the model configuration.
- `_collect_inputs_to_device`: collects preprocessed multimodal data in batches and moves the inputs to the target device.

In addition, the `ModelSlimPipelineInterfaceV1` API needs to be implemented. The main difference from the pure language model is as follows:
- **`init_model`**: The entire vision part needs to be loaded, and only the first layer of the language part is loaded.
- **`generate_model_visit`**: The entire vision part is processed first, and then the language part is processed layer by layer.
- **`generate_model_forward`**: The entire forward process of the vision part, feature fusion, and layer-by-layer forward process of the language part need to be implemented.
- **`handle_dataset`**: Multimodal calibration data needs to be processed, and the image path and text need to be converted into model inputs.

## Multimodal Model Access

The following uses the model access in the [Qwen3-VL-MoE](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/model/qwen3_vl_moe/model_adapter.py) W8A8 hybrid quantization scenario (scenario example for short) as an example.

**Loading policy of Qwen3-VL-MoE:**
- **Vision part**: The entire vision part (including all blocks and mergers) is loaded and processed as a whole.
- **Language part**: The language part is loaded and processed layer by layer to save memory.

**Note**: Different policies can be selected for different models based on the actual situation. For example, if the vision part requires finer-grained control, the layer-by-layer solution can also be used. For details about how to access other algorithms, see Appendix - Guide to Adapting to Available Algorithm Interfaces.

### 1. Creating a Model Adapter Directory and Files

You are advised to create an independent directory, for example, `qwen3_vl_moe/`, under [`msmodelslim/model/`](https://gitcode.com/Ascend/msmodelslim/tree/master/msmodelslim/model), which contains the following files:
- `model_adapter.py`: main file of the model adapter
- `__init__.py`: exporter adapter class.
- (Optional) `moe_utils.py`: auxiliary conversion tool for special structures such as MoE fusion weights

### 2. Define the adapter class and inherit necessary APIs.

```python
from msmodelslim.model.vlm_base import VlmBaseModelAdapter
from msmodelslim.model.interface_hub import ModelSlimPipelineInterfaceV1
from msmodelslim.utils.logging import logger_setter

@logger_setter()
class Qwen3VLMoeModelAdapter(VlmBaseModelAdapter, # Provides general multimodal capabilities.
                              ModelSlimPipelineInterfaceV1): # Necessary, serving quantization scheduling.
    """
    Qwen3-VL-MoE multimodal model adapter.
    Key features:
    - Layer-wise loading for text decoder
    - Vision encoder processed as a whole
    - Automatic MoE fusion layer conversion via MoeConverterProcessor
    - Multimodal calibration dataset support
    """
    pass
```

### 3. Implement the API methods.

#### 3.1 `handle_dataset`: Processes multimodal calibration data.

Converts the calibration data (`VlmCalibSample`) into the input supported by the multimodal understanding model. For details about the definition of `VlmCalibSample`, see [`vlm_dataset_loader.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/infra/vlm_dataset_loader.py).

**Key points:**
- The `VlmCalibSample` structure is used to unify the data format. For details about the formats supported by calibration data, see [Preparing Calibration Data](#5-Preparing Calibration Data).
- **Loading the processor or tokenizer**: Generally, mainstream multimodal understanding models (such as Qwen3-VL) use the processor to preprocess data. However, models such as InternVL2-8B use the tokenizer to preprocess data. You need to set the processor or tokenizer based on the inference example provided by the model.
- **Building messages**: For a multimodal understanding model that uses the processor to preprocess data, there are specific message formats. You need to define the message format by referring to the inference example provided by the model.
- Use `_collect_inputs_to_device` to move tensors to the target device in batches.

```python
def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
    """
    Convert calibration samples to model inputs.
    Args:
        dataset: List of VlmCalibSample:
            - VlmCalibSample(image="/path/to/img.jpg", text="Describe.") # Image and text
    Returns:
        List of model inputs (dict with input_ids, pixel_values, etc.)
    """
    from msmodelslim.infra.vlm_dataset_loader import VlmCalibSample
    from transformers import AutoProcessor
    self._processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True, local_files_only=True)
    
    model_inputs = []
    for sample in dataset:
        image_path = sample.image
        text = sample.text
        # Building messages
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": text}
                ]
            }
        ]
        # Using processor for conversion
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        
        # Moving tensors to the target device
        # For details about keys and defaults, see the original model definition file.
        # Take Qwen3-VL-235B-A22B as an example. You need to view transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.py.
        # Determine the forward parameter corresponding to the Qwen3VLMoeForConditionalGeneration class.
        inputs = self._collect_inputs_to_device(
            inputs,
            device,
            keys=[
                'input_ids',
                'attention_mask',
                'position_ids',
                'past_key_values',
                'inputs_embeds',
                'labels',
                'pixel_values',
                'pixel_values_videos',
                'image_grid_thw',
                'video_grid_thw',
                'cache_position',
                'logits_to_keep',
            ],
            defaults={'logits_to_keep': 0}
        )
        
        model_inputs.append(inputs)
    
    return model_inputs
```

#### 3.2 `init_model`: Initializes the model (the entire visual part is loaded, and only the first layer of the language part is loaded).

Pay attention to the following when initializing the multimodal understanding model:
- **Loading the entire visual part**: The entire visual part is loaded at a time.
- **Loading only the first layer of the language part**: Only the first text decoding layer is loaded. Other layers are dynamically loaded as required.
- **Setting the inference mode**: Set `_attn_implementation='eager'`.

**Key points:**
- Temporarily set `num_hidden_layers=1` to control that only one language decoding layer is loaded.
- The visual part is completely loaded (including all blocks, patch_embed, merger, and deepstack_merger_list).
- Use `from_pretrained` instead of manually loading weights, which is more concise and reliable.
- If the first layer is an MoE layer, 3D weight conversion is required. For details, see `moe_utils.py`.

```python
def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
    """
    Initialize model with vision encoder fully loaded and only first text layer.
    Returns:
        nn.Module: Model with:
            - model.visual (All blocks and mergers are loaded.)
            - language_model.layers[0] (loaded)
            - language_model.layers[1..N] (To be dynamically loaded)
    """
    # 1. Load the config.
    from transformers import Qwen3VLMoeForConditionalGeneration
    
    # 2. Do not use the cache to save the GPU memory.
    self.config.use_cache = False
    
    # 3. Save the number of original language layers and temporarily set it to 1 to load only the first layer.
    origin_layers = self.config.text_config.num_hidden_layers
    self.config.text_config.num_hidden_layers = 1
    
    # 4. Use from_pretrained to load the model.
    # The visual part is completely loaded, and only one language layer is loaded.
    model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
        self.model_path,
        config=self.config,
        trust_remote_code=self.trust_remote_code,
        torch_dtype="auto",
        local_files_only=True,
        device_map="cpu",
        attn_implementation='eager'
    ).eval()
    
    # 5. Restore the original number of layers and attention mode.
    self.config.text_config.num_hidden_layers = origin_layers
    self.config.text_config._attn_implementation = 'eager'
    
    # 6. Load the complete state_dict.
    state_dict = self._get_state_dict(model)
    model.load_state_dict(state_dict)

    # 7. If the first layer of the language part is the MoE layer, perform weight conversion.
    if self._is_moe_layer(0):
        self._convert_single_moe_layer(model.model.language_model.layers[0], 0)
    
    return model
```

#### 3.3 `generate_model_visit`: Generates the model visit sequence.

Yield each module to be quantized in the topological order of the model structure. **The order is very important** and must be consistent with the forward propagation order.

**Key points:**
- **Visual part as a whole**: `model.visual` is yielded at a time, including all submodules.
- **Language part yielded layer by layer**: The standard function `generated_decoder_layer_visit_func` is used.
- Use the `generate_decoder_layer` generator to dynamically load the text layer.
- For the MoE layer, weight conversion is automatically performed in `_load_decoder_if_not_exist`.

```python
def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
    """
    Generate model visit sequence for layer-wise processing.
    
    Order (critical):
    1. model.visual (The entire vision part is treated as a whole.)
    2. language_model.layers[0], language_model.layers[1], ..., language_model.layers[L-1]
    """
    # 1. Process the entire vision part (as a whole).
    yield ProcessRequest(
        name="model.visual",
        module=model.model.visual,
        args=(),
        kwargs={}
    )
    
    # 2. Process the language part layer by layer.
    yield from generated_decoder_layer_visit_func(
        model, 
        transformer_blocks=self.generate_decoder_layer(model)
    )

def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], None, None]:
    """
    Generate decoder layers, loading them on-demand.
    
    Yields:
        (layer_name, layer_module) tuples
    """
    num_layers = self.config.text_config.num_hidden_layers
    
    for layer_idx in range(num_layers):
        name = f"model.language_model.layers.{layer_idx}"
        
        # Dynamically load the layer (if it has not been loaded).
        layer = self._load_decoder_if_not_exist(model, name, layer_idx)
        
        yield name, layer
```

#### 3.4 Auxiliary method: Dynamically load the weights of the language part. {#34-Auxiliary method: Dynamically load the weights of the language part.}

Since the vision part has been completely loaded in `init_model`, you only need to implement the logic for dynamically loading the text decoder of the language part.

```python
def _load_decoder_if_not_exist(self, model: nn.Module, name: str, layer_idx: int) -> nn.Module:
    """
    Dynamically load a text decoder layer if not already loaded.
    Args:
        model: The model instance
        name: Full layer name (e.g., "model.language_model.layers.1")
        layer_idx: Layer index
    Returns:
        Loaded decoder layer module
    """
    try:
        # Attempt to access the layer.
        decoder = model.get_submodule(name)
        # Check whether the layer is actually loaded (not on the meta device).
        try:
            _ = decoder.input_layernorm.weight.device
            return decoder
        except RuntimeError:
            pass # On the meta device, the layer needs to be loaded.
    except AttributeError:
        pass # The layer does not exist. You need to create and load it.
    
    # Disable reset_parameters to avoid unnecessary initialization.
    from unittest.mock import patch
    with patch.object(nn.Linear, 'reset_parameters', lambda _self: None):
        # Create a layer structure.
        from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextDecoderLayer
        decoder = Qwen3VLMoeTextDecoderLayer(
            self.config.text_config,
            layer_idx=layer_idx
        )
        
        # Load weights from safetensors.
        state_dict = self._get_state_dict(decoder, prefix=name)
        decoder.load_state_dict(state_dict)
        decoder.eval()
        
        # Add the layer to the model's layer list.
        module_list = model.model.language_model.layers
        if len(module_list) <= layer_idx:
            module_list.append(decoder)
        else:
            module_list[layer_idx] = decoder
    
    # (Required only for models with 3D fusion weights in the MoE structure) If the layer is an MoE layer, perform weight conversion.
    if self._is_moe_layer(layer_idx):
        self._convert_single_moe_layer(decoder, layer_idx)
    
    return decoder

def _is_moe_layer(self, layer_idx: int) -> bool:
    """Check if a layer is a MoE layer"""
    # Determining the MoE layer with 3D fusion weights
    pass

def _convert_single_moe_layer(self, layer: nn.Module, layer_idx: int):
    """
    Convert MoE layer's 3D fused weights to standard nn.Linear layers.
    
    Args:
        layer: The decoder layer module
        layer_idx: Layer index (for logging)
    """
    # The underlying logic for equivalent replacement of the standard nn.Linear layer needs to be implemented in moe_utils.py.
    # Take Qwen3-VL-235B-A22B as an example. You need to check transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.py.
    # Determine the definition of the MoE layer Qwen3VLMoeTextSparseMoeBlock and perform equivalent replacement design.
    from .moe_utils import UnstackedQwen3VLMoeSparseMoeBlock
    """
    Equivalent replacement operation
    """
    pass
```

#### 3.5 `generate_model_forward`: generates the model forward propagation sequence.

The complete forward propagation of the model is implemented, and the processing request of each layer is yielded. The visual part is executed at a time, and the language part is executed layer by layer.

**Key points:**
- **Forward logic analysis**: Compared with the large language model, the multimodal understanding model involves operations such as modal fusion, and its layer-by-layer forward propagation sequence processing is more complex. Therefore, you must fully understand the forward propagation definition in the original model file. Take Qwen3-VL-235B-A22B as an example. You need to view transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe.py to obtain the original model definition.
- **One-time running of the visual encoder**: Call `model.model.visual()` to obtain all outputs.
- **Visual feature fusion**: Use `masked_scatter` to replace image features with text sequences. For details about the operations of each model, see the original model definition.
- **DeepStack injection**: Inject the corresponding deepstack visual features after a specific text layer. Whether each model is involved depends on the original model definition.
- **Layer-by-layer yielding of the text decoder layer**: Use `generate_decoder_layer` to dynamically load and process each layer.
- **Device management**: The `LoadProcessor` is automatically managed, and you do not need to manually call`.to(device)`.

```python
def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
    """
    Generate model forward sequence.
    
    Flow:
    1. Run vision encoder as a whole -> get image features
    2. Merge image features into text embeddings
    3. Run each text decoder layer with proper inputs
    """
    # 1. Extracting calibration samples
    if isinstance(inputs, list):
        sample = inputs[0]
    else:
        sample = inputs
    
    # ========== Phase 1: Complete forward propagation of the visual encoder ==========
    # Specify the input parameters of the visual part based on the fields that are not None in inputs.
    # For details about the implementation logic, see the original model definition.
    pixel_values = sample['pixel_values']
    image_grid_thw = sample['image_grid_thw']
    
    with torch.no_grad():
        # Run the entire visual part at a time.
        image_embeds, deepstack_image_embeds = model.model.visual(
            pixel_values, grid_thw=image_grid_thw
        )
    
    # Yield the processing result of the visual part.
    yield ProcessRequest(
        name="model.visual",
        module=model.model.visual,
        args=(pixel_values, image_grid_thw),
        kwargs={}
    )
    
    # ========== Phase 2: Build the input of the language model (fusing visual features ） ==========
    # Specify the input parameters of the language part based on the fields that are not None in inputs.
    # For details about the implementation logic, see the original model definition.
    input_ids = sample['input_ids']
    attention_mask = sample['attention_mask']
    
    # Obtain the text embedding.
    inputs_embeds = model.model.language_model.embed_tokens(input_ids)
    
    # Fusing visual features: Replace the <image> placeholder with image_embeds.
    """
    Implementation of visual feature fusion
    """
    
    # ========== Phase 3: Forward propagation of the text decoder layer by layer ==========
    # For details about the implementation logic, see the original model definition.
    """
    Implementation of position_ids and attention_mask
    position_ids = ...
    attention_mask = ...
    text_position_ids = ...
    cache_position = ...
    position_embeddings = ...
    """

    # Process the text decoder layer by layer.
    hidden_states = inputs_embeds
    for layer_idx, (name, layer) in enumerate(self.generate_decoder_layer(model)):
        with torch.no_grad():
            # Forward pass
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                past_key_values=None,
                use_cache=False,
            )
            
            # DeepStack injection (if required by the layer)
            """
            Implementation of DeepStack injection
            """
        
        # Yield the processing result of the current layer.
        yield ProcessRequest(
            name=name,
            module=layer,
            args=(hidden_states,),
            kwargs={
                'attention_mask': attention_mask,
                'position_ids': text_position_ids,
                'cache_position': cache_position,
                'position_embeddings': position_embeddings,
                'past_key_values': None,
                'use_cache': False,
            }
        )
```

### 4. Registered model name

Register the model in [`config/config.ini`](https://gitcode.com/Ascend/msmodelslim/blob/master/config/config.ini).

```ini
[ModelAdapter]
# ...Other models...
qwen3_vl_moe = Qwen3-VL-30B-A3B, Qwen3-VL-235B-A22B

[ModelAdapterEntryPoints]
# ...Other models...
qwen3_vl_moe = msmodelslim.model.qwen3_vl_moe.model_adapter:Qwen3VLMoeModelAdapter
```

### 5. Calibration data preparation {#5-Calibration data preparation}

#### Type 1: pure image (default text prompt)

You can pass the image directory through the dataset field in the YAML configuration file and set the default_text field as the unified default text prompt for all images.

**Format**: image directory, without`.json` or`.jsonl` files

```
calibImages/
├── img1.jpg
├── img2.png
└── img3.jpeg
```

**Configuration**:
```yaml
dataset: calibImages
default_text: "Describe this image in detail."
```

#### Type 2: images only (customized text prompt)

You can pass the image directory through the dataset field in the YAML configuration file and set an independent text prompt for each image by using a single`.json` or`.jsonl` file that meets the requirements.

**Format**: image directory + single`.json` or`.jsonl` file

**Image directory + single`.jsonl` file**
```
calibImages/
├── img1.jpg
├── img2.png
├── img3.jpeg
└── calib_data.jsonl
```

**calib_data.jsonl**:
```json
{"image": "img1.jpg", "text": "What objects are in this image?"}
{"image": "img2.png", "text": "Describe the scene."}
{"image": "img3.jpeg", "text": "What is the main subject?"}
```

**Image directory + single`.json` file**
```
calibImages/
├── img1.jpg
├── img2.png
├── img3.jpeg
└── calib_data.json
```

**calib_data.json**:
```json
[
{"image": "img1.jpg", "text": "What objects are in this image?"},
{"image": "img2.png", "text": "Describe the scene."},
{"image": "img3.jpeg", "text": "What is the main subject?"}
]
```

**Configuration**:
```yaml
dataset: calibImages
```

### 6. Prepare the quantization configuration.

Create a quantization configuration file (YAML format), for example, `qwen3_vl_moe_w8a8.yaml`.

```yaml
apiversion: multimodal_vlm_modelslim_v1
#  ========== for dynamic ========== W8A8 quantization
default_w8a8_dynamic: &default_w8a8_dynamic
  act:
    scope: "per_token"
    dtype: "int8"
    symmetric: True
    method: "minmax"
  weight:
    scope: "per_channel"
    dtype: "int8"
    symmetric: True
    method: "minmax"
#  ========== for static ========== W8A8 quantization
default_w8a8: &default_w8a8
  act:
    scope: "per_tensor"
    dtype: "int8"
    symmetric: False
    method: "minmax"
  weight:
    scope: "per_channel"
    dtype: "int8"
    symmetric: True
    method: "minmax"

spec:
  #  ========== for ========== quantization.
  process:
    - type: "linear_quant"
      qconfig: *default_w8a8
      include:
        - "*"
      exclude:
        - "*experts*"  # Exclude MoE experts for dynamic quantization
        - "*linear_fc2"
        - "*merger*"
        - "*deepstack_merger_list*"
        - "*mlp.gate"
    - type: "linear_quant"
      qconfig: *default_w8a8_dynamic
      include:
        - "*experts*"  # MoE experts use dynamic quantization
      exclude:
        - "*linear_fc2"
        - "*merger*"
        - "*deepstack_merger_list*"
        - "*mlp.gate"
  
  # ========== Save the configuration ==========.
  save:
    - type: "ascendv1_saver"
      part_file_size: 4
  # ========== dataset configuration ==========.
  dataset: calibImages # Directory of calibration images.
  default_text: "Describe this image in detail." # Default text prompt of the image.
```

## Quantizing a Self-Developed Model

After the model adapter is compiled and registered, and the configuration file and calibration data are prepared, you can perform quantization.

```bash
msmodelslim quant --model_path ${MODEL_PATH} \
                  --save_path ${SAVE_PATH} \
                  --device npu \
                  --model_type ${MODEL_TYPE} \
                  --config_path ${CONFIG_PATH} \
                  --trust_remote_code True
```

**Parameters:**
If `trust_remote_code` is set to `True`, the code file in the floating-point model weight may be executed. Ensure that the floating-point model is from a secure and reliable source. In the preceding command, \${MODEL_PATH} indicates the path of the original floating-point weight, \${SAVE_PATH} indicates the user-defined path for saving the quantized weight, \${MODEL_TYPE} indicates the registered model name, and \${CONFIG_PATH} indicates the path of the YAML configuration file.

## FAQ

### 1. Out of Memory (OOM) error reported during quantization

**Symptom**: The GPU memory overflows during quantization.

**Cause and solution**:
- For the **visual part**, the Qwen3-VL-MoE uses the full loading solution. If OOM occurs, you can:
  - Reduce the number of images in the calibration dataset.
  - Use images with a smaller resolution for calibration.
  - Use an NPU with larger GPU memory.
  - Adapt the layer-wise processing of the visual part by referring to the implementation of layer-wise quantization of the language part.
- For the **text part**, ensure that the layer-wise processing is correctly implemented.
- Ensure that `num_hidden_layers` in `init_model` is temporarily set to 1 and only the first text decoder layer is loaded.
- Use `_load_decoder_if_not_exist` in `generate_decoder_layer` to load the text decoder layer as required.

### 2. MoE weight conversion issue

**Symptom**: The 3D weights of the MoE layer cannot be directly loaded as the standard Linear layer.

**Cause**: The original model uses 3D parameters to store all expert weights.

**Solution**:
- Refer to the `_convert_single_moe_layer` method in the section "Dynamically Loading Weights of the Language Part Using Auxiliary Methods" (#34-Dynamically Loading Weights of the Language Part Using Auxiliary Methods) to split the 3D weights into multiple Linear layers.
- Refer to the equivalent replacement bottom-layer logic in [`moe_utils.py`](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/model/qwen3_vl_moe/moe_utils.py).

### 3. Incorrect calibration data format

**Symptom**: The error message `InvalidDatasetError` is displayed during running.

**Cause**: The calibration data format does not meet the requirements or the model does not support this type.

**Solution**:
- Check whether the data format meets the requirements. For details, see "Calibration Data Preparation" (#5-Calibration Data Preparation).
- Ensure that the image path is accessible and the image format is correct (.jpg/.png/.jpeg).

## Appendixes

### Adaptation Guide for Available Algorithm Interfaces {#Adaptation Guide for Available Algorithm Interfaces}

#### The IterSmooth outlier suppression algorithm is supported.

To support the IterSmooth algorithm (used to suppress outliers of activation values), you need to implement `IterSmoothInterface`.

```python
from msmodelslim.model.interface_hub import IterSmoothInterface

class Qwen3VLMoeModelAdapter(VlmBaseModelAdapter,
                              ModelSlimPipelineInterfaceV1,
                              IterSmoothInterface):
    
    def get_adapter_config_for_subgraph(self,) -> List[AdapterConfig]:
        """
        Get adapter config for subgraph-based anti-outlier processing (iter_smooth).
        
        Defines the subgraph structure for norm-linear, ov, and other fusions.
        """
        adapter_config = []
        
        # Add outlier suppression mapping configuration for the text decoder of the language part.
        for layer_idx in range(self.config.text_config.num_hidden_layers):
            # Norm-Linear: input_layernorm -> QKV
            """
            Defines norm_linear_mapping_config.
            """
            # OV fusion: V -> O
            """
            Defines ov_mapping_config.
            """
            # Defines the mapping configuration of other types.
            """
            Defines linear_linear_mapping_config.
            Defines up_down_mapping_config.
            """

            # Add to the adapter configuration.
            adapter_config.extend([
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=norm_linear_mapping_config
                ),
                AdapterConfig(
                    subgraph_type="ov",
                    mapping=ov_mapping_config,
                    extra_config={}
                ),
            ])
        return adapter_config
```

For details, see [Iterative Smooth Adaptation](../quantization_algorithms/outlier_suppression_algorithms/iterative_smooth.md#Model Adaptation).

#### Supports the QuaRot rotation outlier suppression algorithm.

To support the QuaRot algorithm (which significantly smooths the data distribution based on rotation transformation), you need to implement the initialization and application of the rotation matrix.

```python
from msmodelslim.model.interface_hub import QuaRotInterface

class Qwen3VLMoeModelAdapter(VlmBaseModelAdapter,
                              ModelSlimPipelineInterfaceV1,
                              QuaRotInterface):
    
    def get_ln_fuse_map(self) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
        """
        Obtains the fusion mapping between the LayerNorm and Linear layers.
        """
        # For details, see the QuaRot document.
        pass

    def get_bake_names(self) -> Tuple[List[str], List[str]]:
        """
        Obtains the list of Linear layers that require mean fusion.
        """
        # For details, see the QuaRot document.
        pass

    def get_rotate_map(self, block_size: int) -> Tuple[List[RotatePair], List[RotatePair]]:
        """
        Obtains the rotation mapping, including the left and right rotation configurations.
        """
        # For details, see the QuaRot document.
        pass
```

For details, see [QuaRot Adaptation](../quantization_algorithms/outlier_suppression_algorithms/quarot.md#Model Adaptation).

### References
- [Model Integration Guide](integrating_models.md): Basic integration guide for large models.
- [Qwen3-VL-MoE Model Adapter](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/model/qwen3_vl_moe/model_adapter.py): Complete implementation example.
- [VLM Dataset Loader](https://gitcode.com/Ascend/msmodelslim/blob/master/msmodelslim/infra/vlm_dataset_loader.py): Calibration data loading and processing.
- [Multimodal VLM quantization service](https://gitcode.com/Ascend/msmodelslim/tree/master/msmodelslim/core/quant_service/multimodal_vlm_v1): implementation at the service layer
- [Quick quantization usage](../feature_guide/quick_quantization_v1/usage.md): description of command line parameters.
