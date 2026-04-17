# QuaRot: Rotation-based Outlier Suppression Algorithm

## Overview

- **Source**: Academic research/Proposed method in the industry.
- **Overview**: QuaRot (Quantization with Rotation)
  It is an innovative algorithm for large language model quantization. It effectively suppresses outliers in activation tensors through mathematical transformation. This algorithm performs specific rotation transformation on the weights and activation values to "scatter" outliers into multiple channels. In this way, the data distribution is significantly smoothed before quantization, effectively reducing the quantization error.
- **Core idea**: The core idea of QuaRot is to apply a well-constructed orthogonal transformation (rotation matrix) to balance the maximum value of the transformed activation tensor on each channel as much as possible. This prevents a large scaling factor from being required due to extreme outliers of a single channel, thereby improving the overall quantization accuracy.

## Preparations

Install the msModelSlim tool. For details, see [msModelSlim Tool Installation Guide] (../../getting_started/install_guide.md).

## Principle and Implementation

### Principle

1. **Core concepts**:
   QuaRot transforms the model weights and activation values by using an orthogonal rotation matrix** (for example, a Hadamard matrix). The orthogonal matrix meets the key property of Q × QT = I to ensure mathematical equivalence of the model before and after transformation.
2. **Rotation transformation:**
   Apply transformation to the weight matrix W: `W' = QT × W`.
   Apply the transformation to the activation value X: `X' = X × Q`.
   The transform retention calculation is equivalent to `X' × W' = (X × Q) × (QT × W) = X × W`.
3. **Computational invariance**:
   During rotation transformation, the input-output mapping of each layer of the transformer remains unchanged. Even if the RMSNorm operation is included between layers, because `RMSNorm(X) = RMSNorm(X × QT) × Q`
   The computational invariance is still valid.
4. **Optimization effect**:
   By rotating the redistribution parameter, the outlier in the activation value is effectively suppressed, so that the value distribution is smoother, and an error of a subsequent quantization operation is significantly reduced, thereby laying a foundation for low-bit quantization.

### Implementation

The algorithm is implemented in `msmodelslim/processor/quarot/offline_quarot/quarot.py`. The processing flow is as follows:

**Processing flow sequence diagram**

The following sequence diagram shows the complete processing flow of the QuaRot algorithm, including the interaction between Runner, QuaRotProcessor, ModelAdapter, and LAOSOnlineRotationProcessor.

[QuaRot processing flow sequence diagram](../figures/quarot_processing_sequence_diagram.png)

#### (1) pre_run phase

The pre_run phase is executed before the Runner starts to schedule layers. The following operations are performed:

**Obtain configuration information from the model adapter:**

- Call `adapter.get_ln_fuse_map()` to obtain the fusion mapping between the LayerNorm and Linear layers, and return `(pre_run_fused_ln, fused_map)`, where
  `pre_run_fused_ln` is used in the pre_run phase, and `fused_map` is saved for the subsequent preprocess phase.
- Call `adapter.get_bake_names()` to obtain the list of Linear layers that require mean fusion, and return `(pre_run_bake_names, bake_names)`.
- Call `adapter.get_rotate_map(block_size)` to obtain the rotation mapping pairs, and return `(pre_run_pairs, rotate_pairs)`, where `pre_run_pairs`
  is used in the pre_run phase (usually including the rotation of the embedding layer), and `rotate_pairs` is saved for the subsequent preprocess phase.

**Perform the rotation operation in the pre_run phase:**

- Convert `pre_run_pairs` into a `RotateCommand` list.
- Run `_fuse_norm(pre_run_fused_ln)`: fuses the LayerNorm and Linear layers, fuses the LayerNorm weight into the Linear layer, and sets the LayerNorm weight to 1.
- Run `_bake_mean(pre_run_bake_names)`: fuses the mean into the Linear layer weight (usually an empty list).
- Run `_rotate(pre_run_commands)`: performs the rotation operation on the specified layer (for example, `model.embed_tokens`).

**Prepare the rotation commands for subsequent loops:**

- Convert `rotate_pairs` into a `RotateCommand` list and save it to `self.rotate_commands` for use in the preprocess phase.

**(Optional) Initialize online rotation:**

- If `online: True` is configured, call `online_processor.pre_run()`.
    - Obtain the available devices (NPU, CUDA, or CPU).
    - Obtain `num_attn_heads` and `head_dim` from the adapter.
    - Create the online rotation matrices (rot1, rot2, and rot_online_o_proj) and identity matrix.
    - Create the `QuarotOnlineRotationInfo` object to save the rotation information.

#### (2) Preprocess phase:

The preprocess phase is executed when the Runner schedules each DecoderLayer, and each decoder layer is processed layer by layer.

**Filter the operations related to the layer based on the prefix:**

- Extract the prefix (for example, `"model.layers.0"`) from `request.name`.
- Call `_filter_fused_map(prefix)` to filter out the LayerNorm fusion mapping related to the layer from `self.fused_map` and remove it from `self.fused_map`.
- Call `_filter_bake_names(prefix)` to filter out the bake names related to the layer from `self.bake_names` and remove them from `self.bake_names`.
- Call `_filter_commands(prefix)` to filter out the rotation commands related to the layer from `self.rotate_commands` and remove them from `self.rotate_commands`.

**Perform the rotation operation on the layer:**

- Call `_fuse_norm(fused_map)` to fuse the LayerNorm and Linear layers of the layer (for example, `input_layernorm` and `q_a_proj`).
- Call `_bake_mean(bake_names)` to fuse the mean of the layer into the weights of the Linear layer.
- `_rotate(rotate_commands)`: performs the rotation operation of the layer. The specific content of the rotation operation is obtained from the model adapter.

**(Optional) Online rotation:**

- If `online: True` is configured, call `online_processor.preprocess(request)`.
    - Obtain the `ov_pairs` (mapping pairs of o_proj and v_proj) and `up_down_pairs` (mapping pairs of up_proj and down_proj) of the layer from the adapter.
    - Extract `layer_idx`.
    - If the condition is met, call `online_rotate_o_proj_input()` to perform online rotation on the input of o_proj.
    - If `layer_idx` is in the `down_proj_online_layers` configuration, call `online_rotate_down_proj()`.
      Perform online rotation on down_proj (using the Kronecker product rotation matrix).
    - Register `QuarotKroneckerRotationHookIR` for down_proj and `QuarotHeadsRotationHookIR` for o_proj. These HookIRs perform rotation operations during forward propagation.

#### (3) post_run phase

The post_run phase is executed after the runner ends scheduling. It mainly performs the following operations:

- Perform the remaining fusion, bake, and rotation operations (process the remaining content in `self.fused_map`, `self.bake_names`, and `self.rotate_commands`).
- Clears the status and clears all saved mappings and command lists.
- If online rotation is enabled, call `online_processor.post_run()` to convert HookIR to WrapperIR.

## Applicable Requirements {#Application Scope and Limitations}

- **Model structure restrictions**: Currently, the adapter supports the Qwen3 Dense, Qwen3 MOE, and DeepSeek-V3/R1 series models.
- **Tensor parallelism restrictions**: If online rotation is enabled in the configuration, when the inference engine is used for deployment in TP parallel mode, ensure that `tp_size` is a power of 2 and `tp_size` is less than or equal to the `max_tp_size` parameter of the QuaRot. Otherwise, the accuracy will be abnormal.
- **Restrictions on online rotation**: Using online rotation can usually obtain better accuracy. However, the operator for online rotation needs to be inserted during deployment, which depends on the support of the inference framework and also reduces the performance to some extent. If all inference engines support online rotation, you need to balance the accuracy and performance.

## Function Description

### Support for Ascend AI Processors

| Product Series                              | Supported|
|------------------------------------|----|
| Atlas A3 training products/Atlas A3 inference products   | ✓  |
| Atlas A2 training products/Atlas 800I A2 inference products| ✓  |
| Atlas inference products                      | ✗  |

### Supported models

The QuaRot algorithm supports the following model series:

| Model Series                | Specific Model                                                                                                    | Basic rotation| Online rotation| Remarks                       |
|----------------------|----------------------------------------------------------------------------------------------------------|------|------|---------------------------|
| **Qwen3 Dense series**   | Qwen3-8B<br>Qwen3-14B<br>Qwen3-32B                                                                       | ✓    | ✓    | Supports the complete QuaRot function, including basic rotation and online rotation.|
| **Qwen3 MOE series**     | Qwen3-30B<br>Qwen3-235B                                                                                  | ✓    | ✗    | Supports the basic rotation function.                 |
| **DeepSeek-V3/R1 series**| DeepSeek-V3<br>DeepSeek-V3-0324<br>DeepSeek-R1<br>DeepSeek-R1-0528<br>DeepSeek-V3.1<br>DeepSeek-V3.2-Exp | ✓    | ✗    | Supports the basic rotation function.                 |
| **Qwen3-VL series**| Qwen3-VL-32B | ✓    | ✗    | Supports the basic rotation function.                 |
| **Qwen3-VL-MoE series**| Qwen3-VL-235B-A22B<br>Qwen3-VL-30B-A3B | ✓    | ✗    | Supporting Basic Rotation                 |

Note:

- **Basic rotation**: All supported models implement the `QuaRotInterface` API and support the basic rotation function.
- **Online rotation**: Currently, only the Qwen3 Dense series models implement the `LAOSOnlineRotationInterface` API and support the online rotation function. To use online rotation, configure the following:
  `online: True`.
- For models that do not implement the online rotation API, setting `online: True` will cause an error.


### Usage Description

As a processor

```yaml
- type: "quarot" # The value is fixed to quarot, which is used to specify the processor type.
  online: False # Indicates whether to enable online rotation. The default value is False.
  block_size: -1 # Integer. The value is -1 or a power of 2 greater than 0, indicating the size of each block when the block diagonal matrix is enabled. If the value is -1, the block diagonal matrix is not processed.
  max_tp_size: 4 # Integer. The default value is 4. This parameter is valid only when online rotation is enabled. It specifies the maximum tensor parallel size, which must be greater than 0 and be a power of 2 or equal to 1. The value of tp set during model startup must be less than or equal to max_tp_size.
  down_proj_online_layers: [ ] # Integer list. The default value is empty. It specifies the layers whose down_proj uses online rotation.
```

### YAML configuration example

```yaml
spec:
  process:
    - type: "quarot"
      online: False # Indicates whether to enable online rotation. The default value is False.
      block_size: -1 # Size of each block when the block diagonal matrix is enabled for the rotation matrix. The value is -1 or a power of 2. If the value is greater than 0, it must be a power of 2. If the value is -1, the block diagonal matrix is not processed.
      max_tp_size: 4 # Maximum tensor parallel size. The default value is 4. This parameter takes effect only when online rotation is enabled. The value must be greater than 0 and be a power of 2. The value of tp set when the model is started must be less than or equal to max_tp_size.
      down_proj_online_layers: [ ] # Specifies the layers whose down_proj uses online rotation. The default value is empty.
```

### YAML configuration fields

| Field                    | Description            | Type          | Description                                         | Default Value       |
|-------------------------|----------------|--------------|---------------------------------------------|------------|
| type                    | Processor type ID       | `string`     | Fixed value, which is used to identify a QuaRot quantization processor.                    | `"quarot"` |
| online                  | Online rotation switch        | `bool`       | Whether to enable online rotation. True indicates that online rotation is enabled, and False indicates that online rotation is disabled.           | `False`    |
| block_size              | Size of the diagonal block of the rotation matrix    | `int`        | Size of the diagonal block of the rotation matrix. The value can be -1 or a power of 2 greater than 0. If the value is -1, diagonal block matrix processing is not performed.| `-1`       |
| max_tp_size             | Maximum tensor parallel size      | `int`        | This parameter takes effect only when online rotation is enabled. The maximum tensor parallel size must be greater than 0 and be a power of 2 or equal to 1.    | `4`        |
| down_proj_online_layers | Down layer that uses online rotation| `array[int]` | Specifies the layers whose down_proj uses online rotation. The value is a list of layer indexes.       | `[]`       |



## Model Adaptation {#Model Adaptation}

### APIs and Data Structures

This API group is used to enable the model to adapt to the QuaRot algorithm. The QuaRot algorithm contains two model adaptation APIs: `QuaRotInterface` (basic rotation API) and
`LAOSOnlineRotationInterface` (online rotation API). If only the basic rotation function is required, only `QuaRotInterface` needs to be implemented. If the online rotation function is required, both interfaces need to be implemented.

#### Data structures

```python

class QuaRotMode(Enum):
    HADAMARD = "hadamard"
    BLOCK_HADAMARD = "block_hadamard"
    BLOCK_HADAMARD_SHIFTED = "block_hadamard_shifted"


class RotSide(Enum):
    """ Enumeration of rotation directions """
    LEFT = "left" # Left rotation
    RIGHT = "right" # Right rotation


@dataclass
class RotateCommand:
    """ Rotation command data class """
    target: str # Name of the target module
    rot: Any # Rotation matrix
    side: RotSide # Rotation direction


@dataclass
class RotatePair:
    """ Rotation pair data class, including the mapping of left and right rotations """
    left_rot: Dict[str, Any] # Left rotation mapping: {Module name: Rotation matrix}
    right_rot: Dict[str, Any] # Right rotation mapping: {Module name: Rotation matrix}
```

#### QuaRotInterface (basic rotation interface)

```python

class QuaRotInterface:
    """ Basic rotation interface of the QuaRot, which is used to adapt the model to the basic rotation function. """

    # Static method: Create a rotation matrix.
    @staticmethod
    def get_rotate_command(mode: QuaRotMode,
                           size: int,
                           block_size: int = -1,
                           rot_step: int = 1,
                           eye_step: tuple = (-1,)) -> torch.Tensor:
        """
        Creates a rotation matrix.
        
        Args:
            mode: Rotation mode (such as HADAMARD and BLOCK_HADAMARD)
            size: Matrix size
            block_size: Block size. The value -1 indicates that the block diagonal matrix is not used.
            rot_step: Rotation step
            eye_step: Unit matrix step
            
        Returns:
            Rotation matrix.
        """
        ...

    @abstractmethod
    def get_ln_fuse_map(self) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
        """
        Obtains the fusion mapping between the LayerNorm and Linear layers.
        
        Returns:
            A tuple containing two dictionaries:
            - pre_run_fused_ln (Dict[str, List[str]]): fusion mapping in the pre_run phase
            - fused_map (Dict[str, List[str]]): fusion mapping in the preprocess phase
            The key of the dictionary is the name of the LayerNorm layer, and the value is the list of names of the Linear layers to be fused.
        """
        ...

    @abstractmethod
    def get_bake_names(self) -> Tuple[List[str], List[str]]:
        """
        Obtains the list of Linear layer names that require mean fusion.
        
        When the model uses nn.LayerNorm, mean fusion needs to be performed on the Linear layer before the LayerNorm layer.
        Generally, this parameter does not need to be configured.
        
        Returns:
            A tuple containing two lists:
            - pre_run_bake_names (List[str]): list of bake names in the pre_run phase
            - bake_names (List[str]): list of bake names in the preprocess phase
        """
        ...

    @abstractmethod
    def get_rotate_map(self, block_size: int) -> Tuple[List[RotatePair], List[RotatePair]]:
        """
        Obtains the rotation mapping, including the left and right rotation configurations.
        
        Args:
            block_size: size of the rotation block
            
        Returns:
            A tuple containing two RotatePair lists:
            - pre_run_pairs (List[RotatePair]): list of rotation mapping pairs in the pre_run phase
              It is usually used for rotation at the embedding layer.
            - rotate_pairs (List[RotatePair]): list of rotation mapping pairs in the preprocess phase
              It is usually used for rotation at the decoderlayer layer.
        """
        ...
```

#### LAOSOnlineRotationInterface (online rotation interface)

```python

class LAOSOnlineRotationInterface:
    """QuaRot online rotation interface, which is used to adapt the model to the online rotation function."""

    @abstractmethod
    def get_head_dim(self) -> int:
        """
        Obtains the dimension of the attention head.
        
        Returns:
            Dimension size of the attention head.
        """
        ...

    @abstractmethod
    def get_num_attention_heads(self) -> int:
        """
        Obtains the number of attention heads.
        
        Returns:
            Number of attention heads.
        """
        ...

    @abstractmethod
    def get_layer_wise_ov_pair(self, decoder_module: nn.Module) -> Dict[nn.Module, nn.Module]:
        """
        Obtains the o_proj and v_proj mapping pair corresponding to a single decoder layer.
        
        Args:
            decoder_module: module object of the decoder layer.
            
        Returns:
            Dictionary, where the key is the o_proj module and the value is the v_proj module.
        """
        ...

    @abstractmethod
    def get_layer_wise_up_down_pair(self, decoder_module: nn.Module) -> Dict[nn.Module, nn.Module]:
        """
        Obtains the up_proj and down_proj mapping pair corresponding to a single decoder layer.
        
        Args:
            decoder_module: module object of the decoder layer.
            
        Returns:
            Dictionary, where the key is the up_proj module and the value is the down_proj module.
        """
        ...
```

### Adaptation Procedure

- **Prerequisites**:
    - Ensure that all returned module references are the module objects in the actual model.
    - The module path must be the same as the path returned by `model.named_modules()`.
    - The key and value in the returned dictionary must be the complete path string of the module (for example, `"model.layers.0.self_attn.q_proj"`).

- **Procedure**:
    1. **Implement the QuaRotInterface (mandatory):**
        - The model adapter inherits the `QuaRotInterface` API and implements all abstract methods.
        - Implement `get_ln_fuse_map()`: returns the fusion mapping between the LayerNorm and Linear layers.
        - Implement `get_bake_names()`: returns the list of names of the Linear layers that require mean fusion. (Generally, an empty list is returned.)
        - Implement `get_rotate_map(block_size)`: returns the rotation mapping pairs, including the rotation configurations in the pre_run and preprocess phases.
        - For details, see the implementation of `msmodelslim/model/qwen3/model_adapter.py` or `msmodelslim/model/deepseek_v3/model_adapter.py`.

    2. **(Optional) Implement LAOSOnlineRotationInterface (only when online rotation is required):**
        - If `online: True` is configured, the `LAOSOnlineRotationInterface` API must be implemented.
        - Implement `get_head_dim()`: returns the dimension of the attention head.
        - Implement `get_num_attention_heads()`: returns the number of attention heads.
        - Implement `get_layer_wise_ov_pair(decoder_module)`: returns the mapping pair of o_proj and v_proj.
        - Implement `get_layer_wise_up_down_pair(decoder_module)`: returns the mapping pair of up_proj and down_proj.

## FAQ

### 1. Failed to create the rotation matrix.

- **Symptom**: The input model dimension is not supported. As a result, the rotation matrix fails to be created.
- **Solution**: Check whether the Hadamard matrix of the specified dimension exists. If not, add the matrix of the specified dimension by referring to `msmodelslim/processor/quarot/hadamard_txt`. In addition, ensure that the matrix is correctly used.
  `msmodelslim/processor/quarot/hadamard.py` is supplemented.

### 2. Tensor parallel configuration error

- **Symptom**: When the inference engine is deployed in TP parallel mode, the accuracy is abnormal.
- **Cause**: The value of `tp_size` is not a power of 2, or the value of `tp_size` is greater than the value of `max_tp_size` configured for the QuaRot.
- **Solution:**
    - Ensure that the value of `tp_size` is a power of 2 (such as 1, 2, 4, or 8).
    - Ensure that `tp_size` is less than or equal to `max_tp_size`.
    - Check whether the inference engine supports the online rotation operator.

### 3. Online rotation performance issue

- **Symptom**: After online rotation is enabled, the inference performance deteriorates significantly.
- **Cause**: Online rotation requires additional operators to be inserted, which increases the computing overhead.
- **Solution:**
    - Determine whether to enable online rotation based on the accuracy requirements.
    - Consider using only offline rotation (`online: False`) to balance accuracy and performance.
    - Ensure that the inference framework supports the online rotation operator.

### 4. Model adaptation failure

- **Symptom**: The model adapter cannot correctly identify the model structure. As a result, the rotation operation fails to be inserted.
- **Cause**: The model structure is incompatible or the adapter implementation is incomplete.
- **Solution:**
    - Ensure that the model is based on the Transformer decoder architecture.
    - Check whether the adapter correctly implements all `QuaRotInterface` methods. If online rotation is enabled, the `LAOSOnlineRotationInterface` method must also be implemented.
    - Refer to the implementation example in `msmodelslim/model/qwen3/model_adapter.py` or `msmodelslim/model/deepseek_v3/model_adapter.py`.
