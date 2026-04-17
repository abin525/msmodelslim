# Group processor

## Overview

The group processor is a core component of msModelSlim used to implement **refined quantization policies**. It allows users to encapsulate multiple processors (such as linear quantization and smoothing) into a logical group, and apply differentiated quantization configurations to different layers of a model.

With the group processor, you can easily implement mixed quantization. For example, you can use static quantization for some layers in the same model to pursue performance, and dynamic quantization for other layers to ensure accuracy.

## Preparations

Install the msModelSlim tool. For details, see the <xref>msModelSlim Installation Guide</xref>.

## Principles and Implementation

### Principle

When processing ultra-large-scale models (such as LLMs), the activation value distribution characteristics of different modules (such as Attention and MLP) are often significantly different. A single global quantization configuration cannot achieve the optimal balance between accuracy and performance on all layers.

The core principle of the group processor is **divide and conquer and process sharing**.
1. **Logical grouping**: Model layers are divided into different logical sets through `include` and `exclude` pattern matching.
2. **Local optimality**: The most suitable processor type and quantization parameters are allocated to each set based on its distribution characteristics.
3. **Process sharing and acceleration**: This is the core advantage of using the group processor. In the quantization calibration phase, each independent processor (such as `linear_quant`) usually needs to perform the complete inference (forward) process on the calibration dataset.
   - **Without using a group**: If there are $M$ independent `linear_quant` processors and the calibration dataset size is $N$, then $M \times N$ inference operations are required in total.
   - **Using a group**: After multiple processors are mounted to the group container, they share the inference process, and only $N$ inference operations are required in total.
   Therefore, using the group container can significantly improve the quantization speed. Although mixed quantization can be implemented using multiple independent processors without using a group, the efficiency is low. In addition, the results may be slightly different due to different processing time points (which usually does not affect the final effect).
4. **Resource optimization**: In layer-wise quantization mode, the group processor ensures that multiple processing operations at the same layer are completed in one loading, significantly reducing I/O overhead.

### Implementation

The group processor is implemented in `msmodelslim/processor/quant/group.py`. It functions as a container to sequentially schedule the sub-processors in its `configs` list.

## Function Description

### Application scenarios

- **Hybrid quantization policy**: For example, the W8A8 static quantization is used for the Attention layer, and the W8A8 dynamic quantization is used for the MLP layer.
- **Sensitive layer protection**: Higher-bit or specific smoothing algorithms are used for layers that are extremely sensitive to accuracy (such as `down_proj` or `gate`).
- **Multi-algorithm combination**: Smooth and linear quantization are applied to the same group of layers in sequence.

### YAML Configuration Example

The following example shows how to use the group processor to implement **hybrid quantization of W8A8 static and dynamic**.

```yaml
# 1. Define the static quantization template (anchor).
default_w8a8_static: &w8a8_static
  act:
    scope: "per_tensor" # Static quantization
    dtype: "int8"
    symmetric: false
    method: "minmax"
  weight:
    scope: "per_channel"
    dtype: "int8"
    symmetric: true
    method: "minmax"

# 2. Define the dynamic quantization template (anchor).
default_w8a8_dynamic: &w8a8_dynamic
  act:
    scope: "per_token" # Dynamic quantization
    dtype: "int8"
    symmetric: true
    method: "minmax"
  weight:
    scope: "per_channel"
    dtype: "int8"
    symmetric: true
    method: "minmax"

spec:
  process:
    - type: "group" # Use the group processor.
      configs:
        - type: "linear_quant" # Subprocessor 1: for the attention layer
          qconfig: *w8a8_static
          include: ["*self_attn*"]
          
        - type: "linear_quant" # Subprocessor 2: for the MLP layer
          qconfig: *w8a8_dynamic
          include: ["*mlp*"]
          exclude: ["*gate*"] # Exclude the gating layer for more refined control.
```

### YAML configuration fields

| Field| Description| Type| Description|
|--------|------|------|------|
| type | Processor type ID.| `string` | The fixed value is `"group"`.|
| configs | Subprocessor configuration list.| `list[object]` | Contains the configurations of multiple subprocessors. The fields (such as `type`, `qconfig`, `include`) of each subprocessor are the same as those when the subprocessor is used independently.|

## FAQ

### 1. What is the execution order in a composite processor?
The composite processor strictly processes the matched layers in the order specified in the `configs` list.

### 2. What happens if a layer is matched by multiple subprocessors?
If a layer meets the `include` conditions of multiple subprocessors, it will be processed by these subprocessors in sequence. **Note**: It is not recommended to repeatedly apply quantization operations to the same layer, as this may cause accuracy exceptions or errors. You are advised to use the `exclude` field to precisely avoid this.

### 4. Why should the group container be used instead of multiple independent processors?
Although hybrid quantization can be implemented by configuring multiple independent processors in the `process` list, the group container greatly improves the efficiency by **sharing the inference process (forward)**.

If the group container is not used, each independent processor needs to call the inference process for $N$ times on the calibration dataset. However, when the group container is used, only $N$ inference calls are required. This can significantly reduce the quantization time when dealing with large-scale calibration datasets or complex models. In addition, using the Group container may result in slight differences in the output compared to using independent processors, but this usually does not cause accuracy issues.
