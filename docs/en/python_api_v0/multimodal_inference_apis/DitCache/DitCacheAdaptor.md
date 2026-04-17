# DitCacheAdaptor: DiT model cache adapter

## 1. Function

The Diffusion Transformer (DiT) cache adapter class is used to optimize the inference performance of the DiT model. It reduces the amount of computation by caching and reusing intermediate computation results, improving inference efficiency while maintaining generation quality.

This chapter describes the following APIs:
- Automatically searches for the optimal cache configuration.
- Supports incremental computation and result reuse.
- Provides a built-in quality evaluation mechanism.
- Saves and reuses search configurations.

## 2. API Reference

### 2.1 Class definition
```python
class DitCacheAdaptor:
    def __init__(self, 
                 pipeline,
                 config: Optional[DitCacheSearchConfig] = None,
                 dit_block_path: str = "transformer.transformer_blocks")
```

### 2.2 Parameter specifications

| Parameter| Type| Mandatory/Optional| Description| Default Value|
|--------|------|-----------|------|--------|
| pipeline | OpenSoraPipeline | Yes| Model pipeline instance, which must contain transformer blocks.| - |
| config | DitCacheSearchConfig | No| Cache search configuration object.| None |
| dit_block_path | str | No| Access path of transformer blocks in the pipeline.| "transformer.transformer_blocks" |

### 2.3 Exception handling

- `ValueError`: This exception is thrown when the input parameter is invalid. The possible causes are as follows:
  - The config is not of the DitCacheSearchConfig type.
  - The dit_block_path format is invalid or empty.
  - The transformer blocks in the specified path cannot be accessed.
  - The transformer blocks are not of the nn.ModuleList type or are empty.

### 2.4 Method description

#### 2.4.1 set_timestep_idx

```python
@classmethod
def set_timestep_idx(cls, t_idx: int) -> None
```

Sets the index of the current time step. This method must be called at the beginning of each **timestep**.

##### Parameter
- t_idx (int): index of the current time step.

##### Exception
- `ValueError`: This exception is thrown if this method is not called before the forward propagation of the DiT block.

#### 2.4.2 search

```python
def search(self,
          run_pipeline_and_save_videos: Callable,
          prompts_num: int = 1) -> DitCacheConfig
```

Searches for the optimal cache policy based on the cache configuration.

##### Parameters

| Parameter                  | Type        | Description                                          | Default Value| Remarks                                                                |
|------------------------|--------------|------------------------------------------------|--------|----------------------------------------------------------------------|
| `run_pipeline_and_save_videos` | `Callable`   | Function for running the pipeline and returning the generated video.                    | None    | Input parameter: `pipeline (OpenSoraPipeline)`<br>Return value: `List[np.ndarray]`. The shape of each video is `(num_frames, h, w, c)`.|
| `prompts_num`           | `int`        | Number of generated videos.                                | `1`    | Controls the number of generated videos.                                                  |


##### Response value.

The return value is an object `DitCacheConfig` used to configure the DiT cache mechanism, which contains the following fields:

| Field              | Type  | Description                                          |
|--------------------|--------|------------------------------------------------|
| `cache_step_start`     | `int` | Time step when the cache starts to be used.                             |
| `cache_step_interval`  | `int` | Time step interval for cache calculation. The cache is recalculated at a specified interval.             |
| `cache_block_start`    | `int` | Index of the block where the cache starts. The value `0` indicates that the cache starts from the first block.       |
| `cache_num_blocks`     | `int` | Number of blocks to be cached                                |


#### 2.4.3 `update_cache_config`

This function is used to manually update the current cache policy configuration, including the start block, number of blocks, and time step parameters. This method can be called to directly apply a specified cache policy without the need to perform a search again.

```python
def update_cache_config(self,
                        cache_block_start: int,
                        cache_num_blocks: int,
                        cache_step_start: int,
                        cache_step_interval: int)
```

##### Parameters

| Parameter              | Input/Output| Type  | Description                        |
|--------------------|------------|--------|------------------------------|
| `cache_block_start`    | Input      | `int` | Index of the block to be cached (starting from 0)    |
| `cache_num_blocks`     | Input      | `int` | Number of blocks to be cached                  |
| `cache_step_start`     | Input      | `int` | Time step from which caching is enabled              |
| `cache_step_interval`  | Input      | `int` | Interval for recalculating the cache        |

##### Example

```python
from msmodelslim.pytorch.multi_modal.dit_cache import DitCacheAdaptor, DitCacheSearchConfig

# Create an adaptor and add the caching function to the DiT model.
adaptor = DitCacheAdaptor(pipeline)

# Set the cache configuration.
cache_config = dict(
    cache_block_start=2,
    cache_num_blocks=4,
    cache_step_start=10,
    cache_step_interval=5
)
adaptor.update_cache_config(**cache_config)

# Using a Pipeline to Perform Inference and Generate Videos
...
```



## 3. Usage Instruction

### 3.1 Basic Example

```python
# 1. Import necessary classes.
from msmodelslim.pytorch.multi_modal.dit_cache import DitCacheAdaptor, DitCacheSearchConfig

# 2. Define the function for running the pipeline.
def run_pipeline_and_save_videos(pipeline):
    """Run the pipeline and return the generated video list."""
    positive_prompt = "(masterpiece), (best quality), (ultra-detailed), {}"
    
    videos = pipeline(
        positive_prompt.format("a dog running on the beach"),
        num_frames=29,
        height=480,
        width=640,
        num_inference_steps=100,
        guidance_scale=7.5
    ).images
    
    return videos

# 3. Configure and initialize the cache adapter.
config = DitCacheSearchConfig(
    cache_ratio=1.3, # Cache acceleration ratio
    num_sampling_steps=100 # Number of sampling steps
)
cache_adaptor = DitCacheAdaptor(pipeline, config)

# 4. Perform cache configuration search.
searched_config = cache_adaptor.search(
    run_pipeline_and_save_videos=run_pipeline_and_save_videos,
    prompts_num=1
)
```

### 3.2 Usage Process
1. Initialize the DitCacheAdaptor instance.
2. In the diffusion loop, set_timestep_idx() is called at the beginning of each time step.
3. Call the search() method to search for cache configurations.
4. Use the returned cache configuration for inference.

### **3.3 Precautions**

1. **The timestep must be set.**
    Call `DitCacheAdaptor.set_timestep_idx(step_id)` at the beginning of each timestep. This is usually performed in the denoising loop of the model. The following is an example:
    ```python
    for step_id, t in enumerate(timesteps):
        DitCacheAdaptor.set_timestep_idx(step_id) # This function must be called at the beginning of each timestep.
        model_output = pipeline(...)
    ```

1. **Search configuration**

    The recommended value of cache_ratio is 1.3, which indicates the expected acceleration ratio. The search process, including calibration video generation and configuration evaluation, may take a long time. You are advised to run the search process on a device with good performance.

2. **Configuration saving and reuse**

    The configuration obtained through search can be saved as a JSON file. In the same scenario, the configuration can be directly loaded and used without the need to perform search again.

3. **Application Scenario**

    Currently, the 29x480p and 93x720p scenarios are supported. The acceleration ratio can reach about 1.3 times while maintaining the generation quality. In different scenarios, you may need to search for the optimal configuration again.

4. **Parameter consistency**

    Ensure that the same model parameter configuration is used during search and inference. When the optimized cache configuration is applied to inference, ensure that the model and data processing procedure are consistent with those during search, including but not limited to the number of sampling steps and image size.

## 4. Principles

### 4.1 Theoretical Basis

#### 4.1.1 Basic assumptions
DiT cache optimization is based on the following core ideas:
- During the diffusion process, the output changes of the transformer block at adjacent time steps are gradual.
- The computation results of some blocks can be obtained in an incremental manner, without the need to completely recalculate the results.

#### 4.1.2 Mathematical model
In the diffusion model, let $h_{t,i}$ denote the hidden state output of the $i$th transformer block at time step $t$:

$$ h_{t,i} = \mathcal{F}_i(h_{t,i-1}), \quad i \in [1,N] $$

Where:
- $\mathcal{F}_i$ denotes the transformation function of the $i$th transformer block.
- $N$ is the total number of transformer blocks.
- $t \in [0,T]$ is the diffusion time step, and $T$ is the total number of time steps.

### 4.2 Incremental computation

#### 4.2.1 Definition of interval difference
For any block interval $[i,j]$, the output difference is defined as:

$$ \Delta_{t,[i:j]} = h_{t,j} - h_{t,i}, \quad 1 \leq i < j \leq N $$

This represents the cumulative transformation effect from the $i$th block to the $j$th block.

#### 4.2.2 Continuity Assumption
During the diffusion process, the outputs of transformer blocks at adjacent time steps exhibit local continuity:

$$ \|\Delta_{t,[i:j]} - \Delta_{t-1,[i:j]}\| \leq \epsilon, \quad \forall t > 0 $$

where $\epsilon$ is a small positive number, representing the acceptable error range.

#### 4.2.3 Incremental Approximation
Based on the continuity assumption, the current time step can be approximated using the difference from the previous time step:

$$ h_{t,j} = h_{t,i} + \Delta_{t,[i:j]} \approx h_{t,i} + \Delta_{t-1,[i:j]} $$

### 4.3 Caching Strategy

#### 4.3.1 Basic Computation
For the starting block $(i = block\_start)$, the computation is performed directly:

$$ h_{t,i} = \mathcal{F}_i(h_{t,i-1}) $$

#### 4.3.2 Incremental Update Mechanism
At the cache update time point $(t \bmod interval = 0)$, the interval difference is computed and stored:

$$ \Delta_{t,[i:j]} = \mathcal{F}_{[i:j]}(h_{t,i}) - h_{t,i} $$

where $\mathcal{F}_{[i:j]}$ denotes the composite transformation from block $i$ to $j$.

#### 4.3.3 Incremental Reconstruction Process
During the cache reuse period $(t \bmod interval \neq 0)$, the output is reconstructed using the stored differences:

$$ h_{t,j} = h_{t,i} + \Delta_{t-\delta t,[i:j]}, \quad \delta t = t \bmod interval $$

### 4.4 Engineering Implementation

#### 4.4.1 Core Architecture
The caching mechanism is implemented by replacing the forward method of the DiT block:

```python
def _add_cache_to_dit_block(self, dit_blocks: nn.ModuleList):
    """Add caching logic to the transformer block.
    
    The caching process is as follows:
    1. Basic condition check:
       - t_idx < cache_step_start: uses the original forward.
       - Cache disabled: The original forward is used.
    
    2. Processing based on the block position:
       - Basic block (index = cache_block_start): Compute and cache the input.
       - Intermediate blocks: Return the placeholder DitCacheDummy.
       - Reused block (index = cache_block_start + cache_num_blocks – 1):
         Reconstruct the output using the cached delta.
       - Other blocks: Use the original forward.
    """
```

#### 4.4.2 Key Implementation Details

##### Basic block processing
```python
# Basic block processing
if _block_idx == blk_start:
    self.cache[START_HIDDEN_KEY] = hidden_states
    
    if is_step_to_store_cache:
        return orig_forward(hidden_states, *args, **kwargs)
    else:
        return DitCacheDummy()
```

##### Reused block processing
```python
# Reused block processing
elif _block_idx == blk_end:
    last_block_hidden = self.cache.pop(START_HIDDEN_KEY)
    
    if is_step_to_store_cache:
        hidden_states = orig_forward(hidden_states, *args, **kwargs)
        delta = hidden_states - last_block_hidden
        self.cache[DELTA_HIDDEN_KEY] = delta
        return hidden_states
    else:
        return self.cache[DELTA_HIDDEN_KEY] + last_block_hidden
```

#### 4.4.3 Configuration Parameters
Key control parameters of the cache mechanism:
- `cache_step_start`: time step when the cache starts to be used.
- `cache_step_interval`: cache update interval.
- `cache_block_start`: start position of the cache block.
- `cache_num_blocks`: number of cached blocks.

#### 4.4.4 Implementation Precautions
1. `set_timestep_idx()` must be called at the beginning of each time step.
2. Ensure that the cache parameters are properly set to avoid affecting the generation quality.
3. Pay attention to the memory usage and clear unnecessary caches in a timely manner.
