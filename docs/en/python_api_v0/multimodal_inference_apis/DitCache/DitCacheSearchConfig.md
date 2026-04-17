## DitCacheSearchConfig

### Function
DiT cache search parameter configuration class, which saves the configuration parameters used for cache search.

### Prototype
```python
class DitCacheSearchConfig(cache_ratio=1.3, dit_block_num=None, num_sampling_steps=None)
```

### Parameters

| Parameter               | Input/Return| Description      | Constraints                                                        | How to Use                                                  |
|---------------------|--------------|------------|------------------------------------------------------------------|------------------------------------------------------------|
| `cache_ratio`       | Input        | Acceleration ratio    | **Optional**.<br>Data type: `float`.<br>Default value: 1.3<br>Value range: (1.0, 2.0)        | Controls the acceleration ratio of the cache application. A larger value indicates a more obvious expected acceleration effect.    |
| `dit_block_num`     | Input        | Number of DiT blocks | **Optional**.<br>Data type: `int`.<br>Default value: `None`                | Generally, the value is automatically set by the system and does not need to be manually specified.                        |
| `num_sampling_steps`| Input        | Number of sampling steps  | **Mandatory**.<br>Data type: `int`.<br>Must be a positive integer.                  | The value must be the same as the number of sampling steps during actual inference.                            |


### Example
```python
from msmodelslim.pytorch.multi_modal.dit_cache import DitCacheSearchConfig

# Sets the search configuration.
config = DitCacheSearchConfig(
    cache_ratio=1.3,
    num_sampling_steps=100
)
```

### Precautions

1. The cache_ratio should be set within a reasonable range. An excessively large value may cause quality degradation.
2. The time complexity of the search process is in direct proportion to num_sampling_steps.
