## set_timestep_idx()

### Function
In time-step quantization, different quantization policies (w8a8 static or w8a8 dynamic) need to be used for different time steps. This function is used to set the current time step of quantization.

### Prototype
```python
set_timestep_idx(t_idx: int)
```

### Parameters
| Parameter| Input/Return| Description| Constraints|
| ------ | ---------- | ---- | -------- |
| t_idx | Input| Current time step of multimodal generation model inference.| Mandatory.<br>Data type: int|

### Example
```python
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.timestep.manager import TimestepManager

# Defining the time step sequence
timesteps = [0, 10, 20, 30, 40, 50] # Example time steps

for step_id, t in enumerate(timesteps):
    # Setting the current time step index
    TimestepManager.set_timestep_idx(step_id)

    # Model Inference
    model_output = pipeline(
        prompt="Generate an image of a cat.",
        num_inference_steps=50,
        guidance_scale=7.5
    )
```
