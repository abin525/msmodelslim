# FAQ

## 1. Why does my program display "Killed" and exit abnormally?

When the msModelSlim tool is used to run inference quantization, the following error information is displayed:

```text
Killed
...
[Error] TBE Subprocess[task_distribute] raise error[], main process disappeared!
...
```

### Solution

Check whether your process is killed by another user or whether the same NPU resource is preempted by another user. Generally, if no other user preempts system resources, the possible cause is that the NPU memory or system memory is insufficient. You can run the following commands to view system logs, check the system memory, and clear the system memory.

```shell
# dmesg: View the processes terminated by the kernel or the processes terminated due to insufficient memory.
dmesg | grep -A 3 -B 1 -i "killed process\|oom-kill"

# Checking the system memory
watch free -h

# Clear the cache and memory. In some scenarios, the sudo permission may be required.
sync && echo 3 > /proc/sys/vm/drop_caches

# Stop all Python processes. In some scenarios, the sudo permission may be required.
pkill python
```

## 2. Why is a message displayed indicating that the pydantic version conflicts during installation?

msModelSlim depends on pydantic 2.10.1 or later. Ensure that the pydantic version in the environment meets this requirement.

### Error information during pip installation

```text
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
check-wheel-contents 0.6.0 requires pydantic~=2.0, but you have pydantic 1.0 which is incompatible.
```

### Solution

Upgrade pydantic or uninstall other software packages that depend on pydantic of an earlier version in the environment until there is no version conflict.

## 3. Why is an error reported during msModelSlim installation?

### 3.1 An error is reported when the accelerate dependency library is automatically installed.

msModelSlim depends on the accelerate library to support multi-device running. Therefore, it is written into the requirements.txt file. During installation, accelerate is automatically downloaded using pip.

The first known cause is that some Python 3.8 environments conflict with accelerate. The error information is as follows:

```text
ERROR: Could not find a version that satisfies the requirement puccinialin (from versions: none)
```

In this case, you can upgrade the Python environment to Python 3.9 or later.

If the Python version has been upgraded to 3.9 or later but the error persists, the possible cause is that the OS version is too early, resulting in the failure to install the sub-dependency of `hugginface_hub`. The error information is as follows:

```text
error: subprocess-exited-with-error
```

In this case, you can upgrade the OS version or run the following command to avoid the problem:

```bash
pip install "huggingface_hub==0.20.3"
pip install accelerate
```

Note that `huggingface_hub==0.20.3` is not the version recommended by `accelerate` and may cause other compatibility issues. Therefore, this solution is for reference only. `msModelSlim` is not responsible for any problems caused by this solution.

## 4. Why is the error message "**PTA call acl api failed. *** The param dtype not implemented for DT_BFLOAT16, should be in dtype support list [\*\*\*]**" displayed during weight quantization?

Some Ascend hardware (such as Atlas 300I/300T series) supports only float16 inference. If the model weights are quantized to `bfloat16` precision, the quantization may fail.

### Solution

Change the value of `torch_dtype` in the `config.json` file in the model weight path to `float16` for quantization.

## 5. Why is the error message "**RuntimeError: The Inner error is reported as above. The process exits for this inner error, and the current working operator name is InplaceIndexAdd.**" displayed when the weight is quantized on the 300I/300T series hardware?

### Cause

When traditional quantization (V0) is performed on the 300I/300T series hardware, the JIT compilation mode is incompatible with the hardware. As a result, the `InplaceIndexAdd` operator fails to be compiled, and a runtime error occurs.

### Solution

In the traditional quantization (V0) model quantization script (in the `msmodelslim/example` directory), add `torch_npu.npu.set_compile_mode(jit_compile=False)` to disable the JIT compilation mode.

**Example**

```python
import torch_npu

# Add the following code to the beginning of the quantization script:
torch_npu.npu.set_compile_mode(jit_compile=False)

# Then, perform quantization.
# ...Follow-up quantization code.
```
