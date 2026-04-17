# FAQ
## 1. Why does my program display "Killed" and exit abnormally?

When the msModelSlim tool is used to run inference quantization, the following error information is displayed:
```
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
```
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
check-wheel-contents 0.6.0 requires pydantic~=2.0, but you have pydantic 1.0 which is incompatible.
```

### Solution

Upgrade pydantic or uninstall other software packages that depend on pydantic of an earlier version in the environment until there is no version conflict.

## 3. Why is a message displayed indicating that accelerate fails to be installed when msModelSlim is installed in the Python 3.8 environment?

msModelSlim depends on the accelerate library to support multi-device running. Therefore, accelerate is written into the requirements.txt file, and is automatically downloaded using pip during installation.
However, some Python 3.8 environments do not support accelerate due to compatibility issues, which may cause the installation to fail.

### Error information during pip installation

```
ERROR: Could not find a version that satisfies the requirement puccinialin (from versions: none)
```

### Solution

Upgrade the Python environment to Python 3.9.
