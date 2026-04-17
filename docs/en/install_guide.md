# msModelSlim Installation Guide

## Installation Description
This document describes how to install the msModelSlim tool.

## Prepare for installation.
Prepare the Python environment. Python 3.8 or later is required.
> Note: In some Python 3.8 environments, an exception occurs when msmodelslim is installed. The error message indicates that the accelerate dependency fails to be installed. You can upgrade Python to 3.9 to solve this problem.

## Installation Procedure

Note: When using the msmodelslim command line tool, do not run the msmodelslim command in the msmodelslim source code directory. Otherwise, the source code path may conflict with the installation path when the Python module is imported, resulting in an error during command execution.

#### Installation on Atlas A2 training and inference products and Atlas A3 training and inference products

```shell
# 1. git clone msmodelslim code
git clone https://gitcode.com/Ascend/msmodelslim.git

# 2. Go to the msmodelslim directory and run the installation script.
cd msmodelslim
bash install.sh
```

#### Installation on Atlas 300I Duo series products

Prerequisites: CANN has been installed and environment variables have been set.

Note:

1. The Atlas 300I Duo card supports only single-device single-processor quantization.

2. If you need to perform sparse quantization and compression, install CANN (8.2.RC1 or later).

Download [CANN](https://www.hiascend.com/developer/download/community/result?module=cann) and select the corresponding version based on the system architecture (AArch64 or x86_64). For details about the installation method, see the https://www.hiascend.com/document/detail/zh/canncommercial/82RC1/softwareinst/instg/instg_0008.html?Mode=PmIns&InstallType=local&OS=Debian&Software=cannToolKit.

```shell
# 1. git clone msmodelslim code
git clone https://gitcode.com/Ascend/msmodelslim.git

# 2. Go to the msmodelslim directory and run the installation script.
cd msmodelslim
bash install.sh

# Note: If sparse quantization and compression are required, perform the following operations.
# 3. Go to the site_packages package management path in the Python environment. In the path, ${python_envs} indicates the Python environment path.
cd ${python_envs}/site-packages/msmodelslim/pytorch/weight_compression/compress_graph/  
# The following uses /usr/local/ as the user's home directory and Python 3.11.10 as an example.
cd /usr/local/lib/python3.11/site-packages/msmodelslim/pytorch/weight_compression/compress_graph/

# 4. Compile the weight_compression component. In the command, ${install_path} indicates the installation directory of the CANN software.
sudo bash build.sh ${install_path}/ascend-toolkit/latest

# 5. The build folder is generated after the compilation in the previous step. Grant related permissions to the build folder.
chmod -R 550 build
```

## Configuration After Installation

If the Ascend NPU is used, perform the following configurations:

### Install CANN.

Download [CANN](https://www.hiascend.com/developer/download/community/result?module=cann) and select the aarch64 or x86_64 version based on the system. For details about the installation method, see the CANN installation guide (https://www.hiascend.com/document/detail/zh/canncommercial/82RC1/softwareinst/instg/instg_0008.html?Mode=PmIns&InstallType=local&OS=Debian&Software=cannToolKit).

### PTA installation

For details about how to install PyTorch, see the [Ascend Extension for PyTorch](https://www.hiascend.com/document/detail/zh/Pytorch/710/configandinstg/instg/insg_0004.html) configuration and installation.

## Uninstallation

```
pip uninstall msmodelslim -y
```
