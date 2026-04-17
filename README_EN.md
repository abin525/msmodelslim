<h1 align="center">MindStudio ModelSlim</h1>

<div align="center">
  <br />
  <br />
  <img src="docs/assets/modelslim_slogan.png" alt="ModelSlim Slogan" width="340" />
  <p align="center">
    <em>Simple, fast, and lean—msModelSlim is all you need.</em>
  </p>
  <h4>Ascend Model Compression Tool</h4>
  <!-- Use a dividing line instead of the background. -->

[![Release](https://img.shields.io/badge/dynamic/json?logo=gitcode&label=release&logoColor=blue&color=green&query=$.name&url=https://gitcode.com/api/v5/repos/Ascend/msmodelslim/releases/latest)](https://gitcode.com/Ascend/msmodelslim/releases)<br>
[![Forks](https://img.shields.io/badge/dynamic/json?logo=forgejo&label=forks&logoColor=blue&color=blue&query=$.forks_count&url=https://gitcode.com/api/v5/repos/Ascend/msmodelslim?)](https://gitcode.com/Ascend/msmodelslim/members)
[![Stars](https://img.shields.io/badge/dynamic/json?logo=ReverbNation&label=stars&logoColor=yellow&color=yellow&query=$.stargazers_count&url=https://gitcode.com/api/v5/repos/Ascend/msmodelslim)](https://gitcode.com/Ascend/msmodelslim/stargazers)
[![Issues](https://img.shields.io/badge/dynamic/json?logo=gitcode&label=issues&logoColor=blue&color=red&query=$.open_issues_count&url=https://gitcode.com/api/v5/repos/Ascend/msmodelslim)](https://gitcode.com/Ascend/msmodelslim/issues)<br>
[![License](https://img.shields.io/badge/license-MulanPSL--2.0-blue)](https://gitcode.com/Ascend/msmodelslim/blob/master/LICENSE)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Keithwwa/msmodelslim)
<br><br>
[🌐 Project homepage](https://gitcode.com/Ascend/msmodelslim) |
[📖 Tool documentation](https://msmodelslim.readthedocs.io/zh-cn/latest/) |
[🔥 Latest updates](#Latest news) |
[🤔 Report an issue](https://gitcode.com/Ascend/msmodelslim/issues/new)
<br><br>
</div>

## What's New

### March 2026

- msModelSlim supports Glm-4.6V W8A8 quantization.

### February 2026

- msModelSlim supports Qwen3-Omni-30B-A3B-Thinking and Qwen3-Omni-30B-A3B-Instruct W8A8 quantization.
- msModelSlim supports Qwen2.5-Omni-7B W8A8 quantization.
- msModelSlim supports Qwen3.5-397B-A17B W8A8 quantization.
- msModelSlim supports GLM-5 W4A8 quantization.
- msModelSlim supports one-click quantization optimization.

### January 2026

- msModelSlim supports Qwen3-VL-32B-Instruct W8A8 quantization.

<details>
<summary>📋 Release history (Click to expand)</summary>

### December 2025

- msModelSlim supports automatic tuning based on the feedback of quantization accuracy, and can automatically search for the optimal quantization configuration based on the accuracy requirements.
- msModelSlim supports quantization of multi-modal understanding models and supports the access of multi-modal understanding models for quantization.
- msModelSlim supports one-click quantization of multi-card models and supports distributed layer-wise quantization, improving the quantization efficiency of large models.
- msModelSlim supports DeepSeek-V3.2 W8A8 quantization, which can be executed with 64 GB GPU memory and 100 GB memory on a single card.
- msModelSlim supports DeepSeek-V3.2-Exp W4A8 quantization, which can be executed with 64 GB GPU memory and 100 GB memory on a single card.
- msModelSlim supports Qwen3-VL-235B-A22B W8A8 quantization.

### November 2025

- msModelSlim supports plugin-based model adaptation and configuration registration, and supports dependency pre-check.

### Oct 2025

- msModelSlim supports Qwen3-235B-A22B W4A8 and Qwen3-30B-A3B W4A8 quantization. The vLLM Ascend supports the deployment guide for quantized model inference.

### September 2025

- msModelSlim supports DeepSeek-V3.2-Exp W8A8 quantization, which can be executed with 64 GB GPU memory and 100 GB memory on a single card.
- msModelSlim has resolved the issue that abnormal tokens such as "game copy" frequently occur in Qwen3-235B-A22B under W8A8 quantization. Qwen3-MoE quantization recommendation practice
- msModelSlim supports DeepSeek R1 W4A8 per-channel quantization (prototype).
- msModelSlim supports analysis of quantization-sensitive layers of large models.

### August 2025

- msModelSlim supports one-click quantization of the WAN 2.1 model.
- msModelSlim supports layer-by-layer quantization of foundation models, significantly reducing the memory usage of foundation model quantization.
- msModelSlim supports the SSZ weight quantization algorithm of the foundation model and improves the quantization accuracy by iteratively searching for the optimal scaling factor and offset.

</details>

> Note: The **Prototype** feature has not been fully verified and may be unstable and have bugs. The **beta** feature is a non-commercial feature.

## Overview

MindStudio ModelSlim (msModelSlim) is an affinity compression tool with acceleration as the goal, compression as the technology, and Ascend as the foundation. It includes a series of inference optimization technologies such as quantization and compression, aiming to accelerate large language dense models, MoE models, multimodal understanding models, and multimodal generative models.

Ascend AI model development users can flexibly call Python APIs to adapt algorithms and models, optimize accuracy and performance, and export models in different formats. Models can run on Ascend AI Processors through inference frameworks such as MindIE and vLLM Ascend.

## Directory Structure

The key directories are as follows. For details about the directories, see [Directory Files] (docs/zh/dir_structure.md).

```text
⊿config # Configuration file
⊿docs #Document directory
⊿example #Case directory
?? lab_calib # calibration dataset
⊿lab_practice # Best practice
├─msmodelslim
│ ⊿app # Application
│ ⊿cli # Command lines and interfaces
│ ⊿core # Other quantization modules and components
│ ⊿infra # Quantization infrastructure
│ ⊿model # Model adaptation
│  ├─quant           
│ │ ⊿ir # Quantization mode
│ │ ⊿processor # Algorithm
│ ⊿utils # Common infrastructure
◾test # Test directory.
```

## Release Notes

The msModelSlim release notes include the msModelSlim software version mapping, software package download, and feature updates of each version. For details, see [Release Notes] (https://msmodelslim.readthedocs.io/ en-us /latest/zh/appendix/release_notes/).

## Environment Deployment

For details about the installation procedure, see the [msModelSlim Installation Guide](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/getting_started/install_guide/).

## Quick Start

The quick start aims to help users quickly complete the quantization of foundation models in one-click mode.

For details, see [Quick Start](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/getting_started/quantization_quick_start/).

## Function Description

### Model Support Matrix

The model support matrix aims to present the adaptation of different functions and models in different scenarios in a table.

For details, see [Model Support Matrix](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/model_support/foundation_model_support_matrix/).

### Function guide

The function guide provides function description and usage instructions based on the function support of msModelSlim in different architectures.

For details, see [Tool Documentation](https://msmodelslim.readthedocs.io/zh-cn/latest/). In the navigation pane on the left, select the specific function to view its description.

### Self-Quantization

This guide provides instructions for developers who need to connect their own models to msModelSlim and perform one-click quantization.

For details, see [Model Access Guide](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/developer_guide/integrating_models/).

### Case Collection

The cases are based on actual application scenarios and provide textual descriptions and code examples to help users quickly get familiar with the usage of msModelSlim in specific scenarios, including some accuracy tuning methods. The cases will be continuously improved.

<table>
  <thead>
    <tr>
      <th>Case Category</th>
      <th>Case Name</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4"><strong>Quantization accuracy tuning</strong></td>
      <td>w8a8 accuracy tuning policy</td>
      <td><a href="https://msmodelslim.readthedocs.io/zh-cn/latest/zh/case_studies/w8a8_accuracy_tuning_policy/">w8a8 accuracy tuning policy guide</a></td>
    </tr>
    <tr>
      <td>w8a16 accuracy tuning policy</td>
      <td><a href="https://msmodelslim.readthedocs.io/zh-cn/latest/zh/case_studies/w8a16_accuracy_tuning_policy/">w8a16 accuracy tuning policy guide</a></td>
    </tr>
    <tr>
      <td>Quantization accuracy tuning in the v1 framework</td>
      <td><a href="https://msmodelslim.readthedocs.io/zh-cn/latest/zh/case_studies/quantization_precision_tuning_guide/">v1 framework accuracy tuning guide</a></td>
    </tr>
    <tr>
      <td>Qwen3-32B accuracy tuning in the v1 framework</td>
      <td><a href="https://msmodelslim.readthedocs.io/zh-cn/latest/zh/case_studies/qwen3_32b_w8a8_precision_tuning_case/">v1 framework Qwen3-32B w8a8 accuracy tuning case</a></td>
    </tr>
    <tr>
      <td><strong>Sparse quantization debugging</strong></td>
      <td>Sparse quantization accuracy debugging cases</td>
      <td><a href="https://msmodelslim.readthedocs.io/zh-cn/latest/zh/case_studies/sparse_quantization_accuracy_tuning_cases/"> Sparse quantization accuracy debugging methods and cases</a></td>
    </tr>
    <tr>
      <td><strong>Weight conversion</strong></td>
      <td>msModelSlim: A Guide to Converting Quantized Weights to AutoAWQ&AutoGPTQ</td>
      <td><a href="https://msmodelslim.readthedocs.io/zh-cn/latest/zh/case_studies/msmodelslim_quantized_weight_to_autoawq_autogptq/"> Quantized Weight Format Conversion Guide</a></td>
    </tr>
    <tr>
      <td><strong>Inference deployment</strong></td>
      <td>Quantized weight usage cases in the acceleration library and MindIE-Torch</td>
      <td><a href="https://msmodelslim.readthedocs.io/zh-cn/latest/zh/case_studies/quantization_weight_use_cases_in_acceleration_and_mindie_torch/"> How to use quantized weights in the inference acceleration library</a></td>
    </tr>
  </tbody>
</table>

## FAQ

For details about related FAQs, visit [FAQ](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/appendix/faq/).

## Contribution

For details, see [Contribution Guide](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/appendix/CONTRIBUTING/).

## Security Declaration

This document describes the security hardening information, public network addresses, and communication matrix of the msModelSlim tool. For details, see [Security Statement of msModelSlim](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/appendix/security_statement/).

## Disclaimer

### To the Users of msModelSlim

- This tool is intended solely for debugging and development. You are responsible for any risks and should carefully review the following information:
  - The third-party open-source software, such as transformers and PyTorch, on which the msModelSlim tool depends, is provided and maintained by third-party communities. The fixing of issues caused by the third-party open-source software depends on the contributions and feedback of the related communities. You understand that the msModelSlim repository does not guarantee that the issues of third-party open-source software will be fixed, nor does it guarantee that all vulnerabilities and errors of third-party open-source software will be tested or corrected.
  - When you use the msModelSlim tool, the tool usually reads the model weights downloaded from the Internet from the hard disk (using the command line parameters or configuration files you provide). Using untrusted model weights may cause unknown security risks. It is recommended that you use methods such as SHA256 verification to ensure that the model weights are trusted before passing them to the tool.
  - For security and least privilege reasons, you are not advised to use the msModelSlim tool as a high-privilege account such as root. You are advised to install and execute the tool as a common user.
    - Users must ensure the principle of least privilege (for example, do not allow other users to write data, and do not allow 666 or 777 permissions).
    - When using the msModelSlim tool, ensure that the umask value of the user is greater than or equal to 0027. Otherwise, the permission on the directory and files where the generated quantized model data is stored will be too high.
      - To view the umask value, run the umask command.
      - To change the umask value, run the umask new value command.
    - Ensure that the original model data and quantized model data are stored in the current user directory that does not contain soft links. Otherwise, security issues may occur.
  - Data processing and deletion: Users are responsible for managing and deleting any data generated while using this tool. Users are advised to delete such data promptly after use to prevent information leakage.
  - Data confidentiality and transmission: Users understand and agree not to share or transmit any data generated by this tool. The tool and its developers are not liable for any information leakage, data leakage, or other adverse consequences caused thereby.
  - User input security: Users must ensure the security of the entered commands and bear any security risks or losses caused by improper input. The tool and its developers are not liable for issues caused by incorrect command usage.
- Disclaimer scope: This disclaimer applies to all individuals and entities using this tool. By using the tool, you acknowledge and accept this statement and assume all risks and responsibilities arising from its use. If you do not agree, please stop using the tool immediately.
- Before using this tool, please read and understand the above disclaimer carefully. If you have any questions, contact the developer.

### To Data Owners

If you do not want your dataset to be mentioned in the models of msModelSlim, or you want to update the description of your dataset in the models of msModelSlim, please submit an issue on GitCode. msModelSlim will delete or update the description of your dataset according to your issue. We sincerely appreciate your understanding and contributions to msModelSlim.

## LICENSE

For details about the license of the msModelSlim product, see [LICENSE](LICENSE).

The documents in the docs directory of the msModelSlim product are licensed under CC-BY 4.0. For details, see [LICENSE](docs/zh/LICENSE).

## Contribution Statement

1. Submitting bug reports: If you find a vulnerability that does not have a security issue in msModelSlim, search for the vulnerability in the Issues of the msModelSlim repository to check whether the vulnerability has been submitted. If the vulnerability is not found, you can create a new issue. If you discover a security-related problem, do not disclose it publicly. Please refer to the security handling guidelines for details. All error reports must include complete information about the issue.
2. Security issue handling: For guidance on handling security issues in this project, please contact the core team via email for instructions.
3. Resolving existing issues: Browse open Issues to identify issues that need attention, and attempt to fix them.
4. **Proposing new features**: Use the **Feature** label when creating an issue for a new feature. We will review and confirm proposals periodically.
5. Start contributing: 
  a. Fork the repository of this project. 
  b. Clone it to your local machine. 
  c. Create a development branch. 
  d. Local testing: Before submitting the code, ensure that all unit tests, including new test cases, are passed. 
  e. Commit the code. 
  f. Create a pull request. 
  g. Code review: Modify the code according to review comments and resubmit your changes. This process may involve multiple rounds of iteration. 
  h. When your PR is approved by a sufficient number of reviewers, the committer will perform the final review. 
  i. After your PR is approved and all tests pass, the CI system will merge it into the project's main branch.

## Suggestions and Feedback

You are welcome to contribute to the community. If you have any questions or suggestions, please submit a [Issues](https://gitcode.com/Ascend/msmodelslim/issues). We will reply as soon as possible. Thank you for your support.

## Acknowledgments

msModelSlim is jointly contributed by the following departments of Huawei and Ascend ecosystem partners:

Huawei:

- Computing Product Line
- 2012 Labs

Thank you for every PR from the community. You are welcome to contribute to msModelSlim.

## About the MindStudio Team

The Huawei MindStudio full-pipeline development toolchain team is dedicated to providing an end-to-end solution for building Ascend AI applications, accelerating the processes of training, inference, and operator development. You can learn more about the Huawei MindStudio team through the following channels:
<div style="display: flex; align-items: center; gap: 10px;">
    <span>Ascend Forum: </span>
    <a href="https://www.hiascend.com/forum/" rel="nofollow">
        <img src="https://camo.githubusercontent.com/dd0b7ef70793ab93ce46688c049386e0755a18faab780e519df5d7f61153655e/68747470733a2f2f696d672e736869656c64732e696f2f62616467652f576562736974652d2532333165333766663f7374796c653d666f722d7468652d6261646765266c6f676f3d6279746564616e6365266c6f676f436f6c6f723d7768697465" data-canonical-src="https://img.shields.io/badge/Website-%231e37ff?style=for-the-badge&amp;logo=bytedance&amp;logoColor=white" style="max-width: 100%;">
    </a>
    <span style="margin-left: 20px;">Ascend Assistant: </span>
    <a href="https://gitcode.com/Ascend/msmodelslim/blob/master/docs/assets/assistant.png">
        <img src="https://camo.githubusercontent.com/22bbaa8aaa1bd0d664b5374d133c565213636ae50831af284ef901724e420f8f/68747470733a2f2f696d672e736869656c64732e696f2f62616467652f5765436861742d3037433136303f7374796c653d666f722d7468652d6261646765266c6f676f3d776563686174266c6f676f436f6c6f723d7768697465" data-canonical-src="./docs/assets/assistant.png" style="max-width: 100%;">
    </a>
    <span style="margin-left: 20px;">MindStuido official account: </span>
    <img width="100" src="./docs/assets/officialAccount.jpg"/>
</div>
Send "communication group" to the official account to obtain the QR code of the technical communication group.
