# Project Directory Structure Overview

The msModelSlim project has witnessed the development of AI from small models to large models.

In the early stage, it supported compression functions such as pruning, distillation, and quantization of small models. When large models emerged, the focus gradually shifted to quantization of large models.

msModelSlim supports widely used large model quantization algorithms, such as Smooth Quant, GPTQ, and HQQ.

However, as the structure of large models becomes increasingly complex, the quantization bit width has entered the 4-bit or even lower-bit era. A single algorithm can no longer meet both performance and accuracy requirements. As a result, composite strategies have become the norm.

On the other hand, the number of large models is increasing sharply. Therefore, it is urgent to improve the usability of tools, improve the quantization tuning efficiency, and reduce the quantization time of a single model.

To meet the requirements of large model quantization, msModelSlim has developed a hierarchical decoupling framework for large model quantization, which is called the V1 framework. The previous large model quantization methods are classified into the V0 framework.

We recommend that you use the V1 framework and look forward to your participation in building the V1 framework.

The msModelSlim V1 framework is still under development and does not fully cover the capabilities of the V0 framework and small model compression functions. Historical code is still required to fill in the missing functions.

Currently, three sets of code coexist in the msModelSlim code repository. The code is isolated by directory as much as possible, and will be gradually sorted out and unified in the future.

---

# Top-level directory structure of the repository

```text
msmodelslim/
├── ascend_utils/ # Basic dependencies for compression functions such as pruning, quantization, and distillation of small models.
├── config/ # Global configuration directory (V1 framework)
├── docs/ # Project documents, such as the installation guide, quick start, algorithm description, function guide, and case collection.
├── example/ # Quantization examples of each model (mainly the quantization scripts of the V0 framework, but the FAQs about the V1 quantization process are managed in this directory.)
├── lab_calib/ # Quantization calibration dataset examples, such as JSON, JSONL, and images (V1 framework)
├── lab_practice/ # Quantization configuration for best practices of each model (V1 framework)
├── modelslim/ # Compatible with the modelslim alias (V0 framework)
├── msmodelslim/ # Source code
├── precision_tool/ # Pseudo-quantization accuracy evaluation tool (V0 framework)
├── security/ # Basic security check module (V0 framework)
├── test/ # Test cases and scripts.
├── install.sh # Installation script
├── requirements.txt # Third-party dependency list
├── pytest.ini # Test configuration
├── README.md # Project overview and usage description
├── LICENSE # Open source license
├── OWNERS # Code maintenance approval configuration
└── setup.py # Packaging and installation configuration script
```

The V1 framework involves the following directories:

```text
msmodelslim/
├── config/ # Global configuration directory
├── docs/ # Project documents, such as the installation guide, quick start, algorithm description, function guide, and case collection
├── example/ # Quantization examples of each model (mainly the quantization scripts of the V0 framework, but the FAQs about the V1 quantization process are managed in this directory.)
├── lab_calib/ # Quantization calibration dataset examples, such as JSON, JSONL, and images
├── lab_practice/ # Repository of quantization best practices, which manages the verified quantization configurations of each model
├── msmodelslim/ # Source code
├── test/ # Test cases and scripts
├── install.sh # Installation script
├── requirements.txt # Third-party dependency list
├── pytest.ini # Test configuration
├── README.md # Project overview and usage description
├── LICENSE # Open source license
├── OWNERS # Code maintenance approval configuration
└── setup.py # Packaging and installation configuration script
```

> Note: The preceding is the top-level project structure. The source code is mainly stored in the `msmodelslim/` subdirectory.

---

# `msmodelslim/` structure (level-1 directory)

```text
msmodelslim/
├── app/ # Application layer, which provides functions such as one-click quantization, automatic tuning, and model analysis (V1 framework)
├── cli/ # Interface layer, which provides the command line interface and subcommands for each function (V1 framework)
├── common/ # Compression logic irrelevant to the AI framework, such as knowledge distillation, low-rank factorization, and pruning (small model)
├── core/ # Domain layer, which contains the knowledge base of various quantization services (V1 framework)
├── infra/ # Infrastructure layer, which contains the knowledge base of various external dependencies (V1 framework)
├── ir/ # Domain layer, which contains the knowledge base of quantization modes, including the most basic knowledge about quantization, such as W8A8 quantization (V1 framework)
├── mindspore/ # Adaptation and function implementation of the MindSpore framework (V0 framework and small model)
├── model/ # Infrastructure layer, which contains the knowledge base of model adaptation, such as DeepSeek and Qwen (V1 framework)
├── onnx/ # Adaptation and function implementation of the ONNX framework (V0 framework and small model)
├── processor/ # Domain layer, which contains the knowledge base of quantization algorithms, describing how to perform quantization, such as the GPTQ algorithm (V1 framework)
├── pytorch/ # Adaptation and function implementation of the PyTorch framework (V0 framework and small model)
├── quant/ # Multimodal quantization (V0 framework)
├── utils/ # General modules, such as log, configuration, verification, and security (V1 framework)
├── Third_Party_Open_Souce_Software_Notice
└── __init__.py 
```

The V1 framework involves the following directories:

```text
msmodelslim/
├── app/ # Application layer, which provides functions such as one-click quantization, automatic tuning, and quantization analysis
├── cli/ # Interface layer, which provides the command line interface and subcommands for each function
├── core/ # Domain layer, which contains the knowledge base of various quantization services
├── infra/ # Infrastructure layer, which contains the knowledge base of various external dependencies
├── ir/ # Domain layer, which contains the knowledge base of quantization modes, including the most basic knowledge about quantization, such as W8A8 quantization.
├── model/ # Infrastructure layer, which contains the model adaptation knowledge base, such as DeepSeek and Qwen.
├── processor/ # Domain layer, which contains the quantization algorithm knowledge base, describing how to perform quantization, such as the GPTQ algorithm.
├── utils/ # General modules, such as log, configuration, verification, and security.
├── Third_Party_Open_Souce_Software_Notice
└── __init__.py 
```

> Note: The following describes the V1 framework directory in detail.

---

# `app/` directory structure

```text
app/ # Application layer, which provides functions such as one-click quantization, automatic tuning, and quantization analysis.
├── __init__.py
├── analysis/ # Quantization analysis application
│   ├── __init__.py
│ ├── application.py # Service process of quantization analysis
│ └── result_displayer_infra.py # The quantization analysis application raises infrastructure requirements for result display.
├── auto_tuning/ # Automatic tuning application
│   ├── __init__.py
│ ├── application.py # Service process of automatic tuning
│ ├── evaluation_service_infra.py # Automatic tuning raises infrastructure requirements for evaluation.
│ ├── model_info_interface.py # Automatic tuning raises model adaptation requirements for obtaining model information.
│ ├── plan_manager_infra.py # Automatic tuning raises infrastructure requirements for tuning plan management.
│ ├── practice_accuracy_infra.py # Automatic tuning raises infrastructure requirements for caching quantization configuration accuracy.
│ ├── practice_history_infra.py # Automatic tuning raises infrastructure requirements for tuning history management.
│ └── practice_manager_infra.py # Automatic tuning
└── naive_quantization/ # One-click quantization application.
    ├── __init__.py
    ├── application.py # Service process of one-click quantization
    ├── model_info_interface.py # One-click quantization raises the model information obtaining and model adaptation requirements.
    └── practice_manager_infra.py # One-click quantization raises the infrastructure requirements for best practice management.
```

---

# `cli/` directory structure

```text
cli/ # Interface layer, including the CLI and subcommands for each function
├── __init__.py
├── __main__.py # Main entry of the msmodelslim command
├── analysis/ # Quantization analysis subcommands
│   ├── __init__.py
│ └── __main__.py # Entry of the msmodelslim analyze command
├── auto_tuning/ # Automatic tuning subcommands
│   ├── __init__.py
│ └── __main__.py # Entry of the msmodelslim tune command
├── naive_quantization/ # CLI subcommands related to one-click quantization
│   ├── __init__.py
│ └── __main__.py # Entry of the msmodelslim quant command
└── utils.py # General-purpose tool functions
```

---

# `core/` directory structure

```text
core/ # Domain layer, where quantization knowledge is accumulated and managed by domain.
├── __init__.py
├── analysis_service/ # Knowledge base of the quantization analysis service. The quantization analysis service uses specific metrics to analyze specific models to assist in designing quantization solutions for the models.
│   ├── __init__.py
│ ├── interface.py # Definition and protocol of the quantization analysis service.
│ └── pipeline_analysis/ # Quantization analysis service based on the msModelSlim V1 framework pipeline
├── base/ # Basic protocols (to be removed. The existing implementation needs to be moved to the corresponding knowledge base.)
│   ├── __init__.py
│   ├── processor.py
│   └── protocol.py
├── const.py # Constants (to be removed. The existing implementation needs to be moved to the corresponding knowledge base.)
├── context/ # Context knowledge base, which manages and shares the status in the processing flow in a unified manner. You can use the context as a storage space with unlimited capacity.
│   ├── __init__.py
│ ├── base.py # Base class of the context
│ ├── context_factory.py # Context factory
│ ├── interface.py # Context definition and protocol
│ ├── local_dict_context/ # Context based on the local dictionary
│ └── shared_dict_context/ # Context based on the multi-process dictionary
├── graph/ # Knowledge base of the subgraph mode. The quantization algorithm is based on the model structure subgraph of a specific mode. It is a prerequisite for applying the quantization algorithm to match and clearly describe the subgraph in the model.
│   ├── __init__.py
│ └── adapter_types.py # Outlier suppression subgraph pattern (to be expanded. Each subgraph pattern is described in a separate file.)
├── observer/ # Feature statistics knowledge base
│   ├── __init__.py
│ ├── histogram.py # Histogram statistics
│ ├── minmax.py # Min-max statistics
│ └── recall_window.py # Sliding window statistics
├── practice/ # Best practice knowledge base (to be optimized. Currently, only one best practice format is supported.)
│   ├── __init__.py
│ └── interface.py # Best practice definition
├── quant_service/ # Quantization service knowledge base, which converts a floating-point model into a quantized model and generates quantized weights.
│   ├── __init__.py
│ ├── dataset_loader_infra.py # Dataset loading infrastructure requirements proposed by the quantization service
│ ├── interface.py # Quantization service definition and protocol
│   ├── key_info_persistence_infra.py   
│ ├── modelslim_v0/ # LLM quantization service based on the msModelSlim V0 framework
│ ├── modelslim_v1/ # LLM quantization service based on the msModelSlim V1 framework
│ ├── multimodal_sd_v1/ # Quantization service of the multimodal generation model based on the msModelSlim V1 framework
│ ├── multimodal_vlm_v1/ # Quantization service of the multimodal understanding model based on the msModelSlim V1 framework
│ └── proxy/ # Comprehensive quantization service based on the preceding quantization services
├── quantizer/ # Knowledge base for requantization and activation value quantization (to be sorted out)
│   ├── __init__.py
│   ├── attention.py              
│   ├── base.py            
│   ├── impl/                     
│   └── linear.py
├── runner/ # Scheduling knowledge base (to be sorted out)
│   ├── __init__.py
│   ├── base.py
│   ├── dp_layer_wise_runner.py
│   ├── generated_runner.py
│   ├── layer_wise_runner.py
│   ├── model_hook_interface.py
│   ├── pipeline_interface.py
│   └── pipeline_parallel_runner.py
└── tune_strategy/ # Tuning strategy knowledge base. The tuning strategy adjusts the quantization configuration based on the accuracy feedback.
    ├── __init__.py
    ├── base.py # Base class of tuning strategies
    ├── common/ # Common modules of tuning strategies
    ├── dataset_loader_infra.py # Dataset loading requirements raised by tuning strategies
    ├── interface.py # Tuning strategy definition and protocols
    ├── plugin_factory.py # Plugin-based tuning strategy factory
    ├── standing_high/ # High-level tuning strategy
    └── standing_high_with_experience/ # High-level tuning strategy based on expert experience
```

---

# `infra/` directory structure

```text
infra/ # Infrastructure, which meets the external dependency requirements of other components and manages adaptation knowledge.
├── __init__.py
├── dataset_loader/ # Dataset loading infrastructure
├── evaluation/ # Evaluation tool infrastructure
├── analysis_pipeline_loader.py # Pipeline template loading infrastructure based on YAML
├── debug_info_persistence.py # Debugging information persistence infrastructure based on JSON and Safetensors
├── file_dataset_loader.py # File-based LLM dataset loading infrastructure
├── logging_analysis_result_displayer.py # Analysis result display infrastructure based on logs
├── plugin_practice_dirs.py                    
├── service_oriented_evaluate_service.py # Service-based model evaluation service infrastructure
├── vllm_ascend_server.py # Service-oriented infrastructure based on vLLM-Ascend
├── yaml_plan_manager.py # YAML-based tuning plan management infrastructure
├── yaml_practice_accuracy_manager.py # YAML-based tuning accuracy cache management infrastructure
├── yaml_practice_history_manager.py # YAML-based tuning history management infrastructure
├── yaml_practice_manager.py # YAML-based best practice management infrastructure
└── yaml_quant_config_exporter.py # YAML-based quantization configuration export infrastructure
```

---

# `ir/` directory structure

```text
ir/ # Domain layer, which is the knowledge base of quantization modes. The quantization modes are described in the simplest way to replace the floating-point structure.
├── __init__.py
├── qal/ # Data type definition
├── api/ # Quantization and dequantization algorithms of each data type
├── const.py # Common quantization combinations
├── w8a8_static.py # W8A8 static quantization mode
├── w8a8_dynamic.py # W8A8 dynamic quantization mode
└──... # Other quantization modes
```

---

# `model/` directory structure

```text
model/ # Infrastructure layer, which is the knowledge base of model adaptation and meets the model adaptation requirements of other components.
├── __init__.py
├── base.py # Base class for model adaptation.
├── interface.py # Basic protocol for model adaptation
├── interface_hub.py # Protocol routing for model adaptation
├── common/ # Common model logic
├── default/ # Default model adaptation (fallback implementation)
├── deepseek_v3/ # DeepSeek V3 series adaptation
├── deepseek_v3_2/ # DeepSeek V3.2 series adaptation
└──... # Adaptation of other models
```

---

# `processor/` directory structure

```text
processor/ # Domain layer, quantization algorithm knowledge base, integrating quantization analysis, outlier suppression, and structured quantization algorithms
├── __init__.py
├── base.py # Algorithm base class
├── common/ # Common module
├── analysis/ # Quantization analysis algorithm
├── anti_outlier/ # SmoothQuant outlier suppression algorithm
├── quant/ # Structured quantization algorithm
├── quarot/ # QuaRot-related processors
└──... # Other algorithms
```

---

# `utils/` directory structure

```text
utils/ # Common module
├── __init__.py
├── patch/ # External library patches
├── plugin/ # Plugin mechanism
├── security/ # Security
├── validation/ # Type and value verification
├── config.py # Load and manage general configurations.
├── config_map.py # Configuration mapping tool.
├── exception.py # Custom exception types.
├── exception_decorator.py # Unified exception decorator.
├── logging.py # Log system encapsulation.
├── timeout.py # Timeout control tool.
└──... # Other general modules.
```
