# V0 Framework and Traditional Model Documentation Navigation (Evolution Stopped)

The documents in this directory are sorted by model type and task scenario, facilitating quick locating of documents as required.

## 1. Quantization and Calibration of Traditional Models

- [Quantization and Calibration of Traditional Models](traditional_model_quantization_and_calibration.md)
  - Includes PTQ and QAT of PyTorch/ONNX/MindSpore.

## 2. Quantization and Compression of Foundation Models

- [Quantization and Calibration of Foundation Models](foundation_model_quantization_and_calibration.md)
  - Includes low-memory quantization, hybrid calibration dataset, and FA3 quantization.
- [Compression and Structure Optimization (mainly for foundation models)](foundation_model_compression.md)
  - Includes sparse quantization and weight compression, long sequence compression, weight compression process, and low-rank factorization.

## 3. Training Acceleration and Model Reconstruction

- [Training Acceleration and Model Reconstruction](pruning_and_distillation.md)
  - Includes importance-based pruning, Transformer pruning, Sparse tool, and model distillation.
- [Sparse Acceleration Training](sparse_acceleration_training.md)
  - Includes the sparse training acceleration process for models with width and depth expansion.

## 4. Tool and Ecosystem Adaptation

- [Quantized Weight Format Description](quantized_weight_format.md)
  - Includes the formats of quantized weights and description files, dequantization formulas, and KV cache quantization description.
- [MindSpeed Adapter](mindspeed_adapter.md)
  - Includes the quantization adaptation process and examples of MindSpeed-LLM models.
- [Fake Quantization Accuracy Testing Tool](fake_quantization_accuracy_testing_tool.md)
  - Includes the usage and testing process of the Precision Tool.
- [Inference Optimization for Multimodal Generative Models](inference_optimization_for_multimodal_generative_model.md)
  - Includes the DiT cache optimization and adaptive sampling optimization process.
- [Quantization Code Examples](quantization_and_sparse_quantization_scenario_import_code_examples.md)
  - Includes code examples for importing common quantization and sparse quantization scenarios.
