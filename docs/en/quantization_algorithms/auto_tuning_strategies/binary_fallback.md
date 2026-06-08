# Binary Fallback Tuning Algorithm

## Introduction

Binary Fallback is an automatic tuning strategy that determines the **minimum quantization rollback configuration** using **binary search** only. Unlike Standing High, it **does not** iterate over outlier suppression strategies or perform standing-high layer reduction. Outlier suppression and other processors are fixed in `template`; the algorithm only adjusts the list field pointed to by `rollback_path`.

Only `apiversion: modelslim_v1` quantization configurations are supported.

## Principle

1. **Zero-rollback evaluation**: Set the field at `rollback_path` to `[]` and evaluate; stop if accuracy meets expectations.
2. **Candidate list**:
   - When `rollback_candidates` is configured, use the user-ordered list and **skip** sensitivity analysis.
   - Otherwise, run layer sensitivity analysis (`quant_modules=["*"]`) and sort layer names by sensitivity descending.
3. **Binary search**: Search for the **minimum** `k` such that prefix `candidates[:k]` satisfies accuracy.
4. **Termination**:
   - Minimum `k` found → output the corresponding PracticeConfig.
   - Still not satisfied when `k = len(candidates)` → raise `SpecError`.

## Usage

Set `type` to `binary_fallback` under `strategy` in the automatic tuning YAML. See [Automatic Tuning Usage Guide](../../feature_guide/auto_precision_tuning/usage.md) for the full command.

### YAML Example

```yaml
strategy:
  type: binary_fallback
  rollback_path: spec.process.1.exclude
  rollback_candidates: []   # omit or empty → run sensitivity analysis
  analysis_dataset: mix_calib.jsonl  # optional; defaults to template.spec.dataset
  template:
    apiversion: modelslim_v1
    metadata:
      config_id: qwen3-32b-w8a8-tune
      label:
        w_bit: 8
        a_bit: 8
        is_sparse: false
        kv_cache: false
    spec:
      runner: auto
      process:
        - type: iter_smooth
          alpha: 0.5
        - type: linear_quant
          qconfig:
            act:
              scope: per_tensor
              dtype: int8
              symmetric: false
              method: minmax
            weight:
              scope: per_channel
              dtype: int8
              symmetric: true
              method: minmax
          include: ["*"]
          exclude: []
      save:
        - type: ascendv1_saver
          part_file_size: 4
      dataset: mix_calib.jsonl
```

User-provided rollback candidates (skip sensitivity analysis):

```yaml
rollback_candidates:
  - "*model.layers.2.mlp.down_proj.*"
  - "*model.layers.5.mlp.down_proj.*"
```

### Field Description

| Field | Description |
|-------|-------------|
| `type` | Fixed to `binary_fallback` |
| `template` | Full PracticeConfig (`apiversion`, `metadata`, `spec`); `apiversion` must be `modelslim_v1` |
| `rollback_path` | Dot-separated path to a **list** field in template, e.g. `spec.process.1.exclude` |
| `rollback_candidates` | Optional ordered rollback candidates; non-empty skips sensitivity analysis |
| `analysis_dataset` | Optional calibration dataset name for sensitivity analysis; defaults to `template.spec.dataset` |

### Comparison with Standing High

| Item | Standing High | Binary Fallback |
|------|---------------|-----------------|
| Outlier suppression | Iterates `anti_outlier_strategies` | Fixed in `template.spec.process` |
| Rollback search | Binary search + standing-high reduction | Binary search only |
| template | Spec fragment + outer metadata | Full PracticeConfig |
| Rollback write target | Hard-coded `linear_quant.exclude` | Specified by `rollback_path` |
| Max rollback still not satisfied | Returns current best | `SpecError` |

## Application Requirements

**Inference engine**: Same as Standing High—the inference engine must support arbitrary layer rollback (e.g. vLLM-Ascend single-operator mode).

**Model adapter**:

| Scenario | Requirement |
|----------|-------------|
| Non-empty `rollback_candidates` configured | No extra model protocol (sensitivity analysis skipped) |
| `rollback_candidates` omitted or empty | **`LayerSensitivityAnalysisModelInterface`** required (same as `PipelineAnalysisService` model protocol / `ModelSlimPipelineInterfaceV1`); calibration data is loaded via tune-level `DatasetLoaderInfra` inside the analysis service |

Same automatic sensitivity-analysis requirements as [Standing High](standing_high.md#application-requirements). See [Integrating LLM Models — Automatic Tuning and Sensitivity Analysis](../../developer_guide/integrating_models.md#automatic-tuning-and-sensitivity-analysis).
