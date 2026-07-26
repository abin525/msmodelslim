# Runner `propagate` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add YAML `spec.runner.propagate` (default `true`) so GeneratedRunner can optionally skip `ReplaceOutput` error propagation, while keeping string `runner:` backward compatible.

**Architecture:** Introduce `RunnerConfig(type, propagate=True)` and accept `Union[RunnerType, RunnerConfig]` on service specs via a pydantic `BeforeValidator` that coerces bare strings. Pass `propagate` into `GeneratedRunner.__init__` and gate `_run_target`. Quant services read `normalize_runner(spec.runner).type` / `.propagate` when creating runners.

**Tech Stack:** Pydantic v2, existing `RunnerType` enum, pytest.

**Spec:** `docs/superpowers/specs/2026-07-25-runner-propagate-design.md`

## Global Constraints

- Default `propagate=True` (ReplaceOutput when outputs present) — equivalence with current behavior.
- Short field name: `propagate` under `runner` object.
- Old YAML `runner: layer_wise` must keep working.
- Heterogeneous schedule is orthogonal; do not change it here.
- Do not commit unless the user asks (workspace commit policy).

---

### Task 1: RunnerConfig model + YAML coercion

**Files:**
- Modify: `msmodelslim/core/quant_service/modelslim_v1/quant_config.py`
- Modify: `msmodelslim/core/quant_service/multimodal_vlm_v1/quant_config.py`
- Modify: `msmodelslim/core/quant_service/multimodal_sd_v1/quant_config.py` (same `runner` field pattern)
- Test: `test/cases/core/quant_service/modelslim_v1/test_quant_config.py`
- Test: extend or add coercion cases in VLM config tests if present

**Interfaces:**
- Produces: `class RunnerConfig(BaseModel)` with `type: RunnerType`, `propagate: bool = True`
- Produces: `def coerce_runner_config(value) -> RunnerConfig` used as `BeforeValidator`
- Produces: service configs store `runner: RunnerConfig` after validation (always normalized)

- [ ] **Step 1: Write failing tests for coercion**

```python
def test_runner_string_coerces_to_config_with_propagate_true():
    cfg = ModelslimV1ServiceConfig.model_validate({"runner": "layer_wise", "dataset": "x.jsonl"})
    assert cfg.runner.type == RunnerType.LAYER_WISE
    assert cfg.runner.propagate is True

def test_runner_object_propagate_false():
    cfg = ModelslimV1ServiceConfig.model_validate({
        "runner": {"type": "layer_wise", "propagate": False},
        "dataset": "x.jsonl",
    })
    assert cfg.runner.propagate is False
```

- [ ] **Step 2: Run tests — expect FAIL (RunnerConfig missing)**

Run: `pytest test/cases/core/quant_service/modelslim_v1/test_quant_config.py -k runner -v`

- [ ] **Step 3: Implement RunnerConfig + validator**

```python
class RunnerConfig(BaseModel):
    type: RunnerType = RunnerType.AUTO
    propagate: bool = True

def coerce_runner_config(value: Any) -> Any:
    if isinstance(value, RunnerConfig):
        return value
    if isinstance(value, RunnerType):
        return RunnerConfig(type=value, propagate=True)
    if isinstance(value, str):
        return RunnerConfig(type=RunnerType(value), propagate=True)
    return value  # dict → model_validate via field type

# On ModelslimV1ServiceConfig / MultimodalVLMServiceConfig / MultimodalSDServiceConfig:
runner: Annotated[RunnerConfig, BeforeValidator(coerce_runner_config)] = Field(
    default_factory=lambda: RunnerConfig()  # or RunnerConfig(type=LAYER_WISE) per service default
)
```

Keep each service's **default type** unchanged (`AUTO` for modelslim_v1, `LAYER_WISE` for VLM/SD).

- [ ] **Step 4: Update existing tests that assert `cfg.spec.runner == RunnerType.X`**

Change to `cfg.spec.runner.type == RunnerType.X`.

- [ ] **Step 5: Run quant_config tests — expect PASS**

Run: `pytest test/cases/core/quant_service/modelslim_v1/test_quant_config.py -v`

---

### Task 2: Wire propagate into GeneratedRunner._run_target

**Files:**
- Modify: `msmodelslim/core/runner/generated_runner.py`
- Modify: `msmodelslim/core/runner/layer_wise_runner.py` (`__init__` pass-through if needed)
- Modify: `msmodelslim/core/runner/dp_layer_wise_runner.py` (same)
- Modify: `msmodelslim/core/quant_service/modelslim_v1/quant_service.py`
- Modify: `msmodelslim/core/quant_service/multimodal_vlm_v1/quant_service.py`
- Modify: `msmodelslim/core/quant_service/multimodal_sd_v1/quant_service.py` (if creates LayerWiseRunner)
- Test: `test/cases/core/runner/test_generated_runner.py`

**Interfaces:**
- Consumes: `RunnerConfig.propagate`
- Produces: `GeneratedRunner(adapter, propagate: bool = True)`
- Produces: `_run_target` returns `Continue()` when `not propagate`

- [ ] **Step 1: Write failing test**

```python
def test_run_target_continues_when_propagate_false_even_if_outputs_set(self):
    runner = GeneratedRunner(adapter=MagicMock(), propagate=False)
    # build TargetBatch + process unit that sets outputs
    decision = GeneratedRunner._run_target(target_batch, units, propagate=False)
    # or instance method using self.propagate
    assert isinstance(decision, Continue)
```

Prefer instance attribute `self.propagate` so `_run_target` can stay a method using `self`.

- [ ] **Step 2: Run test — expect FAIL**

Run: `pytest test/cases/core/runner/test_generated_runner.py -k propagate -v`

- [ ] **Step 3: Implement**

```python
# GeneratedRunner.__init__
def __init__(self, adapter: PipelineInterface, propagate: bool = True):
    ...
    self.propagate = propagate

# _run_target (instance method or pass self.propagate):
outputs = batch_request.outputs
if (not self.propagate) or outputs is None:
    return Continue()
...
return ReplaceOutput(...)
```

At start of `generated_schedule`, log once: `get_logger().info("Runner propagate=%s", self.propagate)`.

Quant services:

```python
runner_cfg = quant_config.spec.runner  # RunnerConfig
runner_type = runner_cfg.type
...
return LayerWiseRunner(adapter=model_adapter, propagate=runner_cfg.propagate)
```

Update `_choose_runner_type` comparisons from `quant_config.spec.runner ==` to `quant_config.spec.runner.type ==`.

- [ ] **Step 4: Run runner + service unit tests**

Run:
```bash
pytest test/cases/core/runner/test_generated_runner.py \
  test/cases/core/quant_service/modelslim_v1/test_quant_service.py \
  test/cases/core/quant_service/multimodal_vlm_v1/ -q
```

Expected: PASS (fix any `spec.runner` equality assertions).

---

### Task 3: Docs touch-up

**Files:**
- Modify: `docs/zh/design/pausable_forward.md` (already linked; add one YAML example)
- Spec already at `docs/superpowers/specs/2026-07-25-runner-propagate-design.md`

- [ ] **Step 1: Add YAML example under the propagate link**

```yaml
spec:
  runner:
    type: layer_wise
    propagate: true   # default; set false to disable ReplaceOutput feedback
```

- [ ] **Step 2: Self-check plan vs spec** — config coercion, default true, wiring, tests covered. Equivalence matrix is manual E2E (Task 4), not code.

---

### Task 4: Equivalence smoke (manual / msdev)

**Not automated in CI.** On `dev-123-ms` (or equivalent):

| Model | Config | Compare |
|-------|--------|---------|
| Qwen3-0.6B | dense W8A8 minimal | vs baseline weights bit-exact |
| Qwen3-14B | lab w8a8 | same |
| Qwen2.5-Omni-7B | visit data-free OR forward with `propagate: true` | same |

Also one run with `propagate: false` — must complete; weights may differ; log must show `Runner propagate=False`.

---

## Spec coverage check

| Spec section | Task |
|--------------|------|
| YAML union + `propagate` default true | Task 1 |
| `_run_target` gate | Task 2 |
| QuantService wiring | Task 2 |
| Unit tests | Task 1–2 |
| Docs | Task 3 |
| Equivalence matrix | Task 4 |
| Hetero unchanged | (no task — explicit non-goal) |
