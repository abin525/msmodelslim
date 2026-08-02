# 多卡量化运行记录（run log）

> 4 卡（npu:0,1,2,3 / Ascend910B2 × 61GB），环境：msmodelslim editable 安装 + CPU 绑核修复
> 生成：2026-07-31

## 用例总览

<!-- markdownlint-disable MD013 -->
| # | 用例 | 配置 | 模型 | 层数 | 方案 | 状态 |
|---|------|------|------|------|------|------|
| 1 | Qwen3-30B GPTQ-only W8A8 | qwen3-30b-gptq-only-w8a8.yaml | Qwen3-30B-A3B (MoE) | 48 | act=float + weight=GPTQ int8 | ✅ 完成 |
| 2 | Qwen3-32B 完整 W8A8 | qwen3-32b-w8a8.yaml | Qwen3-32B (dense) | 64 | SmoothQuant+Histogram+GPTQ | ✅ 完成 |
| 3 | Qwen3-30B 完整 W8A8 | qwen3-30b-gptq-w8a8-100.yaml | Qwen3-30B-A3B (MoE) | 48 | SmoothQuant+Histogram+GPTQ | ✅ 完成（修复后） |
| 4 | Qwen3-30B W4A8 | --quant_type w4a8（官方） | Qwen3-30B-A3B (MoE) | 48 | W4A8 dynamic | ✅ 完成 |
| 5 | DeepSeek-V4-Flash W8A8 | --quant_type w8a8（官方） | DeepSeek-V4-Flash | 43 | W8A8 dynamic + QuaRot | ✅ 完成 |
<!-- markdownlint-enable MD013 -->

---

## 用例 1：Qwen3-30B GPTQ-only W8A8

- 配置：`test/quant_multicard_verify/configs/qwen3-30b-gptq-only-w8a8.yaml`
- 输出：`~/enjun/models/out/qwen3-30b-gptq-only-w8a8-4card/`（30GB，9 个分片）
- 开始：2026-07-30 14:58 / 结束：16:54，总耗时 **~113min**
- DTS 加速比：**avg 3.86x**（min 3.84x / max 3.89x，48 层）
- 每层耗时：~141s（DTS 量化 ~133s）
- 耗时明细：`result/layer_timing_4card.csv`
- 精度对比（NPU 推理）：cosine 0.9988~0.9999，2/4 prompt 生成完全一致
- 备注：验证 GPTQ Gram 累积 + DTS broadcast；CPU 绑核修复生效

## 用例 2：Qwen3-32B 完整 W8A8（dense）

- 配置：`test/quant_multicard_verify/configs/qwen3-32b-w8a8.yaml`
- 输出：`~/enjun/models/out/qwen3-32b-w8a8-4card/`（33GB，11 个分片）
- 开始：2026-07-31 06:27 / 结束：08:26，总耗时 **~119min**
- DTS 加速比：**avg 1.59x**（min 1.52x / max 1.69x，64 层）
- 每层耗时：~107s
- 备注：
  - 修复 bug：`load_gptq_quantized_from_broadcast_tensors` 广播张量设备不匹配
    （非 executor rank 的 GPTQ scale 在 CPU，与 NPU 的 Histogram input_scale 相乘报错）
  - dense 模型每层仅 7 个 Linear 任务，4 卡并行度天然受限（对比 MoE 388 任务/层）

## 用例 3：Qwen3-30B 完整 W8A8（首次尝试）

- 配置：`test/quant_multicard_verify/configs/qwen3-30b-gptq-w8a8-100.yaml`
- 状态：❌ **首次失败**（2026-07-31 13:42 启动，13:50 崩溃）
- 失败原因：**HCCL 通信超时**（`EI0006: Getting socket times out`）
  - 位置：`finalize_hessian_from_gram` 中 `dist.all_reduce(gram_sum)`（HcclAllreduce）
  - 日志：`/tmp/quant_qwen30b_full.log`
  - 错误提示：默认 HCCL_CONNECT_TIMEOUT=120s 不足，rank 间 socket 连接超时
- 处理：设置 `HCCL_CONNECT_TIMEOUT=600` 重试

### 用例 3 第二次尝试（HCCL_CONNECT_TIMEOUT=600）

- 状态：❌ **再次失败**（2026-07-31 13:52 启动，14:08 崩溃，layer 0 量化 15 分钟后超时）
- 失败原因：同样的 `HcclAllreduce` socket 超时（`EI0006`），即使超时已调大到 600s
- 排查结论：
  - ✅ **HCCL 冒烟测试通过**（`/tmp/hccl_smoke_test.py`，4 rank all_reduce 全部 OK）→ 通信链路正常
  - ❌ 问题在量化流程本身：layer 0 耗时异常（15 min vs GPTQ-only 的 2.5 min）
  - ⚠️ 关键差异：Qwen3-32B 用的 `Qwen3ModelAdapter` 实现了 `SmoothQuantInterface`；
    Qwen3-30B-A3B 用的 `Qwen3MoeModelAdapter` **未实现**，SmoothQuant 走 hook-based fallback
- 处理：创建 2 层复现配置 `qwen3-30b-gptq-w8a8-100-2layers.yaml` 快速定位

### 用例 3 第三次尝试（2 层复现）

- 状态：❌ **复现成功**（2026-07-31 14:15 启动，14:30 崩溃，layer 0 跑 15 分钟同样超时）
- 结论：**问题可复现**，非偶发环境问题；HCCL 冒烟测试通过排除链路故障
- 待定位：SmoothQuant fallback vs Histogram 多卡同步 哪个导致 layer 0 异常慢 + HCCL 超时

### 用例 3 根因定位与修复

- **二分定位**：无 SmoothQuant 对照测试（仅 Histogram+GPTQ）layer 0 同样卡 16+ 分钟
  → 根因在 **Histogram 激活量化的多卡同步**，与 SmoothQuant 无关
- **根因**：`ActPerTensorHistogram.forward` 每次 forward 都调 `update(x, sync=True)`
  做 3 次 all_gather。
  MoE 稀疏路由下某专家在某 rank 未被选中（forward 未调用）→ 该 rank 不参与 all_gather →
  其他 rank 在 collective 处死等 → HCCL socket 超时（EI0006）
- **修复**（3 处）：
  1. `core/observer/histogram.py`：新增 `finalize_sync()`（从 update 的 sync 分支提取），
     all_gather 前统一 staging 到当前 NPU 设备（MoE 未激活专家的直方图可能在 CPU，HCCL 不支持 CPU 集合通信）
  2. `core/quantizer/impl/histogram.py`：forward 改为本地累积 `update(x, sync=False)`；
     新增 `finalize_sync()`（合并直方图后重算 q_param）
  3. `processor/quant/linear.py`：postprocess 中新增 `_finalize_histogram_sync()`，
     校准结束后统一对所有 Histogram 激活量化器调用 finalize_sync
- **验证**：2 层复现配置 layer 0/1 均成功（speedup 3.89x），确认修复有效

### 用例 3 最终结果（修复后全量）

- 配置：`test/quant_multicard_verify/configs/qwen3-30b-gptq-w8a8-100.yaml`
- 输出：`~/enjun/models/out/qwen3-30b-full-w8a8-4card/`（30GB，9 个分片）
- 时间：2026-07-31 15:17 启动，19:24 完成，总耗时 **~4h07m**
- DTS 加速比：**avg 3.89x**（min 3.87x / max 3.91x，48 层）
- 每层耗时：~240s（SmoothQuant+Histogram+GPTQ 全链路，比 GPTQ-only 的 ~141s 慢属正常）
- 备注：SmoothQuant 在 Qwen3MoeModelAdapter 走 hook-based fallback（未实现 SmoothQuantInterface），
  但最终量化正常完成

## 用例 4：Qwen3-30B W4A8

- 方式：官方 `--quant_type w4a8`（W4A8 dynamic：Attention w8a8 dynamic + MoE w4a8 dynamic）
- 输出：`~/enjun/models/out/qwen3-30b-w4a8-4card/`（19GB，8 个分片）
- 时间：2026-08-01 01:40 启动，01:54 完成，总耗时 **~14min**
- 备注：
  - 首次尝试自定义配置（静态 Histogram int8 激活 + GPTQ int4 权重）失败：
    `AutoFakeQuantLinear` 无 `(per_tensor int8, per_channel int4)` 实现
  - 改用官方 `--quant_type w4a8`（dynamic 量化，每层任务少）成功，速度远快于静态 GPTQ

## 用例 5：DeepSeek-V4-Flash W8A8

- 方式：官方 `--quant_type w8a8`（W8A8 dynamic + QuaRot，含 MTP 层，FP8 权重自动反量化）
- 输出：`~/enjun/models/out/deepseek-v4-flash-w8a8-4card/`（280GB，72 个分片）
- 时间：2026-08-01 02:08 启动，02:30 完成，总耗时 **~22min**
- 备注：
  - 首次尝试自定义静态 config（SmoothQuant+Histogram+GPTQ）失败：
    `AttributeError: 'NoneType' object has no attribute 'view'`（model.py:730 `self.wo_a.weight.view(...)`）
    —— DeepSeek-V4 自定义 model.py 在 forward 中直接访问 `nn.Linear.weight`，
    被 LinearQuantizer 替换后 `.weight` 为 None，静态线性量化与该模型结构不兼容
  - 官方 README 明确要求 transformers==4.48.2（当前 4.57.6，有版本提示但 dynamic 路径可跑通）
  - 改用官方 `--quant_type w8a8`（dynamic + QuaRot）成功；FP8 权重经
    `convert_fp8_to_bf16` 自动反量化（日志 "fp8 to bf16: 200/200"）
  - 每层 DTS 任务数少（1-4 个），加速比统计意义有限（avg 0.62x，任务粒度太细）

---

## 汇总（5 个用例全部完成）

<!-- markdownlint-disable MD013 -->
| # | 用例 | 模型结构 | 方案 | 层数 | 总耗时 | 加速比 | 产物 |
|---|------|---------|------|------|--------|--------|------|
| 1 | Qwen3-30B GPTQ-only W8A8 | MoE | 静态 GPTQ int8（act 直通） | 48 | ~113min | **3.86x** | 30GB/9 分片 |
| 2 | Qwen3-32B 完整 W8A8 | dense | SmoothQuant+Histogram+GPTQ | 64 | ~119min | 1.59x | 33GB/11 分片 |
| 3 | Qwen3-30B 完整 W8A8 | MoE | SmoothQuant+Histogram+GPTQ | 48 | ~247min | **3.89x** | 30GB/9 分片 |
| 4 | Qwen3-30B W4A8 | MoE | W4A8 dynamic（官方） | 48 | ~14min | - | 19GB/8 分片 |
| 5 | DeepSeek-V4-Flash W8A8 | MoE | W8A8 dynamic+QuaRot（官方） | 43 | ~22min | - | 280GB/72 分片 |
<!-- markdownlint-enable MD013 -->

### 核心结论

1. **静态 GPTQ 多卡并行效率高**（MoE 3.86~3.89x，接近线性）；dynamic 量化每层任务少，并行度受限属正常
2. **修复了 2 个多卡 bug**：
   - `load_gptq_quantized_from_broadcast_tensors`：广播张量设备不匹配（W8A8 保存路径报错）
   - Histogram 多卡同步：forward 内 all_gather → finalize 统一合并 + NPU staging
     （MoE 稀疏激活下 collective 参与不一致导致 HCCL 死锁）
3. **官方 `--quant_type` 路径更稳**：W4A8/W8A8 dynamic 类量化优先用官方方式；
   静态线性量化（SmoothQuant/Histogram/GPTQ）仅适用于 model.py 不直接访问 `.weight` 的模型
4. **CPU 绑核修复**在多卡量化中稳定生效（各用例均无单核瓶颈问题）
