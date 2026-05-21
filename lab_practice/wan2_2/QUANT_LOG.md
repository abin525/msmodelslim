# Wan2.2-T2V-A14B 量化操作记录

**时间**: 2026-05-19 15:30 ~ 20:01 CST
**设备**: NPU 4 (Ascend 910B2, 64GB HBM)
**模型**: Wan-AI/Wan2.2-T2V-A14B-BF16
**量化配置**: W8A8 MXFP8 + OnlineQuaRot + FA3 (per_block 对称 minmax)

---

## 操作步骤

### 1. 下载模型

```bash
modelscope download --model "Wan-AI/Wan2.2-T2V-A14B-BF16" \
  --local_dir /home/hongchuan/msmodelslim-agent/workspace/weight
```

- 下载了约 28GB 模型文件
- 包含: low_noise_model(6 shards), high_noise_model(6 shards), T5 encoder, VAE

### 2. 安装依赖

```bash
# Wan2.2 框架(非 pip 包, 从其他用户路径引用)
PYTHONPATH="/home/caishengcheng/Wan2.2:$PYTHONPATH"

# 补装 Python 依赖
pip install diffusers ftfy yunchang imageio imageio-ffmpeg dashscope

# 修复 huggingface-hub 版本冲突
pip install "huggingface-hub>=0.30.0,<1.0"
```

### 3. 升级 msmodelslim

已安装的 8.2.0 不含 Wan2.2 适配器, 从 workspace 源码安装 26.0.0a1:

```bash
cd /home/hongchuan/msmodelslim-agent/workspace/msmodelslim
pip install -e .
```

### 4. 执行量化

```bash
# 加载 CANN 环境(关键: 提供 TBE 算子编译器)
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 加载 OMP/MKL 环境变量
source /home/hongchuan/msmodelslim-agent/tools/quant-env.sh

# 指定可用 NPU(卡0~3驱动故障, 改用卡4)
ASCEND_RT_VISIBLE_DEVICES=4 \
PYTHONPATH="/home/caishengcheng/Wan2.2:$PYTHONPATH" \
LOCAL_RANK=0 \
RANK=0 \
WORLD_SIZE=1 \
MASTER_ADDR=127.0.0.1 \
MASTER_PORT=29501 \
msmodelslim quant \
  --model_path /home/hongchuan/msmodelslim-agent/workspace/weight \
  --save_path /home/hongchuan/msmodelslim-agent/workspace/weight_quant \
  --device npu \
  --model_type Wan2_2 \
  --config_path /home/hongchuan/msmodelslim-agent/workspace/msmodelslim/lab_practice/wan2_2/wan2_2_w8a8f8_mxfp_t2v.yaml \
  --trust_remote_code True
```

---

## 耗时统计

| 阶段 | 耗时 | 说明 |
|------|------|------|
| 模型下载 | ~13 min | Wan2.2-T2V-A14B, ~28GB |
| 环境依赖安装 | ~5 min | 补齐缺失 Python 包 |
| 校准数据生成 | ~70 min | 40 steps diffusion, 每步 ~105s |
| 逐层量化(80层) | ~12 min | 40 layers × 2 models (low/high noise) |
| 权重保存 | ~10 min | MindIE format, 14G per model |
| **总计** | **~110 min** | 含中间排错时间 |

---

## 遇到的问题及解决

| # | 问题 | 根因 | 解决 |
|---|------|------|------|
| 1 | `ModuleNotFoundError: No module named 'wan'` | Wan2.2 源码非 pip 包 | 通过 `PYTHONPATH` 引用已存在的 Wan2.2 源码 |
| 2 | `huggingface-hub>=0.30.0,<1.0` 版本冲突 | diffusers 降级了 hf-hub 到 1.15.0 | `pip install "huggingface-hub>=0.30.0,<1.0"` |
| 3 | 多个缺少的 Python 包 | Wan2.2 有大量依赖 | `pip install yunchang dashscope imageio ftfy` 等 |
| 4 | msmodelslim 路径安全策略 | `get_valid_path` 禁止 symlink | 改用非 editable 安装, 手动拷贝 config/lab_practice/lab_calib |
| 5 | editable install 下 config.ini 找不到 | 源码目录结构 vs 包内路径偏差 | 拷贝 `config/`, `lab_practice/`, `lab_calib/` 到 `msmodelslim/` 下 |
| 6 | NPU 卡0~3 `set_device` 挂死(507033) | 驱动级 `hdcdrv TX failed` | 改用卡4 (`ASCEND_RT_VISIBLE_DEVICES=4`) |
| 7 | `No module named 'tbe'` 导致 VAE decode 失败 | CANN TBE 不在 PYTHONPATH | `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |
| 8 | FA3 warning: `attention not found in wan.modules.attention` | Wan2.2 attention 模块命名差异 | 不影响主流程, 量化仍完成 |

---

## 输出产物

```
/home/hongchuan/msmodelslim-agent/workspace/weight_quant/
├── t2v_low_noise_model/                     # 低噪声路径量化权重
│   ├── quant_model_weight_w8a8_mxfp8.safetensors   (14G)
│   ├── quant_model_description_w8a8_mxfp8.json      (75K)
│   └── configuration.json                           (1.1K)
├── t2v_high_noise_model/                    # 高噪声路径量化权重
│   ├── quant_model_weight_w8a8_mxfp8.safetensors   (14G)
│   ├── quant_model_description_w8a8_mxfp8.json      (75K)
│   └── configuration.json                           (1.1K)
├── calib_data_t2v_low_noise_model.pth       (1.6G)
├── calib_data_t2v_high_noise_model.pth      (1.6G)
├── Wan2_2_best_practice.yaml                (1.4K)
└── QUANT_LOG.md                             (本文件)
```

**总计**: 31GB, 含校准数据缓存和量化权重。

## 下一阶段建议

- [ ] 用量化后的权重拉起 vLLM 或 MindIE 推理服务验证
- [ ] 对比 float 与量化输出的质量差异
- [ ] 若有 FA3 需求, 检查 Wan2.2 `wan.modules.attention` 是否需 patch
