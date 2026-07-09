# high_noise_model 计算图 (Wan2.2-T2V-A14B)

```
输入: x (latent)     t (timestep)     context (text)
     [C,F,H,W]×B     [B]              [L,C]×B
       │                │                │
       ▼                ▼                │
  ┌───────────────────────────────────────────────────┐
  │              Patch Embedding (Conv3d)             │
  │  nn.Conv3d(in_dim=16, dim=5120, kernel=(1,2,2))  │
  └─────────────────────┬─────────────────────────────┘
                        │
                        ▼
            flatten(2).transpose(1,2)
            ┌──────────┬──────────┐
            │          │          │
            ▼          ▼          ▼
   ┌──────────────┐        ┌──────────────────┐
   │   RoPE freqs │        │  Time Embedding  │
   │  (positional │        │                  │
   │   encoding)  │        │  sinusoidal_emb  │
   │              │        │  ┌──────────┐    │
   │  ┌───┐      │        │  │  Linear   │    │
   │  │cos││sin│  │        │  │ (256→5120)│    │
   │  └───┘      │        │  ├──────────┤    │
   └──────┬──────┘        │  │   SiLU    │    │
          │               │  ├──────────┤    │
          │               │  │  Linear   │    │
          │               │  │(5120→5120)│    │
          │               │  └──────────┘    │
          │               └────────┬─────────┘
          │                        │
          │                        ▼
          │               ┌──────────────────┐
          │               │ Time Projection  │
          │               │  ┌──────────┐    │
          │               │  │   SiLU   │    │
          │               │  ├──────────┤    │
          │               │  │  Linear  │    │
          │               │  │5120→30720│    │
          │               │  └──────────┘    │
          │               │ unflatten →      │
          │               │ [B, L, 6, 5120]  │
          │               └────────┬─────────┘
          │                        │
          ▼                        ▼
  ┌───────────────────────────────────────────────────┐
  │               Text Embedding                      │
  │  ┌──────────┐  ┌──────┐  ┌──────────┐            │
  │  │  Linear  │→│ GELU │→│  Linear  │            │
  │  │4096→5120 │  └──────┘  │5120→5120 │            │
  │  └──────────┘            └──────────┘            │
  └─────────────────────┬─────────────────────────────┘
                        │
                        ▼
  ┌───────────────────────────────────────────────────┐
  │         WanAttentionBlock × 40 (i=0..39)          │
  │                                                   │
  │  x[i] ─── norm1 ─── self_attn ─── (+) ─── x[i+1] │
  │            │          │  ↑           ↑            │
  │            │          └──┘  * e[2]   │            │
  │            │ * (1+e[1])+e[0]        │            │
  │            ▼                        │            │
  │         norm3 ─── cross_attn ───────(+)          │
  │            │          ↑               ↑          │
  │            └── context + context_lens  │          │
  │                                         │        │
  │            ▼                            │        │
  │         norm2 ──── ffn ───────────────(+)        │
  │            │        ↑                  ↑        │
  │            │  ┌──────────┐   * e[5]    │        │
  │            │  │  Linear  │             │        │
  │            │  │5120→13824│             │        │
  │            │  ├──────────┤             │        │
  │            │  │   GELU   │             │        │
  │            │  ├──────────┤             │        │
  │            │  │  Linear  │             │        │
  │            │  │13824→5120│             │        │
  │            │  └──────────┘             │        │
  │            └───────────────────────────┘        │
  │                                                   │
  │  e[0..5]: AdaLN modulation from time_projection   │
  │  self_attn: Q/K/V/O Linear(dim,dim) + RoPE        │
  │  cross_attn: Q/K/V/O Linear(dim,dim), K,V from ctx│
  └─────────────────────┬─────────────────────────────┘
                        │
                        ▼
  ┌───────────────────────────────────────────────────┐
  │                 Head                               │
  │  ┌────────┐  ┌──────────┐                         │
  │  │LayerNorm│→│  Linear  │  (with modulation)      │
  │  │ 5120   │  │5120→ 64 │                         │
  │  └────────┘  └──────────┘                         │
  └─────────────────────┬─────────────────────────────┘
                        │
                        ▼
  ┌───────────────────────────────────────────────────┐
  │              Unpatchify                            │
  │  reshape [B, L, C_out*prod(patch_size)] →         │
  │  [C_out, F, H/8, W/8]                             │
  └─────────────────────┬─────────────────────────────┘
                        │
                        ▼
                 输出: x  (denoised latent)
                     [C_out, F, H/8, W/8]×B
```

## 子图结构 (用于 IterSmooth 的子图定义)

每层 WanAttentionBlock(i) 对应 6 个 AdapterConfig:

| subgraph_type | source | targets | 说明 |
|---|---|---|---|
| norm-linear | `blocks.{i}.norm1` | `self_attn.q, .k, .v` | self-attention 前 norm |
| ov | `blocks.{i}.self_attn.v` | `self_attn.o` | V→O 投影 |
| norm-linear | `blocks.{i}.norm2` | `ffn.0` | FFN 前 norm |
| norm-linear | `blocks.{i}.norm3` | `cross_attn.q, .k, .v` | cross-attention 前 norm |
| ov | `blocks.{i}.cross_attn.v` | `cross_attn.o` | cross-attn V→O |
| norm-linear (non-fusion) | `None` | `ffn.2` | FFN 第二层 (非融合) |

## 配置参数 (t2v-A14B)

| 参数 | 值 |
|------|-----|
| dim | 5120 |
| ffn_dim | 13824 |
| num_heads | 40 |
| num_layers | 40 |
| patch_size | (1, 2, 2) |
| boundary | 0.875 |
| param_dtype | bfloat16 |

## high_noise vs low_noise

两个模型架构完全相同，区别在于使用的 timestep 范围:

| 模型 | 时间步 | 扩散阶段 |
|------|--------|---------|
| **high_noise_model** | t ≥ 0.875 | 早期去噪（高噪声→中噪声） |
| **low_noise_model** | t < 0.875 | 晚期去噪（中噪声→细粒度） |

在 `WanT2V.generate()` 中, 每个时间步通过 `_get_required_model(t)` 按 `boundary` 切换模型。
