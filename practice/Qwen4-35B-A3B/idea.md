# RTX 5090 24G + Ubuntu 24.04 跑 Qwen4-35B-A3B 方案

## 1. 最终方案

- 系统：Ubuntu 24.04
- GPU：RTX 5090 24GB，Blackwell 架构
- 推理引擎：Basalt
- 模型格式：Unsloth GGUF
- 推荐量化：UD-IQ4_XS
- MTP：GGUF 内置；转换为 `.basalt` 后需验证 MTP 是否生效
- 上下文：模型原生支持 1M token，可调；24GB 显存从 128K 起步
- 核心启动参数：`--kv int8 --max-context 131072 --ple-io ram --max-running 1 --mtp`
- 备选量化：UD-Q4_K_XL，仅在极致原模型一致性优先时使用
- 备选引擎：Strata，未来跨硬件部署时使用

结论：个人使用、24GB 显存、第一目标能跑、第二目标快，选择 **Basalt + Unsloth UD-IQ4_XS GGUF**。

---

## 2. 环境

- 系统：Ubuntu 24.04
- GPU：RTX 5090 24GB，Blackwell 架构
- 推理引擎首选：Basalt
- Basalt 预编译包要求 glibc 2.38+，Ubuntu 24.04 满足要求
- 备选引擎：Strata，支持更广泛的硬件平台
- 模型格式：Unsloth GGUF
- 推荐量化：UD-IQ4_XS
- 极致一致性备选：UD-Q4_K_XL
- MTP：Unsloth GGUF 每个量化版本内置 MTP，无需单独下载 MTP 文件
- 上下文：Qwen4-35B-A3B 原生支持 1M token，可调；24GB 显存从 128K 起步
- 驱动注意：Linux 上 CUDA 驱动 615.x 系列早于 615.71.09 存在 Basalt 无限循环回复的社区报告，需避开或升级

---

## 3. 模型选择对比

### 3.1 GGUF 量化对比

| 项目 | UD-Q4_K_XL | UD-IQ4_XS |
|---|---|---|
| 下载体积 | 约 36.2 GB | 约 32.0 GB |
| 运行时权重内存 | 约 24.7 GB | 约 20.5 GB |
| 加载后 VRAM 参考 | 接近 24GB 上限 | 约 15.1 GB |
| Accuracy | 95.0% | 95.2% |
| Top-1 一致性 | 93.20% | 91.83% |
| Mean KLD，越低越好 | 0.0375 | 0.0532 |
| 短对话速度参考 | 298.9 tok/s | 281.8 tok/s |
| Agent follow-up 速度参考 | 275.7 tok/s | 285.0 tok/s |
| MTP | 内置 | 内置 |
| 分片形式 | 多分片 GGUF，需下载全部分片 | 多分片 GGUF，需下载全部分片 |
| 24GB 显存适配 | 紧张，需要较多 RAM offload | 更宽松 |
| 适合场景 | 对原模型分布一致性要求极高 | 日常推理、长上下文、稳定吞吐 |

### 3.2 选择 UD-IQ4_XS 的原因

- 24GB 显存是核心约束，UD-Q4_K_XL 权重本身已接近 24GB，KV 缓存和专家缓存空间紧张。
- UD-IQ4_XS 加载后 VRAM 约 15.1GB，为上下文和 KV 缓存留出余量。
- UD-IQ4_XS 的 Accuracy 略高；代价是 Top-1 一致性和 KLD 略逊，输出分布与原模型偏离稍大。
- 两者速度处于同一档：短对话 UD-Q4_K_XL 略快，复杂 agent follow-up 场景 UD-IQ4_XS 略快，差异约 5%。
- Basalt 下显存余量越大，越多计算留在 GPU，整体延迟和吞吐更稳。

上述 tok/s 数据主要来自 Strata 社区在 RTX 5090 上的基准，Basalt 绝对速度通常更高，趋势可参考。

### 3.3 模型下载

- 仓库：`unsloth/Qwen4-35B-A3B-GGUF`
- 模型：`UD-IQ4_XS/` 或 `UD-Q4_K_XL/`
  - 目录内所有分片都要下载，推理引擎才能正确加载；转换 .basalt 时交给工具完整目录

---

## 4. 推理引擎对比

### 4.1 Basalt 与 Strata

| 项目 | Basalt | Strata |
|---|---|---|
| 设计目标 | 专为 NVIDIA Blackwell / RTX 5090 优化 | 通用性强，多硬件支持 |
| RTX 5090 性能 | 通常更快，解码、长输入、首 token 延迟更优 | 性能稍弱但可用 |
| 24GB 显存支持 | 支持，通过专家层卸载到 RAM | 支持，RAM overflow 与热专家 VRAM 池 |
| MTP 支持 | 支持，并利用 MTP drafters 加速 | 支持 |
| Ubuntu 24.04 | 兼容，glibc 满足 | 兼容 |
| 跨硬件部署 | 较窄 | 更稳 |
| 推荐场景 | RTX 5090 单机性能优先 | 多硬件兼容或未来迁移优先 |

### 4.2 选择 Basalt 的原因

- RTX 5090 是 Blackwell 架构，Basalt 针对该架构做了特化优化。
- 在 Qwen4-35B-A3B 上，Basalt 的吞吐和延迟通常优于 Strata。
- Basalt 通过 MoE 专家卸载机制，可以在 24GB 显存上运行 35B-A3B。
- Basalt 配合 GGUF 内置 MTP，可进一步提升生成速度。
- Ubuntu 24.04 满足 Basalt 预编译包的 glibc 要求。
- Strata 作为备选，用于未来 AMD、Intel、Apple 或更广泛硬件兼容场景。

---

## 5. 其他推理引擎对比

| 引擎 | 核心特点 | RTX 5090 参考速度 | 关键权衡 |
|---|---|---|---|
| Basalt | 专为 Blackwell 设计的单卡引擎，支持连续批处理 | 单路约 1,148 tok/s，结构化输出；64 路并发合计 3,485 tok/s | 极致单卡性能，生态较窄 |
| qwen4_fast | 单路速度冠军，代码补全等任务极快 | 单路最高 1,486 tok/s，代码补全；思考长对话 636 tok/s | 一次只服务一个请求，多人并发时合计吞吐可能停滞在约 860 tok/s |
| vLLM | 高并发服务框架，官方支持 Qwen4 架构，可配 NVFP4 权重 | 40 路并发合计 3,189 tok/s；单请求约 83 tok/s | 适合多用户与批处理，单路延迟不占优 |
| SGLang | 官方 cookbook 提供支持，可搭配 DFlash2 投机解码 | 单用户约 502 tok/s，开 DFlash2 | 速度不及 Basalt 与 qwen4_fast，24GB 下开投机解码并发有限 |
| TensorRT-LLM | 支持 NVFP4 权重、激活和 NVFP4 KV 缓存 | 需 v0.17.0+ | 工程链更重，适合 NVIDIA 深度优化场景 |

选择依据：

- 个人单路使用，Basalt 是能跑、快、省心的平衡点。
- 追求单路极致速度使用 qwen4_fast，但它不适合并发。
- 多用户或批处理使用 vLLM，但单路延迟不占优。
- SGLang 和 TensorRT-LLM 对个人 24GB 单卡场景收益不够直接。

---

## 6. NVFP4 路径对比

NVFP4 是 NVIDIA Blackwell 原生支持的 4-bit 浮点格式，具备硬件加速潜力。NVFP4 可由以下引擎推理：

| 引擎 | NVFP4 支持 |
|---|---|
| vLLM | 支持，通常使用 `--quantization modelopt_fp4` |
| SGLang | 支持，同样走 `modelopt_fp4` 路径 |
| TensorRT-LLM | 支持，需 v0.17.0+，支持 NVFP4 权重、激活和 KV 缓存 |

Hugging Face 上 Qwen4-35B-A3B NVFP4 模型示例：

| 模型仓库 | 关键特点 | 磁盘大小 |
|---|---|---|
| RadixArk/Qwen4-35B-A3B-NVFP4 | 较受认可的基础版本之一 | 约 46.9 GB |
| empiriolabsai/Qwen4-35B-A3B-NVFP4 | 镜像版本 | 约 45.7 GB |
| primitive-ai/Qwen4-35B-A3B-mixed-NVFP4-FP8-PLE-NVFP4 | 混合精度，专家层混合 NVFP4/FP8，PLE 为 NVFP4，MTP 保留 BF16 | 约 45.0 GB |
| IteraCompute/Qwen4-35B-A3B-NVFP4 | 针对单卡 RTX 5090 场景优化；GPU 驻留权重约 24.58 GiB，为 KV 缓存留约 7.4 GiB，32GB 卡语境；敏感层保留 BF16，PLE 可卸载 | 未明确标注总大小 |

### 6.1 NVFP4 不作为个人 24GB 首选的原因

- 模型整体更大：下载体积约 45–47 GB，大于 GGUF UD-IQ4_XS 的约 32 GB。
- 24GB 显存仍紧张：即使 IteraCompute 版本 GPU 驻留权重约 24.6 GiB，在 24GB 卡上依然接近上限，KV 缓存和上下文空间紧张，OOM 风险高。
- vLLM 原生 CPU offload 不是 Basalt/Strata 那种智能调度：`--cpu-offload-gb` 按量换入换出，不是路由感知的热专家缓存，性能可能明显下降。
- GLQ 插件可缓解：GLQ 为 vLLM 增加路由感知专家缓存。社区参考中，24GB 级显卡跑 120B MoE，vLLM 原生专家 offload 约 9.66 tok/s，GLQ 约 20.83 tok/s。该方案增加插件和工程复杂度。
- 个人使用优先稳定：Basalt/Strata 的调度器本身为显存不足、靠 RAM 扩展的场景设计，开箱即用更稳。

### 6.2 vLLM offload 与 Basalt/Strata 专家缓存差异

| 维度 | Basalt / Strata | vLLM 原生 `--cpu-offload-gb` |
|---|---|---|
| 调度方式 | 路由感知的专家缓存：热专家留 VRAM，冷专家放 CPU | 按指定 GiB 粗放卸载 |
| 换入换出 | 尽量让常用专家常驻，减少 PCIe 传输 | 前向传播时按需读取，用完释放 |
| 对 MoE 的利用 | 理解每次只激活少数专家 | 不按门控激活只加载专家，所有专家需在内存中 |
| 性能预期 | 更适合 24GB 跑大 MoE | 社区反馈很慢，需 GLQ 等增强 |
| 个人使用省心度 | 高 | 低到中，需要调优和插件 |

结论：vLLM 原生 offload 不等价于 Basalt/Strata 的智能调度。24GB 跑 NVFP4 大 MoE，直接使用 vLLM 原生 offload 会得到能跑但慢的结果；使用 vLLM 路线时优先考虑 GLQ 插件 + NVFP4，但工程复杂度高于 Basalt + GGUF。

---

## 7. Basalt + GGUF 部署配置

### 7.1 推荐启动参数

```bash
basalt serve /path/to/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  --kv int8 \
  --max-context 131072 \
  --ple-io ram \
  --max-running 1 \
  --mtp
```

### 7.2 参数设置理由

| 参数 | 推荐值 | 设置理由 |
|---|---|---|
| `--kv int8` | 开启 | 显存关键。KV 缓存量化为 INT8，是在 24GB 卡上跑 35B 并留出上下文空间的核心手段 |
| `--max-context` | 131072，128K | 能跑基线。`--kv int8` 下 128K 是社区验证较稳妥的长度，远低于原生 1M，但稳定 |
| `--ple-io ram` | 开启 | 速度关键。Qwen4 的 n-gram / PLE 表体积可观，固定在主机 RAM 可避免每次从 SSD 读取 |
| `--max-running 1` | 个人使用 | 单并发，避免多请求争抢显存，最大化单次交互速度和稳定性 |
| `--mtp` | 开启 | 若 `.basalt` pack 保留 MTP 层，启用投机解码可显著提升生成速度；需看日志确认是否生效 |

启动前将 Unsloth UD-IQ4_XS 的完整 GGUF 分片目录用 Basalt 自带 `convert.py` 转为 `.basalt` 格式。命令参考 Basalt GitHub 或社区配置。

### 7.3 性能预期

- 生成速度：RTX 5090 上常见 500–1,100+ tok/s，交互流畅。
- 提示处理 Prefill：长提示读取可达 25,000–34,000 tok/s 量级。
- 首 Token 延迟：数万 token 提示下约数百毫秒到 1 秒多。
- 引擎加载：约 20–30 秒。
- 对比 Strata：同硬件相近条件下，Basalt 解码速度通常可达 Strata 的 1.5 倍以上，例如 240 tok/s 对 150 tok/s。

---

## 8. 关键注意事项

1. 24GB 显存边界与 OOM 风险
   - Basalt 有自动保护：显存不足时把 prompt 分块从 4096 行逐步减到 512 行，避免 `out of device memory`。
   - 极限情况下会牺牲预填充速度换稳定。
   - `--max-context` 从 128K 起步，不激进设置。

2. UD-IQ4_XS 转换后的性能尾部与 MTP 损失
   - 社区确认：Unsloth UD-IQ4_XS 转 `.basalt` 后，专家层部分结构，即 `Q4_K` down 投影，可能无法被某些优化内核完全覆盖，导致设备计划的 MoE 尾部关闭，可能轻微影响解码速度。
   - 转换可能丢弃 GGUF 中原有 next-n block 与 MTP draft 数据，导致 `--mtp` 无法生效。
   - 开启 `--mtp` 后观察日志和速度变化；若无效，500–1,000 tok/s 仍属快速。社区提到 `Q4_K_M` 在 Basalt 上兼容性有时更好，可作为备选测试。

3. CUDA 驱动版本陷阱
   - Linux 上 CUDA 驱动 615.x 系列早于 615.71.09 会导致 Basalt 无限循环回复。
   - 确保驱动高于该版本，或回退稳定旧版。

4. NVFP4 路径定位
   - NVFP4 可由 vLLM、SGLang、TensorRT-LLM 推理，模型可从 Hugging Face 或 ModelScope 获取。
   - NVFP4 模型体积更大，24GB 上权重仍接近上限，vLLM 原生 offload 不够智能。
   - 探索 NVFP4 时优先考虑 vLLM + GLQ + NVFP4，不使用 vLLM 原生 `--cpu-offload-gb` 硬跑。

---

## 9. 最终建议表

| 决策项 | 推荐 | 原因 |
|---|---|---|
| 引擎 | Basalt | RTX 5090 Blackwell 特化，单卡性能优先，支持专家卸载 |
| 模型 | Unsloth UD-IQ4_XS GGUF | 24GB 显存更宽松，质量接近，速度同档 |
| MTP | 启用并验证 | 内置但转换后可能丢失，需看日志 |
| 上下文 | 128K 起步 | 原生 1M 可调，24GB 下先保稳定 |
| KV 缓存 | INT8 | 24GB 跑 35B 的关键显存手段 |
| PLE | `--ple-io ram` | 避免 SSD 读取延迟，提升速度 |
| 并发 | `--max-running 1` | 个人使用，最大化单次交互速度 |
| 备选量化 | UD-Q4_K_XL | 仅极致原模型一致性优先 |
| 备选引擎 | Strata | 未来跨硬件部署 |
| NVFP4 路线 | 暂不首选 | 模型更大、24GB 仍紧、vLLM 原生 offload 不智能；需 GLQ 增强 |
| 最终原则 | 能跑优先，稳定优先，再追求快 | 个人使用，Basalt + GGUF 最省心 |

---

## 10. 结论

RTX 5090 24GB 上，Basalt + Unsloth UD-IQ4_XS GGUF + `--kv int8 --max-context 131072 --ple-io ram --max-running 1 --mtp` 是更平衡的个人推理组合：显存留有余量、质量接近、速度同档、调度省心。NVFP4 + vLLM 具备硬件潜力，但模型更大、24GB 仍紧，且原生 offload 不如 Basalt/Strata 的路由感知专家缓存智能，不作为个人首选。
