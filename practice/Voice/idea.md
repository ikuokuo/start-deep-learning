# 语音模型选型与部署计划

## 背景

- 硬件：RTX 5090 24G，本地部署。
- 目标链路：语音输入（ASR）→ LLM → 语音朗读（TTS）。

## 三个模型

- 语音输入：**SenseVoice**（FunASR 生态，非 LLM，编码器一次前向）
- 语音朗读（二选一或并存）：
  - **CosyVoice2-0.5B**（LLM 自回归 + 流模型，主打零样本/流式）
  - **GPT-SoVITS**（GPT 段小型 LM + SoVITS 声学段，主打微调复刻）

## 朗读对比

| | CosyVoice2-0.5B | GPT-SoVITS |
|---|---|---|
| 定位 | 实时助手 TTS | 音色复刻/微调 |
| 零样本 | 3–10s 参考音频，支持跨语言 | 少样本（几秒~1min），效果不错 |
| 微调 | 官方支持 SFT 但管线不一键化，多靠社区 finetune 仓库，工程量大 | **强项**：WebUI 一条龙（UVR5 降噪→切片→ASR 标注→SoVITS/GPT 两阶段训练） |
| 流式低延迟 | **强（首包 ~150ms）** | 一般 |
| LLM 式毛病 | 可能念错字/复读（中文名词、数字偶发） | GPT 段同有，稍轻 |
| 显存（推理） | ~4G | 4–6G |
| 显存（训练） | — | 再加几 G |
| API 部署 | FastAPI 简单 | 自带 API server |

## 显存预算

- SenseVoice + 任一 TTS 合计 < 8G，剩 ~16G 可跑 7B（fp16）或 14B（量化）LLM。
- 两个 TTS 并存约 10G，也放得下；训练 GPT-SoVITS 时关掉推理服务。

## 结论倾向

- **实时语音助手链路**（边生成边播）：SenseVoice + **CosyVoice2**，流式是硬优势。
- **复刻特定人音色**：**GPT-SoVITS** 微调，相似度远超零样本。
- 折中：GPT-SoVITS 微调出专属音色后，链路 TTS 直接调它，代价是流式体验稍差。
- 24G 够两个都装，按场景切换。

## 部署顺序

1. **SenseVoice**（先把输入跑通）
   - 验证：一段中文/英文音频转写正确，包成简单推理调用。
2. **CosyVoice2-0.5B**（验证实时链路）
   - 验证：零样本合成 + 流式首包延迟实测，包一个简单 API。
3. **GPT-SoVITS**（微调复刻）
   - 验证：WebUI 少样本克隆出一段语音；再走一遍微调全流程。

## 目录规划

部署根目录：`~/voice/`。

```
voice/
  SenseVoice/
  CosyVoice2/
  GPT-SoVITS/
```

## 环境注意

5090 专属坑：

- Blackwell（sm_120）必须 **PyTorch ≥ 2.7 + CUDA 12.8**（`cu128` 轮子）。
- 老镜像/锁旧 torch 的仓库会报 `no kernel image is available`：先手动装 torch 再装仓库，报错先查 torch 版本。
- 各模型独立 conda 环境：`conda create -n <name> python=3.12 -y`，再 pip 装 `torch`（cu128 轮子）。
