# [WeVisOne-VL][]

[WeVisOne-VL]: https://github.com/Tencent/WeVisOne-VL

[WeVisOne-VL][] 是腾讯微信视觉开源的视觉-语言基座模型（2B / 4B），通过结构化下一 token 预测 + 9.6M 参数轻量像素解码器，统一目标级感知（检测、指代、计数、指向、OCR）与像素级感知（指代分割、可提示抠图）：按需输出点、框、掩码或连续 Alpha 遮罩，目标不存在时可靠返回 `None`。

- 仓库: https://tencent.github.io/WeVisOne-VL
- 模型: [WeVisOne-VL-2B](https://huggingface.co/tencent/WeVisOne-VL-2B) / [WeVisOne-VL-4B](https://huggingface.co/tencent/WeVisOne-VL-4B)
- 体验: [2B](https://huggingface.co/spaces/hugging-apps/wevisone-vl-2b) / [4B](https://huggingface.co/spaces/hugging-apps/wevisone-vl-4b)

## 环境

准备 Conda 环境，

```bash
# 官方 README 为 python=3.10，但 requirements.txt 的 matplotlib==3.11.0 要求 Python >= 3.11
conda create -n wevisone python=3.12 -y
conda activate wevisone
```

准备 WeVisOne-VL，

```bash
git clone --depth 1 https://github.com/Tencent/WeVisOne-VL.git
cd WeVisOne-VL/
pip install -r requirements.txt
pip install -v -e .
```

## 演示

本地启动 Gradio Demo，

```bash
cd WeVisOne-VL/
export HF_ENDPOINT=https://hf-mirror.com
# 可清掉代理环境变量，若遇到 httpx 崩溃
unset all_proxy ALL_PROXY http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY

# 首次启动会下载 4B 权重（约 9.7G）：
CUDA_VISIBLE_DEVICES=0 python demo/app.py --model tencent/WeVisOne-VL-4B
# 或 2B 权重（约 4.9G）：
# CUDA_VISIBLE_DEVICES=0 python demo/app.py --model tencent/WeVisOne-VL-2B
```

浏览器打开 http://127.0.0.1:8080，可体验 Grounding、检测、计数、指向、OCR、Caption、分割、抠图共 8 类任务。

## 推理

推理用其自带 CLI `wevisone-vl` 或 Python API。

`wevisone-vl --help` 可见：

| 参数 | 说明 |
| --- | --- |
| `--model` | 模型 ID 或本地 checkpoint 目录，默认 `tencent/WeVisOne-VL-4B` |
| `--image` | 输入图片 |
| `--task` / `--query` | 任务与查询，取值见下 |
| `--output-dir` | 输出目录，默认 `outputs/prediction` |
| `--backend` | `transformers`（默认）/ `vllm` |

任务可选：

| 任务 | `task` | `query` | 输出 |
| --- | --- | --- | --- |
| 检测 | `detection` | 类别列表 | boxes |
| 指代 | `referring` | 指代表达 | boxes 或 `None` |
| 指向 | `point` | 类别 / 表达 | points |
| 计数 | `count_box` / `count_point` | 类别 / 表达 | boxes / points + 数量 |
| OCR | `ocr` / `ocr_grounding` | – / 待找文本 | text + boxes |
| 分割 | `segmentation` | 类别 / 表达 | boxes + 掩码 |
| 抠图 | `matting` | 类别 / 表达 | boxes + alpha mattes |

运行前：

```bash
cd start-deep-learning/
export HF_ENDPOINT=https://hf-mirror.com
unset all_proxy ALL_PROXY http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY
```

### 目标级（检测）

```bash
# query 每行一个类别
wevisone-vl --model tencent/WeVisOne-VL-4B \
--image data/dog.jpg --task detection \
--query $'dog\ncar\nbicycle\nmotorcycle' \
--output-dir result/wevisone/detection
```

结果，

```bash
# latency 1.42 s
<ref>dog</ref><box><174><385><403><937></box>, <ref>car</ref><box><607><130><899><296></box>, <ref>bicycle</ref><box><164><246><737><729></box>, <ref>motorcycle</ref><box><74><123><144><215></box>

Saved results to result/wevisone/detection
# 输出：overlay.png（可视化）、result.json（结构化预测与延迟）
```

![](../../data/result/dog_wevisone_vl.jpg)

或 Python API，

```python
cd WeVisOne-VL/
python - <<'EOF'
from PIL import Image
from wevisone_vl import WeVisOneVL
from wevisone_vl.visualization import save_result

model = WeVisOneVL("tencent/WeVisOne-VL-4B", backend="transformers")  # or backend="vllm"
# model = WeVisOneVL("tencent/WeVisOne-VL-2B", backend="transformers")  # Use 2B instead

# Object-level: open-vocabulary detection
image = Image.open("demo/examples/images/livingroom.jpg").convert("RGB")
result = model.predict(image, task="detection", query=["sofa", "pillow", "coffee table", "lamp"])
save_result("outputs/detection", image, result)
EOF
```

### 像素级（抠图）

```bash
wevisone-vl --model tencent/WeVisOne-VL-4B \
--image data/dog.jpg --task matting --query dog \
--output-dir result/wevisone/matting
```

结果，

```bash
# latency 0.77 s
<ref>dog</ref><box><172><384><404><937><OBJ></box>

Saved results to result/wevisone/matting
# 输出：alpha.png / cutout.png（抠图）、masks/（逐实例掩码）
```

![](../../data/result/dog_wevisone_vl_matting.png)

或 Python API，

```python
cd WeVisOne-VL/
python - <<'EOF'
from PIL import Image
from wevisone_vl import WeVisOneVL
from wevisone_vl.visualization import save_result

model = WeVisOneVL("tencent/WeVisOne-VL-4B", backend="transformers")

# Pixel-level: promptable alpha matting
image = Image.open("demo/examples/images/seabreeze.jpg").convert("RGB")
result = model.predict(image, task="matting", query="person")
save_result("outputs/matting", image, result)
EOF
```

## 训练

两阶段流水线：先 SFT（监督微调）教模型「会做」，再 RL（GRPO 强化学习）教模型「做好」——同 LLM 的 SFT → RLHF/RLVR：

| 阶段 | 数据 | 优化 |
| --- | --- | --- |
| **SFT** | JSONL 对话：标准答案（`<ref>/<box>/<OBJ>`）+ 掩码 | 交叉熵模仿，教会任务格式与输出语法（含像素解码器） |
| **RL** | prompt + 参考答案 | 规则奖励（box F1 等）把质量推过模仿上限；不更新像素解码器 |

下面小用例统一用 2B 同一模型串联跑通：数据 → SFT → RL → checkpoint 复用。

### 训练依赖

SFT 用主环境，

```bash
conda activate wevisone
cd WeVisOne-VL/
pip install -e ".[train]"
# DeepSpeed 导入时检查 CUDA 版本；未装系统 toolkit（如 /usr/local/cuda）时，指向 pip 依赖自带的 nvcc 即可
export CUDA_HOME=$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cu13
```

RL 单独建环境，

```bash
conda create -n wevisone-rl python=3.12 -y
conda activate wevisone-rl
# verl 0.9.1 要求 vllm 0.24 / transformers 5.9，与推理环境（vllm 0.23 / transformers 5.12）冲突；
# scipy 是 reward.py 的依赖，verl 未自带
pip install "verl[vllm]==0.9.1" pyarrow scipy

# verl 默认 attn_implementation=flash_attention_2；v2.8.3 无 torch 2.11 的 cu13 wheel，装 torch 2.10 的即可
wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
pip install ./flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
```

### 数据准备

复用「推理」一节的输出当标注，生成 5 条 SFT 样本、3 条 RL 提示，

```bash
conda activate wevisone
cd start-deep-learning/
# <WeVisOne-VL 路径> 换成本地克隆位置；也可先 export WEVISONE_REPO=<路径>，之后省去 --repo
python practice/WeVisOne-VL/build_train_data.py --repo <WeVisOne-VL 路径>
# 产物：WeVisOne-VL/outputs/wevisone_small/（已被其 .gitignore 忽略）
#   sft_data.jsonl + sft_data.yaml（SFT）、rl_prompts.jsonl（RL）
```

- 生成代码见 [build_train_data.py](build_train_data.py)
- 数据格式见 [training/README.md](https://github.com/Tencent/WeVisOne-VL/blob/main/training/README.md)

自备数据时按同样格式写 JSONL：

- prompt 沿用官方模板（`wevisone_vl/prompts.py`），坐标为 0-1000 的整数 token
- 答案带 `<OBJ>` 且提供 `masks`（全图灰度 PNG）→ 训练像素解码器；否则只贡献语言损失
- 拒识样本答案写 `<box>none</box>`
- RL 的 `task` 字段选奖励函数（见「RL」一节末尾的奖励函数表）

### SFT（监督微调）

```bash
conda activate wevisone
cd WeVisOne-VL/
unset all_proxy ALL_PROXY http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY
# 首次运行会下载 2B 权重（约 4.9G）
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_HOME=$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cu13

# 24G 跑不动全参（权重+梯度+AdamW fp32 ≈ 16B/参数：4B≈77G、2B≈39G）：
# 冻结 LLM/ViT/Merger，只训 9.6M 像素解码器；全参去掉 --tune_* False，需自写 ZeRO-3 offload config 或更大显存
# 换 4B 只改 MODEL_PATH 与 OUTPUT_DIR（实测峰值约 21.5G，较满）
MODEL_PATH=tencent/WeVisOne-VL-2B \
DATA_CONFIG=outputs/wevisone_small/sft_data.yaml OUTPUT_DIR=outputs/sft_small \
bash training/scripts/sft.sh \
  --tune_llm False --tune_vision False --tune_merger False \
  --train_mask_decoder True --mask_decoder_lr 1e-5 \
  --num_train_epochs 3 --gradient_accumulation_steps 1 \
  --learning_rate 1e-5 --logging_steps 1 --save_strategy no
```

结果（`loss_mask` 递减 = 像素解码器在学习；`loss_text` 是冻结 LLM 的语言损失，仅记录）：

```text
{'loss': '1.537', 'grad_norm': '7.732', 'learning_rate': '0', 'loss_text': '1.066', 'loss_mask': '0.4712', 'epoch': '0.25'}
{'loss': '1.501', 'grad_norm': '5.159', 'learning_rate': '4.288e-06', 'loss_text': '1.066', 'loss_mask': '0.4355', 'epoch': '2'}
{'loss': '1.496', 'grad_norm': '4.888', 'learning_rate': '1.726e-06', 'loss_text': '1.066', 'loss_mask': '0.4296', 'epoch': '2.5'}
{'train_runtime': '4.746', 'train_samples_per_second': '3.161', 'train_steps_per_second': '2.529', 'train_loss': '1.613', 'epoch': '3'}
```

checkpoint 可直接复用推理（输出目录 = HF 模型 + processor + `mask_decoder.pt`）：

```bash
wevisone-vl --model outputs/sft_small \
  --image outputs/wevisone_small/images/dog.jpg --task matting --query dog \
  --output-dir outputs/sft_small_check
# 输出：<ref>dog</ref><box><172><386><398><937><OBJ></box>
```

### RL（GRPO + verl）

```bash
conda activate wevisone-rl
cd WeVisOne-VL/
unset all_proxy ALL_PROXY http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY

# JSONL → verl parquet（最后一条 assistant 消息 = 参考答案）
python -m training.rl.build_dataset \
  --input outputs/wevisone_small/rl_prompts.jsonl \
  --output outputs/wevisone_small/rl_prompts.parquet

# 承接上节 SFT 输出（2B）；单卡 24G：FSDP2 CPU offload + 冻结 ViT + bf16 + 小 batch；
# max_model_len 必须显式设置，vllm 默认取模型的 262144 会撑爆 KV cache
MODEL_PATH=outputs/sft_small \
TRAIN_FILES=outputs/wevisone_small/rl_prompts.parquet \
OUTPUT_DIR=outputs/rl_small \
MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=256 MAX_TOKENS_PER_GPU=4096 \
bash training/scripts/rl.sh \
  data.train_batch_size=3 \
  actor_rollout_ref.actor.ppo_mini_batch_size=3 \
  actor_rollout_ref.actor.fsdp_config.offload_policy=True \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.actor.freeze_vision_tower=True \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
  actor_rollout_ref.rollout.max_model_len=2048 \
  actor_rollout_ref.rollout.enforce_eager=True \
  trainer.total_epochs=2 trainer.save_freq=2
```

结果（`critic/score/mean` = box F1 奖励；结束时 ray 的内存压力警告是清理噪音，训练已完成）：

```text
step:1 - actor/loss:0.00013 - actor/kl_loss:0.0131 - actor/grad_norm:52.75 \
  - critic/score/mean:0.9213 - response_length/mean:20.67 - timing_s/step:30.25
step:2 - actor/loss:0.000119 - actor/kl_loss:0.012 - actor/grad_norm:56.5 \
  - critic/score/mean:0.9289 - response_length/mean:20.67 - timing_s/step:22.52
Training Progress: 100%|██| 2/2 [00:52]
copied mask_decoder.pt to outputs/rl_small/global_step_2/actor/huggingface
```

导出的 HF 目录同样直接复用，

```bash
conda activate wevisone
wevisone-vl --model outputs/rl_small/global_step_2/actor/huggingface \
  --image outputs/wevisone_small/images/dog.jpg --task detection \
  --query $'dog\ncar\nbicycle\nmotorcycle' \
  --output-dir outputs/rl_small_check
# 四类目标全中（SFT → RL 同一 2B，2 步小用例权重变化极小）
```

奖励函数（`task` 字段 → `training/rl/reward.py`）：

| `task` | 奖励 |
| --- | --- |
| `detection` / `referring` / `visual_prompt` / `ocr_grounding` | box F1（按类匈牙利匹配，`2·ΣIoU³/(N_gt+N_pred)`） |
| `ocr` | 归一化文本标签上的 box F1 |
| `segmentation` / `matting` | box F1（仅统计后带 `<OBJ>` 的框） |
| `point` | 软点 F1（`1 − 距离/对角线`） |
| `count_box` / `count_point` | `0.5·F1 + 计数正确得 1` |
| 参考答案为 `none` | 负样本：预测无目标得 1，否则 0 |

## 实测

一句话：**推理 4B 约 12 GiB 随便跑；SFT 冻结式约 20 GiB；RL 单卡上限 2B。**

条件：RTX 5090 24G · 60G 内存 · torch 2.11+cu130 · 单图 768×576 · SFT batch 2

口径：推理为 `torch.cuda` 峰值，SFT/Demo 为 `nvidia-smi`（含 CUDA 上下文），RL 为 verl 自报 + vllm 预留。

| 场景 | 显存峰值 |
| --- | --- |
| 推理 4B 检测 | 9.3 GiB |
| 推理 4B 抠图（含像素解码） | 12.1 GiB |
| 推理 2B 检测 | 4.7 GiB |
| Demo 4B（Gradio 常驻） | 9.4 GiB |
| SFT 4B（只训解码器） | 21.5 GiB |
| SFT 2B（同上） | 19.0 GiB |
| RL 2B（vllm 采样相） | ~7.3 GiB |
| RL 2B（训练相） | ~7.5 GiB |

- **推理**：权重主导，24G 富余；vllm 后端按 `gpu_memory_utilization` 预留（默认 0.45 ≈ 10.8 GiB）
- **SFT**：冻结式是激活值主导——batch 2 就 19~21.5G（2B/4B 仅差 2.5G），放大 batch / 像素 / 序列前先看余量；全参 ≈ 16 B/参数（4B≈77G、2B≈39G），24G 装不下（只训 LLM 也超）；官方出路只有模块开关训小模块；LoRA 无官方支持，offload 需自写 ZeRO-3 config（训的参数不变，状态搬 CPU：拿速度换显存）
- **RL**：actor + ref + vllm 三份同存，单卡上限 2B（CPU offload 后内存 ~56G）；4B 要多卡——官方 rl.sh 默认参数（batch 128、rollout.n=8）本就按多卡设计
