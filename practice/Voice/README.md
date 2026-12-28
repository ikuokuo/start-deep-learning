# 语音模型

本地语音链路部署：语音输入（ASR）+ 语音朗读（TTS），配合 LLM 组成完整对话。

- 语音输入（ASR）
  - [SenseVoice](https://github.com/FunAudioLLM/SenseVoice)
- 语音朗读（TTS）
  - [CosyVoice2](https://github.com/FunAudioLLM/CosyVoice) 实时朗读（流式）
  - [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 音色复刻（微调）

## 环境

- 系统：Ubuntu 24.04
- GPU：RTX 5090 Laptop 24GB（Blackwell sm_120，torch 必须 ≥ 2.7 + cu128 轮子）
- Python：conda 环境，各模型独立

## 准备

| | SenseVoice | CosyVoice2 | GPT-SoVITS |
|---|---|---|---|
| 用途 | ASR 语音输入 | TTS 实时朗读（流式） | TTS 音色复刻（微调） |
| 环境 | `sensevoice` | `cosyvoice2` | `gptsovits` |
| torch | 2.16.0（PyPI） | 2.7.1+cu128 | 2.11.0+cu128 |
| 基线 commit | `58bdc28` | `06becc8` | `6d51ffc` |
| 显存（推理） | ~1G | ~4G | ~4G |
| 端口 | 50002 | 50001 | 9880 |

通则（各小节不再重复）：

- 部署根目录设 `WORKDIR`（默认 `~/voice`，按需改），后续命令以 `$WORKDIR` 代指，在任意目录执行均可。
- 代码改动导出在 [patches/](patches/)，patch 失配（上游已更新）时可参考"改动"重做。

```bash
# 部署根目录
export WORKDIR=~/voice
# PATCHES 根目录
export PATCHES=<start-deep-learning>/practice/Voice/patches
```

<!--
export WORKDIR=~/Nebul/voice
export PATCHES=~/Nebul/start-deep-learning/practice/Voice/patches
-->

### SenseVoice

```bash
git clone --depth 1 https://github.com/FunAudioLLM/SenseVoice.git $WORKDIR/SenseVoice
cd $WORKDIR/SenseVoice

# conda 环境
conda create -n sensevoice python=3.12 -y
conda activate sensevoice

# torch：PyPI 最新版即可，自带 CUDA 运行库
pip install torch torchaudio

# 依赖
pip install -r requirements.txt

# 模型（modelscope 需直连，先 unset 代理）
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
modelscope download --model iic/SenseVoiceSmall --local_dir pretrained_models/SenseVoiceSmall

# 本机代码补丁
patch -p1 < $PATCHES/SenseVoice/repo-changes.patch
```

改动（`patches/SenseVoice/repo-changes.patch`）：

1. `api.py` 的 `model_dir` 指向本地目录（原值从远端拉）
2. 端口改为 `SENSEVOICE_PORT` 环境变量（默认 50002，本机 50000 被 Jenkins 占用）
3. 新增 OpenAI 兼容 `POST /v1/audio/transcriptions`

验证：`python verify.py <音频.wav>`，实测 RTF 0.081，中英自动识别，带标点与情感标签。

### CosyVoice2

```bash
git clone --depth 1 https://github.com/FunAudioLLM/CosyVoice.git $WORKDIR/CosyVoice2
cd $WORKDIR/CosyVoice2

# 子模块 third_party/Matcha-TTS
git submodule update --init --depth 1

# conda 环境
conda create -n cosyvoice2 python=3.12 -y
conda activate cosyvoice2

# torch 必须锁 2.7.1：
#  ≥2.9 会逼升 transformers 5.x，破坏 Qwen2LM 前向（症状：复读到 2000 token 上限）
pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128

# 依赖：官方 requirements 的 torch==2.3.1 / grpcio==1.57 / openai-whisper==20231117
#  在 py3.12 编译失败，先解 pin；deepspeed 删掉（推理用不到，import 时还要求 CUDA_HOME 编 CUDA op）
grep -v "^torch==\|^torchaudio==\|^deepspeed" requirements.txt \
  | sed "s/^grpcio==1.57.0/grpcio>=1.62/; s/^grpcio-tools==1.57.0/grpcio-tools>=1.62/; s/^openai-whisper==20231117/openai-whisper/" \
  > requirements-5090.txt
pip install -r requirements-5090.txt

# 额外补装
pip install "transformers==4.51.3" "setuptools<81" nvidia-cublas-cu12

# onnxruntime（speech tokenizer）的 CUDA 依赖 cudnn8：
#  不能直接装进环境（会把 torch 需要的 cudnn 9 顶掉），解包到仓库旁路目录喂给它
mkdir -p third_party/cudnn8 && cd third_party/cudnn8
pip download "nvidia-cudnn-cu12==8.9.7.29" --no-deps -d /tmp
unzip -qo /tmp/nvidia_cudnn_cu12-8.9.7.29-*.whl
cd $WORKDIR/CosyVoice2

# 模型
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
modelscope download --model iic/CosyVoice2-0.5B --local_dir pretrained_models/CosyVoice2-0.5B

# wetext 离线化：数字/日期朗读的文本正则化 fst
#  modelscope API 现要 token，必须手动补缓存（直连）
cd ~/.cache/modelscope/hub/pengzhendong/wetext
mkdir -p zh/tn
curl -sL "https://www.modelscope.cn/models/pengzhendong/wetext/resolve/master/zh/tn/tagger.fst" -o zh/tn/tagger.fst
curl -sL "https://www.modelscope.cn/models/pengzhendong/wetext/resolve/master/zh/tn/verbalizer.fst" -o zh/tn/verbalizer.fst
cd $WORKDIR/CosyVoice2

# 本机代码补丁 + 新文件
patch -p1 < $PATCHES/CosyVoice2/repo-changes.patch
cp $PATCHES/CosyVoice2/api.py .
cp $PATCHES/CosyVoice2/requirements-5090.txt .
```

改动（`patches/CosyVoice2/repo-changes.patch`）：

1. `cosyvoice/llm/llm.py`：`Qwen2ForCausalLM.from_pretrained(...)` 加 `.float()`——新版 transformers 按 config bf16 初始化，与 fp32 checkpoint 混用报 dtype 错。
2. `cosyvoice/cli/frontend.py`：wetext 改为显式传 fst 路径（上面补的缓存），不再每次调 modelscope API。

新文件（`patches/CosyVoice2/`）：

3. `api.py`：自写 TTS 服务，`GET /tts` + OpenAI 兼容 `POST /v1/audio/speech`，均支持 `stream` 流式（chunked WAV）。

验证：`python verify.py`，零样本克隆 `asset/zero_shot_prompt.wav` 音色合成 50 字，实测 11.92s、RTF 0.242，输出回喂 SenseVoice 转写逐字一致。

### GPT-SoVITS

```bash
git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS.git $WORKDIR/GPT-SoVITS
cd $WORKDIR/GPT-SoVITS

# conda 环境
conda create -n gptsovits python=3.12 -y
conda activate gptsovits

# torch 先装 cu128 轮子
#  install.sh 装 PyPI 版会与 cu128 torch 混用，torchaudio 扩展加载失败
pip install torch torchaudio torchcodec --index-url https://download.pytorch.org/whl/cu128

# 官方脚本：装 ffmpeg/cmake/依赖/预训练包（4.4G）
unset ALL_PROXY all_proxy
bash install.sh --device CU128 --source HF-Mirror

# 脚本没覆盖的运行时依赖
pip install resampy nvidia-npp-cu12 nvidia-cublas

# 本机代码补丁
patch -p1 < $PATCHES/GPT-SoVITS/repo-changes.patch
```

改动（`patches/GPT-SoVITS/repo-changes.patch`）：

1. `api_v2.py` 新增 OpenAI 兼容 `POST /v1/audio/speech`。

install.sh 两处易断，断了就这么续：

- 无终端环境跑会踩 `tput` 报错中断（ERR trap）——重跑加 `WORKFLOW=true` 绕过。
- 下载中断——预训练包解压到 `GPT_SoVITS/pretrained_models/` 会自动跳过；G2PW/nltk/jtalk 没到位就跑 [patches/GPT-SoVITS/install-remaining.sh](patches/GPT-SoVITS/install-remaining.sh)（ModelScope 源）。

验证（仓库根目录，需参考音频）：

```bash
printf '希望你以后能够做的比我还好呦。' > ref_text.txt
printf '收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福让我心中充满了甜蜜的快乐，笑容如花儿般绽放。' > target_text.txt
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/npp/lib:$LD_LIBRARY_PATH"
unset no_proxy NO_PROXY
PYTHONPATH="$PWD" python GPT_SoVITS/inference_cli.py \
  --gpt_model GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt \
  --sovits_model GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth \
  --ref_audio <参考音频.wav> --ref_text ref_text.txt --ref_language 中文 \
  --target_text target_text.txt --target_language 中文 --output_path output
```

v2 预训练底模少样本克隆即可用；要高相似度再走 WebUI（`python webui.py`）微调全流程。输出回喂 SenseVoice 转写一致。

## 运行

三个服务逐个运行（各开一个终端）：

```bash
# SenseVoice（ASR）
cd $WORKDIR/SenseVoice && conda activate sensevoice
unset no_proxy NO_PROXY
python api.py   # 127.0.0.1:50002，文档 /docs

# CosyVoice2（TTS）
cd $WORKDIR/CosyVoice2 && conda activate cosyvoice2
unset no_proxy NO_PROXY
# onnxruntime（speech tokenizer）需要 cu12 cublas + cudnn8，否则退回 CPU
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cublas/lib:$PWD/third_party/cudnn8/nvidia/cudnn/lib:$LD_LIBRARY_PATH"
python api.py   # 127.0.0.1:50001

# GPT-SoVITS（TTS）
cd $WORKDIR/GPT-SoVITS && conda activate gptsovits
unset no_proxy NO_PROXY
# onnxruntime（训练标注用）需要 cu13 cublas
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/npp/lib:$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH"
python api_v2.py -a 127.0.0.1 -p 9880   # 127.0.0.1:9880，文档 /docs
```

或一条命令后台全起（[start.sh](start.sh)，日志在 `/tmp/<name>_api.log`）：

```bash
bash start.sh   # 全启；单个：bash start.sh sensevoice|cosyvoice2|gptsovits
pkill -f 'api.py|api_v2.py'   # 停止
```

| | 模型 | 服务 | 端口 | 接口 |
|---|---|---|---|---|
| 语音输入 | SenseVoice | 仓库自带 FastAPI（patch 过） | **50002** | `POST /v1/audio/transcriptions`（OpenAI 兼容） |
| 朗读·流式 | CosyVoice2 | 自写 FastAPI | **50001** | `POST /v1/audio/speech`（OpenAI 兼容） |
| 朗读·微调 | GPT-SoVITS | 仓库自带 api_v2（patch 过） | **9880** | `POST /v1/audio/speech`（OpenAI 兼容） |

三个服务同时常驻 < 9G 显存。

## 使用

### 兼容接口（agent 对接）

三个服务都提供 OpenAI Audio API 端点，openai 客户端库直连（`api_key` 任意）：

```python
from openai import OpenAI

asr = OpenAI(base_url="http://127.0.0.1:50002/v1", api_key="none")
t = asr.audio.transcriptions.create(model="sensevoice-small", file=open("audio.wav", "rb"))

tts = OpenAI(base_url="http://127.0.0.1:50001/v1", api_key="none")
with tts.audio.speech.with_streaming_response.create(
    model="cosyvoice2-0.5b", input="要合成的文本", voice="default",
) as r:
    wav = r.read()

gsv = OpenAI(base_url="http://127.0.0.1:9880/v1", api_key="none")
with gsv.audio.speech.with_streaming_response.create(
    model="gpt-sovits", input="要合成的文本",
    extra_body={"ref_audio_path": "参考音频.wav", "prompt_text": "参考音频的文本"},
) as r:
    wav = r.read()
```

扩展字段（超出 OpenAI 规范的自定义参数）：

- CosyVoice2：`prompt_text` + `prompt_wav`（或 `voice` 传 `"<参考文本>|<参考音频路径>"`）；`response_format` 支持 `wav`/`pcm`；`stream: true` 走 chunked WAV 流式（首块音频实测 ~1.3s，整段 7s 的长文本可边收边播，头部长度字段为 `0xFFFFFFFF` 哨兵，ffmpeg/soundfile 可读）。
- GPT-SoVITS：必须给 `ref_audio_path` + `prompt_text`（或 `voice` 传 `"<参考音频路径>|<参考文本>"`）；`text_lang`/`prompt_lang` 默认 `zh`；`response_format` 仅 `wav`。

流式收播（openai SDK）：

```python
with tts.audio.speech.with_streaming_response.create(
    model="cosyvoice2-0.5b", input="要合成的文本", voice="default",
    extra_body={"stream": True},
) as r:
    for chunk in r.iter_bytes():   # 44 字节 WAV 头 + PCM 块，边收边播
        play(chunk)
```

### 原生接口

```bash
# SenseVoice：POST /api/v1/asr（multipart files，返回带情感标签的 raw_text）
curl http://127.0.0.1:50002/api/v1/asr -F files=@<音频.wav>

# CosyVoice2：GET /tts（stream=true 为 chunked WAV 流式）
curl -G "http://127.0.0.1:50001/tts" --data-urlencode "text=今天天气真不错。" -o out.wav
curl -G "http://127.0.0.1:50001/tts" --data-urlencode "stream=true" --data-urlencode "text=今天天气真不错。" -o out.wav
curl -G "http://127.0.0.1:50001/tts" \
  --data-urlencode "text=要合成的文本" \
  --data-urlencode "prompt_text=参考音频的文本" \
  --data-urlencode "prompt_wav=asset/zero_shot_prompt.wav" -o out.wav

# GPT-SoVITS：POST /tts（微调音色用 -s/-g 启动参数换权重，接口不变）
curl http://127.0.0.1:9880/tts -X POST -H "Content-Type: application/json" -d '{
  "text": "要合成的文本", "text_lang": "zh",
  "ref_audio_path": "参考音频.wav", "prompt_text": "参考音频的文本", "prompt_lang": "zh"
}' -o out.wav
```

### 回环自测

TTS 输出 → SenseVoice 转写，本地最快的 TTS 质检。

- [test.sh](test.sh) 一键跑：服务在位检查 → ASR → 两个 TTS 合成 → 回环转写比对（归一化后比对，忽略 ASR 附加的情感标签与标点）：

```bash
bash test.sh [参考音频.wav]   # 默认 $WORKDIR/CosyVoice2/asset/zero_shot_prompt.wav（需 export WORKDIR）
```

实测：CosyVoice2 / GPT-SoVITS 均逐字一致（GPT-SoVITS 偶发语气词波动属采样正常，脚本会标 WARN 提示人工听音）。
