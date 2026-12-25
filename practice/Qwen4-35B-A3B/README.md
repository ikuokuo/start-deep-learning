# [Qwen4-35B-A3B][]

[Qwen4-35B-A3B]: https://huggingface.co/Qwen/Qwen4-35B-A3B

[Qwen4-35B-A3B][] 是通义 2026 年 12 月推出的开源 MoE 模型：总参数 35B、每 token 激活约 3B，原生 1M 上下文，支持图像与视频理解，Apache 2.0 协议——旗舰能力，量化后单卡也能跑。

以下是本地单卡部署的实践记录。

## 方案

- 系统：Ubuntu 24.04
- GPU：RTX 5090 24GB
- 推理引擎：Basalt
- 模型格式：Unsloth GGUF
- 推荐量化：UD-IQ4_XS
- MTP：GGUF 不含 MTP head，转换时抓取
- 上下文：原生支持 1M token，可调

详见 [idea.md](idea.md)。

## 准备

### 推理引擎

个人使用，推荐 Strata 或 Basalt。

- Strata: https://github.com/niko1221/strata
- Basalt: https://github.com/jesdga95/basalt

因为 Basalt 针对 RTX 5090 Blackwell 架构特化，所以选用了这个。

以下是准备步骤：

```bash
# 获取
#  从 Basalt GitHub Releases 页下载
# 解压
tar xzvf basalt-v0.11.0-linux-x64.tar.gz
# 软链
sudo ln -s `pwd`/basalt-v0.11.0-linux-x64 /usr/local/basalt
# 配置
cat <<-EOF >> ~/.bashrc
# basalt
export BASALT_HOME=/usr/local/basalt
export PATH=\$BASALT_HOME/bin:\$PATH
EOF
# 生效
source ~/.bashrc
# 检查
basalt --version
```

### 获取模型

获取 Unsloth 量化模型，下载 UD-IQ4_XS 或 UD-Q4_K_XL，

- Qwen4-35B-A3B-GGUF: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
  - UD-IQ4_XS: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS
  - UD-Q4_K_XL: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL

```bash
# 获取 Qwen4-35B-A3B-GGUF
#  UD-IQ4_XS（约 30 GB）Unsloth IQ4 动态量化 XS 档
#  mmproj-BF16.gguf（861 MB）视觉投影器，识图能力靠它；不用视觉可不下载
export HF_ENDPOINT=https://hf-mirror.com
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ4_XS/*" --include "mmproj-BF16.gguf" \
  --local-dir Qwen4-35B-A3B-GGUF
```

### 转换格式

转换器在 Basalt 源码仓库（预编译包不带），需要 Python 3.12+（< 3.15）环境：

```bash
# 源码
git clone https://github.com/jesdga95/basalt
cd basalt

# 依赖
#  nvidia-cublas 因引擎要求的 cuBLAS 13
python3 -m venv .venv
source .venv/bin/activate
pip install numpy jinja2 markupsafe regex pyyaml tqdm pillow pypdf psutil nvidia-cublas
```

GGUF 不含 MTP head，先从官方 BF16 checkpoint 抓 MTP 张量（31 个，1.72 GB），再转换。

```bash
export HF_ENDPOINT=https://hf-mirror.com
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

# 1. 抓取并校验 MTP 张量
python tools/convert/mtp_fetch.py fetch \
  --repo Qwen/Qwen4-35B-A3B --hidden 2048 --out ../Qwen4-35B-A3B-mtp
python tools/convert/mtp_fetch.py verify \
  --repo Qwen/Qwen4-35B-A3B --out ../Qwen4-35B-A3B-mtp

# 2. 转换
#  `--compat-bf16` 必须（GGUF 投影是 Q8_0，引擎要求 BF16）
#  实测输出 31.5 GiB，约 1 分钟
python tools/convert/convert.py \
  --gguf ../Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mmproj ../Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf \
  --mtp-source ../Qwen4-35B-A3B-mtp \
  --compat-bf16 \
  --name "Qwen4-35B-A3B UD-IQ4_XS" \
  --out ../Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS.basalt

# 3. 校验（逐张量比对，verify: OK）
python tools/convert/verify_pack.py \
  ../Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  --gguf ../Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --max-ram 4G
```

转换完成后：

```text
Qwen4-35B-A3B-GGUF/
├── UD-IQ4_XS/                            # 下载的 GGUF 分片（转换源，保留）
│   ├── Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf   20G
│   └── Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf   11G
├── mmproj-BF16.gguf                      # 视觉投影器（转换源，保留）861M
└── Qwen4-35B-A3B-UD-IQ4_XS.basalt        # 转换产物，basalt serve 直接加载 32G
Qwen4-35B-A3B-mtp/                        # 抓取的 MTP 张量（转换源，保留）
└── tensors/*.bin + mtp-manifest.json     1.8G
```

## 运行

```bash
# 激活环境
source basalt/.venv/bin/activate
export LD_LIBRARY_PATH="$(dirname "$(find "$PWD/basalt/.venv" -name libcublasLt.so.13)")"

# 启动服务
# `--vision dynamic` 开启识图；读图时借用专家缓存的显存槽，不占常驻显存。
basalt serve Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS.basalt \
  --python "$(which python)" \
  --port 8899 \
  --vision dynamic \
  --kv int8 --max-context 131072 --ple-io ram --max-running 1 --drafter mtp
```

提供 OpenAI 兼容 API，可访问 `http://127.0.0.1:8899/v1/models` 说明启动了。

### 实测

硬件：RTX 5090 Laptop 24GB（95 W），驱动 595.112.07。

| 指标 | 实测值（视觉开启） |
|---|---|
| 解码速度 | 154–240 tok/s（MTP 开启，接受率 60–95%；短输出峰值 300+ tok/s） |
| 首 token 延迟 | 短提示约 0.1–0.2 s，prefill 71 ms |
| 显存占用 | 约 19.7 GiB / 24 GB（专家 16.25 GiB + 其他 3.4 GiB；识图不占常驻显存） |
| 内存占用 | 专家卸载约 12.9 GiB，PLE 表锁定 RAM |
| 上下文 | 131072 token（KV int8 约 1.7 GiB） |
| 加载 | 约 30–40 s |

说明：

- 实测为 RTX 5090 **Laptop**（95 W 功耗墙），低于桌面版社区的 500–1,100 tok/s 参考属预期。
- MTP 生效：`/metrics` 中 `spec: 8`，draft 接受率 60% 以上。
- 官方 NVFP4 pack 或社区 STQ pack（自带 DFlash 2 drafter）比自转 pack 快，见 [idea.md](idea.md)。

## 使用

### DSH 使用

DSH 设置→模型→添加供应商。

理解图片，配置文件里加上 `input: [text, image]`。如下：

```yaml
- id: llm-pi-ai
  name: "@deepseek-ai/dsh-llm-pi-ai"
  config:
    providers:
      # ...
      basalt:
        displayName: Qwen4-35B-A3B
        api: openai-completions
        baseURL: http://127.0.0.1:8899/v1
        headers:
          Authorization: Bearer basalt
        models:
          - id: Qwen4-35B-A3B UD-IQ4_XS
            name: Qwen4-35B-A3B UD-IQ4_XS
            contextWindow: 131072
            input: [text, image]
```

理解视频，可以安装如下插件：

```bash
# 像发图片一样发视频，但要切路由到 basalt-video
pnpm dsh plugin --profile web add https://github.com/LeiBi2013/dsh-basalt-video-suite

# 提供工具让 AI 调用分析视频
pnpm dsh plugin --profile web add https://github.com/ARustamA/dsh-basalt-media
```

之后，配置文件里改下插件的配置。如 dsh-basalt-video-suite：

```yaml
- id: dsh-basalt-video-suite-adapter
  name: dsh-basalt-video-suite
  config:
    route: basalt-video
    baseUrl: http://127.0.0.1:8899/v1
    model: Qwen4-35B-A3B UD-IQ4_XS
    modelName: Qwen4-35B-A3B (basalt video)
    contextWindow: 131072
    maxTokens: 16384
```
