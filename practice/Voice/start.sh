#!/bin/bash
# 一键启动三个语音服务（后台，日志 /tmp/<name>_api.log）
# 用法：bash start.sh [sensevoice|cosyvoice2|gptsovits]（不带参数则全启）
# 说明：部署根目录取 $WORKDIR（见 README.md 准备小节，需 export）

source ~/miniconda3/etc/profile.d/conda.sh
unset ALL_PROXY all_proxy no_proxy NO_PROXY

start_sensevoice() {
    (cd "$WORKDIR/SenseVoice" && conda activate sensevoice && \
     nohup python api.py > /tmp/sensevoice_api.log 2>&1 &)
    echo "SenseVoice  -> http://127.0.0.1:50002"
}

start_cosyvoice2() {
    (cd "$WORKDIR/CosyVoice2" && conda activate cosyvoice2 && \
     export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cublas/lib:$PWD/third_party/cudnn8/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}" && \
     nohup python api.py > /tmp/cosyvoice_api.log 2>&1 &)
    echo "CosyVoice2  -> http://127.0.0.1:50001"
}

start_gptsovits() {
    (cd "$WORKDIR/GPT-SoVITS" && conda activate gptsovits && \
     export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/npp/lib:$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}" && \
     nohup python api_v2.py -a 127.0.0.1 -p 9880 > /tmp/gptsovits_api.log 2>&1 &)
    echo "GPT-SoVITS  -> http://127.0.0.1:9880"
}

case "${1:-all}" in
    sensevoice) start_sensevoice ;;
    cosyvoice2) start_cosyvoice2 ;;
    gptsovits)  start_gptsovits ;;
    all) start_sensevoice; start_cosyvoice2; start_gptsovits ;;
    *) echo "用法：bash start.sh [sensevoice|cosyvoice2|gptsovits]"; exit 1 ;;
esac

echo "就绪约需 1 分钟（模型加载）；停止：pkill -f 'api.py|api_v2.py'"
