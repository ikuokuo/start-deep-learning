#!/bin/bash
# 语音链路回环自测：服务检查 → ASR → 两个 TTS 合成 → 回环转写比对
# 用法：bash test.sh [参考音频.wav]
#  默认参考音频：$WORKDIR/CosyVoice2/asset/zero_shot_prompt.wav（未设 WORKDIR 则 ~/voice）
# 前置：三个服务已启动（见 README.md 运行小节）

set -euo pipefail

TEXT="今天天气真不错。"
REF="${1:-${WORKDIR:-$HOME/voice}/CosyVoice2/asset/zero_shot_prompt.wav}"
if [ ! -f "$REF" ]; then
    echo "FAIL: 参考音频不存在：$REF"
    echo "     export WORKDIR=<部署根目录> 后重跑，或 WORKDIR=<部署根目录> bash test.sh，或 bash test.sh <参考音频.wav>"
    exit 1
fi
REF_TEXT="希望你以后能够做的比我还好呦。"

ASR=http://127.0.0.1:50002/v1/audio/transcriptions
CV=http://127.0.0.1:50001
GSV=http://127.0.0.1:9880
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# 归一化比对（ASR 会附加情感标签，忽略标点/emoji）
norm() { python3 -c "import re,sys; print(re.sub(r'[^\w]', '', re.sub(r'[\U0001F300-\U0001FAFF☀-⛓]', '', sys.argv[1])))" "$1"; }

# 1. 服务在位
for p in 50002 50001 9880; do
    curl -s -m 5 "http://127.0.0.1:$p/docs" -o /dev/null \
        || { echo "FAIL: 端口 $p 服务未启动（见 README.md 运行小节）"; exit 1; }
done
echo "== 服务在位: SenseVoice(50002) CosyVoice2(50001) GPT-SoVITS(9880)"

# 2. ASR：转写参考音频
echo "== SenseVoice 转写参考音频"
asr_ref=$(curl -sS -m 300 -F "file=@$REF" $ASR | python3 -c 'import json,sys; print(json.load(sys.stdin)["text"])')
echo "   $asr_ref"
[ -n "$asr_ref" ] || { echo "FAIL: ASR 空结果"; exit 1; }

# 3. CosyVoice2 合成 → 回环
echo "== CosyVoice2 合成 → 回环"
curl -sS -m 300 -G "$CV/tts" \
    --data-urlencode "text=$TEXT" \
    --data-urlencode "prompt_text=$REF_TEXT" \
    --data-urlencode "prompt_wav=$REF" -o "$TMP/cv.wav"
asr_cv=$(curl -sS -m 300 -F "file=@$TMP/cv.wav" $ASR | python3 -c 'import json,sys; print(json.load(sys.stdin)["text"])')
echo "   合成 $(python3 -c "import wave; w=wave.open('$TMP/cv.wav'); print(f'{w.getnframes()/w.getframerate():.1f}s')")"
echo "   转写 $asr_cv"
[ "$(norm "$asr_cv")" = "$(norm "$TEXT")" ] && echo "   PASS: 逐字一致" || echo "   WARN: 不一致（数字/标点轻微差异可接受，需人工听音）"

# 4. GPT-SoVITS 合成 → 回环
echo "== GPT-SoVITS 合成 → 回环"
curl -sS -m 300 "$GSV/v1/audio/speech" -X POST -H "Content-Type: application/json" \
    -d "{\"input\":\"$TEXT\",\"voice\":\"$REF|$REF_TEXT\"}" -o "$TMP/gsv.wav"
asr_gsv=$(curl -sS -m 300 -F "file=@$TMP/gsv.wav" $ASR | python3 -c 'import json,sys; print(json.load(sys.stdin)["text"])')
echo "   合成 $(python3 -c "import wave; w=wave.open('$TMP/gsv.wav'); print(f'{w.getnframes()/w.getframerate():.1f}s')")"
echo "   转写 $asr_gsv"
[ "$(norm "$asr_gsv")" = "$(norm "$TEXT")" ] && echo "   PASS: 逐字一致" || echo "   WARN: 不一致（语气词/个别字波动属采样正常，需人工听音）"

echo "== 完成"
