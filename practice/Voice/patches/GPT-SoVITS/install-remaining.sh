#!/bin/bash
# Remaining manual steps for GPT-SoVITS install (ModelScope source; hf-mirror flaky here)
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gptsovits
unset ALL_PROXY all_proxy http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

MIRROR=https://www.modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master
cd ~/Nebul/voice/GPT-SoVITS

dl() {
  # dl <url> <out>
  curl -L --retry 10 --retry-delay 5 --retry-all-errors -C - -o "$2" "$1"
}

echo "== 1. G2PWModel"
rm -f G2PWModel.zip
dl "$MIRROR/G2PWModel.zip" G2PWModel.zip
unzip -q -o G2PWModel.zip -d GPT_SoVITS/text
rm G2PWModel.zip
ls GPT_SoVITS/text/G2PWModel | head -3

echo "== 2. pip deps"
pip install -r extra-req.txt --no-deps
pip install -r requirements.txt

echo "== 3. nltk data"
PY_PREFIX=$(python -c "import sys; print(sys.prefix)")
rm -f nltk_data.zip
dl "$MIRROR/nltk_data.zip" nltk_data.zip
unzip -q -o nltk_data.zip -d "$PY_PREFIX"
rm nltk_data.zip

echo "== 4. open_jtalk dict"
PYOPENJTALK_PREFIX=$(python -c "import os, pyopenjtalk; print(os.path.dirname(pyopenjtalk.__file__))")
rm -f open_jtalk_dic_utf_8-1.11.tar.gz
dl "$MIRROR/open_jtalk_dic_utf_8-1.11.tar.gz" open_jtalk_dic_utf_8-1.11.tar.gz
tar -xzf open_jtalk_dic_utf_8-1.11.tar.gz -C "$PYOPENJTALK_PREFIX"
rm open_jtalk_dic_utf_8-1.11.tar.gz

echo "== ALL DONE"
