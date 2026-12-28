"""CosyVoice2 TTS API.

GET  /tts?text=...&prompt_text=...&prompt_wav=...&stream=true
POST /v1/audio/speech  (OpenAI Audio compatible, stream field as extension)

stream=true: chunked WAV（首包 ~ 150ms 级，客户端边收边播）；
WAV 头长度字段填 0xFFFFFFFF 哨兵（流式未知总长，ffmpeg/soundfile 按实际数据读）。
"""
import io
import struct
import sys

sys.path.append("third_party/Matcha-TTS")
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from cosyvoice.cli.cosyvoice import CosyVoice2

app = FastAPI()
cosyvoice = CosyVoice2("pretrained_models/CosyVoice2-0.5B", load_jit=False, load_trt=False, fp16=False)


def _infer(text, prompt_text, prompt_wav, speed, text_frontend, stream):
    if prompt_text and prompt_wav:
        return cosyvoice.inference_zero_shot(text, prompt_text, prompt_wav, stream=stream, speed=speed, text_frontend=text_frontend)
    return cosyvoice.inference_cross_lingual(text, prompt_wav or "asset/zero_shot_prompt.wav", stream=stream, speed=speed, text_frontend=text_frontend)


def _pcm16(speech):
    return (speech.numpy().squeeze() * 32767).astype("<i2").tobytes()


def wav_bytes(speech, sr):
    buf = io.BytesIO()
    sf.write(buf, speech.numpy().squeeze(), sr, format="WAV")
    buf.seek(0)
    return buf


def wav_stream(chunks_iter, sr):
    """chunked WAV：44 字节标准头，RIFF/data 长度填 0xFFFFFFFF（流式未知总长的哨兵值，
    ffmpeg / soundfile 等按实际数据读取；python 严格 wave 模块不支持流式 WAV）"""
    nch, bits = 1, 16
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 0xFFFFFFFF, b"WAVE", b"fmt ", 16, 1, nch, sr,
        sr * nch * bits // 8, nch * bits // 8, bits, b"data", 0xFFFFFFFF,
    )

    def gen():
        yield header
        for j in chunks_iter:
            yield _pcm16(j["tts_speech"])

    return gen()


@app.get("/tts")
def tts(text: str, prompt_text: str = "", prompt_wav: str = "", speed: float = 1.0, text_frontend: bool = True, stream: bool = False):
    if not text:
        raise HTTPException(400, "text required")
    try:
        it = _infer(text, prompt_text, prompt_wav, speed, text_frontend, stream)
    except Exception as e:
        raise HTTPException(500, str(e))
    if stream:
        return StreamingResponse(wav_stream(it, cosyvoice.sample_rate), media_type="audio/wav")
    chunk = next(iter(it))["tts_speech"]
    return StreamingResponse(wav_bytes(chunk, cosyvoice.sample_rate), media_type="audio/wav")


class SpeechRequest(BaseModel):
    model: str = "cosyvoice2-0.5b"
    input: str
    voice: str = "default"
    response_format: str = "wav"
    speed: float = 1.0
    # extensions (beyond OpenAI spec)
    stream: bool = False
    prompt_text: str = ""
    prompt_wav: str = ""


@app.post("/v1/audio/speech")
def openai_speech(req: SpeechRequest):
    """OpenAI Audio API compatible POST /v1/audio/speech."""
    if req.response_format not in ("wav", "pcm"):
        raise HTTPException(400, "response_format must be wav or pcm")
    prompt_text, prompt_wav = req.prompt_text, req.prompt_wav
    if (not prompt_text or not prompt_wav) and req.voice not in ("", "default") and "|" in req.voice:
        prompt_text, prompt_wav = req.voice.split("|", 1)
    kwargs = dict(speed=req.speed)
    try:
        if req.stream:
            # 流式仅 wav（chunked WAV）
            it = _infer(req.input, prompt_text, prompt_wav, req.speed, True, True)
            return StreamingResponse(wav_stream(it, cosyvoice.sample_rate), media_type="audio/wav")
        it = _infer(req.input, prompt_text, prompt_wav, req.speed, True, False)
        chunk = next(iter(it))["tts_speech"]
    except Exception as e:
        raise HTTPException(500, str(e))
    if req.response_format == "pcm":
        return Response(content=_pcm16(chunk), media_type="audio/pcm")
    return StreamingResponse(wav_bytes(chunk, cosyvoice.sample_rate), media_type="audio/wav")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=50001)
