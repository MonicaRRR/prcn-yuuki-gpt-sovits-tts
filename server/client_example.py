#!/usr/bin/env python3
"""Quick local Python client example for the Yuuki (骑士君 / 佑树) GPT-SoVITS v2 TTS API."""

from pathlib import Path
import requests

API_BASE = "http://127.0.0.1:9880"


def synthesize(
    text: str,
    out_path: str,
    *,
    character: str = "骑士君",
    text_lang: str = "ja",
    emotion: str = "normal",
    speed: float = 1.0,
    fmt: str = "wav",
) -> Path:
    resp = requests.post(
        f"{API_BASE}/tts",
        json={
            "character": character,
            "text": text,
            "text_lang": text_lang,
            "emotion": emotion,
            "speed": speed,
            "format": fmt,
        },
        timeout=120,
    )
    resp.raise_for_status()
    p = Path(out_path)
    p.write_bytes(resp.content)
    return p


if __name__ == "__main__":
    p_ja = synthesize(
        "モニカ、大丈夫？僕がそばにいるから、もう一人じゃないよ。",
        "yuuki_ja.wav",
        character="骑士君",
        text_lang="ja",
        emotion="normal",
        fmt="wav",
    )
    print("Saved:", p_ja)

    p_zh = synthesize(
        "莫妮卡，别怕，我一直都在你身边。",
        "yuuki_zh.mp3",
        character="yuuki",
        text_lang="zh",
        emotion="normal",
        fmt="mp3",
    )
    print("Saved:", p_zh)
