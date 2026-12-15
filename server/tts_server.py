"""Unified local HTTP TTS API for all trained Princess Connect! Re:Dive GPT-SoVITS v2 models.

Supports:
  - Both local workspace weights (output/tts/weights + reference_pool/manifest.json)
    AND Google Colab Drive exports (weights/GPT_weights_v2 + SoVITS_weights_v2 + reference_pool/<slug>/manifest.json)
  - Unicode NFC/NFD-safe character lookup by slug ("1053_モニカ"), Japanese name ("モニカ"),
    4-digit unit ID ("1053"), or English alias ("monika", "ninon")
  - Hot-swapping character weights on demand with thread-safe serialization
  - Safe speed adjustment via ffmpeg atempo (avoids GPT-SoVITS internal speed_factor truncation)
  - WAV / MP3 / OGG output formats
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unicodedata
from typing import Literal

WORKSPACE = Path(__file__).resolve().parent.parent
TTS_ROOT = Path(os.environ.get("TTS_ROOT", str(WORKSPACE))).resolve()
GSV_DIR = Path(os.environ.get("GSV_DIR", str(TTS_ROOT / "GPT-SoVITS"))).resolve()

os.environ["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{os.environ.get('PATH', '')}"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import soundfile as sf  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import Response  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
import uvicorn  # noqa: E402

EPOCH_RE = re.compile(r"[_-]e(\d+)")
SLUG_RE = re.compile(r"^(\d{4})_(.+)$")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def find_bin(name: str) -> str:
    for cand in (f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}", shutil.which(name) or ""):
        if cand and Path(cand).exists():
            return cand
    raise RuntimeError(f"{name} not found in PATH")


@dataclass
class CharacterModel:
    key: str
    slug: str
    display_name: str
    unit_id: str | None
    gpt_ckpt: Path
    sovits_pth: Path
    references: dict[str, dict]  # emotion -> {wav_path, prompt_text, prompt_lang}


class ModelRegistry:
    """Scans one or more model roots and indexes every character with NFC/NFD safety."""

    def __init__(self, roots: list[Path]) -> None:
        self.roots = [r.resolve() for r in roots]
        self.models: dict[str, CharacterModel] = {}
        self.lookup: dict[str, str] = {}
        self.reload()

    @staticmethod
    def _rank_weight(p: Path) -> tuple[int, float]:
        m = EPOCH_RE.search(p.stem)
        return (int(m.group(1)) if m else 0, p.stat().st_mtime)

    @staticmethod
    def _extract_prefix(filename: str, suffix: str) -> str:
        stem = nfc(filename[: -len(suffix)])
        # Strip trailing _e8_s144 or -e12
        stem = re.sub(r"(?:_e\d+_s\d+|-e\d+)$", "", stem)
        return stem

    @staticmethod
    def _load_refs_for_slug(ref_root: Path, slug: str, legacy_pool: dict | None) -> dict[str, dict]:
        # 1. Colab per-character folder: reference_pool/<slug>/manifest.json (NFC/NFD safe)
        if ref_root.exists():
            slug_nfc = nfc(slug)
            for child in ref_root.iterdir():
                if child.is_dir() and nfc(child.name) == slug_nfc:
                    man = child / "manifest.json"
                    if man.exists():
                        raw = json.loads(man.read_text(encoding="utf-8"))
                        fixed = {}
                        for emo, info in raw.items():
                            wav_p = Path(info["wav_path"])
                            if not wav_p.exists():
                                # Fallback to filename inside local ref folder (handles Drive -> Mac path moves!)
                                local_cand = child / wav_p.name
                                if not local_cand.exists():
                                    # NFC/NFD safe search inside child dir
                                    target_n = nfc(wav_p.name)
                                    for f in child.iterdir():
                                        if nfc(f.name) == target_n:
                                            local_cand = f
                                            break
                                wav_p = local_cand
                            if wav_p.exists():
                                fixed[emo] = {**info, "wav_path": str(wav_p.resolve())}
                        if fixed:
                            return fixed
        # 2. Legacy flat manifest: output/tts/reference_pool/manifest.json
        if legacy_pool and slug in legacy_pool:
            fixed = {}
            for emo, info in legacy_pool[slug].items():
                wav_p = Path(info["wav_path"])
                if wav_p.exists():
                    fixed[emo] = info
            if fixed:
                return fixed
        return {}

    def reload(self) -> int:
        models: dict[str, CharacterModel] = {}
        lookup: dict[str, str] = {}

        for root in self.roots:
            if not root.exists():
                continue
            gpt_dir = root / "weights" / "GPT_weights_v2"
            sovits_dir = root / "weights" / "SoVITS_weights_v2"
            ref_root = root / "reference_pool"
            if not (gpt_dir.exists() and sovits_dir.exists()):
                continue

            legacy_pool = None
            legacy_man = ref_root / "manifest.json"
            if legacy_man.exists():
                try:
                    legacy_pool = json.loads(legacy_man.read_text(encoding="utf-8"))
                except Exception:
                    legacy_pool = None

            gpts: dict[str, list[Path]] = {}
            for p in gpt_dir.glob("*.ckpt"):
                if p.is_file():
                    gpts.setdefault(self._extract_prefix(p.name, ".ckpt"), []).append(p)

            sovits: dict[str, list[Path]] = {}
            for p in sovits_dir.glob("*.pth"):
                if p.is_file():
                    sovits.setdefault(self._extract_prefix(p.name, ".pth"), []).append(p)

            for slug in sorted(set(gpts.keys()) & set(sovits.keys())):
                best_gpt = sorted(gpts[slug], key=self._rank_weight)[-1]
                best_s2 = sorted(sovits[slug], key=self._rank_weight)[-1]
                refs = self._load_refs_for_slug(ref_root, slug, legacy_pool)
                if not refs:
                    continue
                m = SLUG_RE.fullmatch(slug)
                unit_id = m.group(1) if m else None
                display_name = m.group(2) if m else slug
                model = CharacterModel(
                    key=slug,
                    slug=slug,
                    display_name=display_name,
                    unit_id=unit_id,
                    gpt_ckpt=best_gpt.resolve(),
                    sovits_pth=best_s2.resolve(),
                    references=refs,
                )
                models[slug] = model
                for alias in (slug, slug.lower(), display_name, display_name.lower()):
                    lookup[nfc(alias)] = slug
                if unit_id:
                    lookup[unit_id] = slug

        # Convenience aliases for Monika, Ninon & Yuuki (骑士君/佑树) if present
        for en, jp in (("monika", "モニカ"), ("ninon", "ニノン"), ("yuuki", "ユウキ")):
            if en not in lookup and jp in lookup:
                lookup[en] = lookup[jp]
            if jp not in lookup and en in lookup:
                lookup[jp] = lookup[en]
        if "ユウキ" in lookup:
            for extra in ("yuuki", "knight", "kishikun", "骑士君", "佑树", "佑樹", "主角", "主人公"):
                lookup[nfc(extra)] = lookup["ユウキ"]

        self.models = models
        self.lookup = lookup
        return len(models)

    def resolve(self, query: str) -> CharacterModel | None:
        q = nfc(query.strip())
        slug = self.lookup.get(q) or self.lookup.get(q.lower())
        if slug:
            return self.models.get(slug)
        return None


class TTSEngine:
    """Thread-safe lazy GPT-SoVITS v2 inference engine with automatic character hot-swapping."""

    def __init__(self, registry: ModelRegistry, device: str | None = None) -> None:
        self.registry = registry
        self.device_override = device
        self.device = device or "auto"
        self._lock = threading.Lock()
        self._pipeline = None
        self._loaded_slug: str | None = None
        self._ffmpeg = find_bin("ffmpeg")

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        import torch

        if self.device_override:
            dev = self.device_override
        elif torch.cuda.is_available():
            dev = "cuda"
        elif torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
        self.device = dev

        os.chdir(GSV_DIR)
        sys.path.insert(0, str(GSV_DIR))
        sys.path.insert(0, str(GSV_DIR / "GPT_SoVITS"))
        sys.path.insert(0, str(GSV_DIR / "GPT_SoVITS" / "eres2net"))
        from TTS_infer_pack.TTS import TTS, TTS_Config

        cfg = {
            "custom": {
                "device": dev,
                "is_half": dev == "cuda",
                "version": "v2",
                "t2s_weights_path": str(
                    GSV_DIR / "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
                ),
                "vits_weights_path": str(
                    GSV_DIR / "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth"
                ),
                "cnhuhbert_base_path": str(GSV_DIR / "GPT_SoVITS/pretrained_models/chinese-hubert-base"),
                "bert_base_path": str(GSV_DIR / "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"),
            }
        }
        self._pipeline = TTS(TTS_Config(cfg))
        return self._pipeline

    def synthesize(
        self,
        *,
        character: str,
        text: str,
        text_lang: str = "ja",
        emotion: str = "normal",
        speed: float = 1.0,
        fmt: Literal["wav", "mp3", "ogg"] = "wav",
        seed: int = 42,
        temperature: float = 0.9,
        top_k: int = 15,
        top_p: float = 1.0,
    ) -> tuple[bytes, str, float, str, str]:
        model = self.registry.resolve(character)
        if not model:
            raise KeyError(f"Unknown character '{character}'. Call GET /characters to see available models.")

        # Pick requested emotion, or fall back to normal / first available
        used_emotion = emotion if emotion in model.references else (
            "normal" if "normal" in model.references else next(iter(model.references))
        )
        ref = model.references[used_emotion]

        with self._lock:
            pipeline = self._ensure_pipeline()
            if self._loaded_slug != model.slug:
                pipeline.init_t2s_weights(str(model.gpt_ckpt))
                pipeline.init_vits_weights(str(model.sovits_pth))
                self._loaded_slug = model.slug

            req = {
                "text": text.strip(),
                "text_lang": text_lang.lower(),
                "ref_audio_path": ref["wav_path"],
                "prompt_text": ref["prompt_text"],
                "prompt_lang": ref.get("prompt_lang", "ja").lower(),
                "top_k": top_k,
                "top_p": top_p,
                "temperature": temperature,
                "text_split_method": "cut0",
                "batch_size": 1,
                "speed_factor": 1.0,  # Always 1.0 internally to avoid multi-sentence truncation
                "fragment_interval": 0.2,
                "seed": seed,
                "parallel_infer": False,
                "repetition_penalty": 1.35,
                "return_fragment": False,
            }
            sr, audio = next(pipeline.run(req))

        # Fast path: 1.0x WAV directly in memory
        if fmt == "wav" and abs(speed - 1.0) <= 0.01:
            buf = io.BytesIO()
            sf.write(buf, audio, sr, format="WAV")
            dur = round(len(audio) / float(sr), 2)
            return buf.getvalue(), "audio/wav", dur, model.slug, used_emotion

        # Post-process with ffmpeg for atempo speed adjustment and/or mp3/ogg transcoding
        with tempfile.TemporaryDirectory(prefix="prcn_tts_") as td:
            raw_wav = Path(td) / "raw.wav"
            out_file = Path(td) / f"out.{fmt}"
            sf.write(str(raw_wav), audio, sr)
            cmd = [self._ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw_wav)]
            if abs(speed - 1.0) > 0.01:
                clamped = max(0.5, min(2.0, speed))
                cmd += ["-af", f"atempo={clamped:.3f}"]
            if fmt == "mp3":
                cmd += ["-c:a", "libmp3lame", "-b:a", "192k"]
                mime = "audio/mpeg"
            elif fmt == "ogg":
                cmd += ["-c:a", "libopus", "-b:a", "96k"]
                mime = "audio/ogg"
            else:
                mime = "audio/wav"
            cmd.append(str(out_file))
            subprocess.run(cmd, check=True)
            data = out_file.read_bytes()
            dur = round((len(audio) / float(sr)) / max(0.5, min(2.0, speed)), 2)
            return data, mime, dur, model.slug, used_emotion


class TTSRequest(BaseModel):
    character: str = Field(..., description="Character slug ('1053_モニカ'), name ('モニカ'), unit ID ('1053'), or alias ('monika')")
    text: str = Field(..., min_length=1, max_length=600, description="Text to synthesize")
    text_lang: Literal["ja", "zh", "en", "all_ja", "all_zh"] = Field(default="ja")
    emotion: str = Field(default="normal", description="Emotion key in reference_pool (e.g. normal, joy, anger, sad, surprised)")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    format: Literal["wav", "mp3", "ogg"] = Field(default="wav")
    seed: int = Field(default=42)
    temperature: float = Field(default=0.9, ge=0.1, le=1.5)


def create_app(models_dirs: list[Path], device: str | None = None) -> FastAPI:
    registry = ModelRegistry(models_dirs)
    engine = TTSEngine(registry, device=device)

    app = FastAPI(title="Princess Connect! GPT-SoVITS Local TTS API", version="1.0.0")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "device": engine.device,
            "loaded_character": engine._loaded_slug,
            "available_characters": len(registry.models),
            "models_dirs": [str(r) for r in registry.roots],
        }

    @app.get("/characters")
    def list_characters():
        return {
            "count": len(registry.models),
            "characters": [
                {
                    "slug": m.slug,
                    "name": m.display_name,
                    "unit_id": m.unit_id,
                    "emotions": sorted(m.references.keys()),
                }
                for m in registry.models.values()
            ],
        }

    @app.post("/reload")
    def reload_models():
        count = registry.reload()
        return {"status": "reloaded", "available_characters": count}

    @app.post("/tts")
    def synthesize_tts(req: TTSRequest):
        try:
            data, mime, dur, slug, emo = engine.synthesize(
                character=req.character,
                text=req.text,
                text_lang=req.text_lang,
                emotion=req.emotion,
                speed=req.speed,
                fmt=req.format,
                seed=req.seed,
                temperature=req.temperature,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"TTS synthesis failed: {exc}") from exc

        return Response(
            content=data,
            media_type=mime,
            headers={
                "X-Character": slug.encode("utf-8").decode("latin-1", errors="ignore"),
                "X-Emotion": emo,
                "X-Duration-Sec": str(dur),
            },
        )

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9880)
    parser.add_argument(
        "--models-dir",
        type=Path,
        action="append",
        help="Model root containing weights/ and reference_pool/ (can be passed multiple times). "
             "Defaults to output/tts/prcn_gsv_all and output/tts.",
    )
    parser.add_argument(
        "--gsv-dir",
        type=Path,
        default=None,
        help="Path to local GPT-SoVITS repository directory (or set GSV_DIR env var).",
    )
    parser.add_argument("--device", default=None, choices=["mps", "cuda", "cpu"])
    args = parser.parse_args()

    global GSV_DIR
    if args.gsv_dir:
        GSV_DIR = args.gsv_dir.resolve()

    roots = args.models_dir or [TTS_ROOT]
    app = create_app(roots, device=args.device)
    print(f"Starting Princess Connect! TTS API on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
