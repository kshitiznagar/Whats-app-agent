"""Audio transcription and speech synthesis tool (Phase 5 — Multimodal intelligence)."""
from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Optional

from config import AUDIO_OUT_DIR


def inspect_wav_metadata(audio_path: Path) -> Optional[dict]:
    """Read duration and channel metadata from a WAV file if applicable."""
    if audio_path.suffix.lower() != ".wav":
        return None
    with wave.open(str(audio_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        channels = wf.getnchannels()
        duration = round(frames / float(rate), 2) if rate else 0.0
    return {
        "channels": channels,
        "sample_rate": rate,
        "duration_seconds": duration,
    }


def transcribe_audio(audio_path: str, model_name: str = "") -> str:
    """Transcribe a voice note using Transformers Whisper if configured, or inspect metadata."""
    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if model_name:
        try:
            from transformers import pipeline

            asr = pipeline("automatic-speech-recognition", model=model_name)
            result = asr(str(path))
            text = (result.get("text") or "").strip() if isinstance(result, dict) else ""
            if text:
                return text
        except Exception as exc:  # pragma: no cover - depends on optional model/ffmpeg
            wav_info = inspect_wav_metadata(path)
            extra = f" ({wav_info['duration_seconds']}s WAV)" if wav_info else ""
            return f"[Audio '{path.name}'{extra}; ASR error: {exc}]"

    wav_info = inspect_wav_metadata(path)
    if wav_info:
        return (
            f"[Voice note '{path.name}', {wav_info['duration_seconds']}s, "
            f"{wav_info['sample_rate']}Hz. Set WHATSAPP_AGENT_WHISPER_MODEL=openai/whisper-tiny "
            f"to enable speech-to-text.]"
        )
    return (
        f"[Audio file '{path.name}', {path.stat().st_size} bytes. "
        "Set WHATSAPP_AGENT_WHISPER_MODEL=openai/whisper-tiny to enable speech-to-text.]"
    )


def synthesize_audio(
    text: str,
    output_path: Optional[str | Path] = None,
    voice: str = "Samantha",
) -> Path:
    """Generate spoken audio from text using macOS `say` (converted to WAV if requested)."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Cannot synthesize empty text.")

    say_bin = shutil.which("say")
    if not say_bin:
        raise RuntimeError("macOS 'say' TTS binary is not available on this system.")

    AUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = Path(output_path) if output_path else AUDIO_OUT_DIR / "reply.wav"
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.suffix.lower() == ".aiff":
        subprocess.run(
            [say_bin, "-v", voice, "-o", str(target), cleaned],
            check=True,
        )
        return target

    aiff_tmp = target.with_suffix(".aiff")
    subprocess.run(
        [say_bin, "-v", voice, "-o", str(aiff_tmp), cleaned],
        check=True,
    )
    afconvert_bin = shutil.which("afconvert")
    if afconvert_bin and target.suffix.lower() == ".wav":
        subprocess.run(
            [afconvert_bin, "-f", "WAVE", "-d", "LEI16", str(aiff_tmp), str(target)],
            check=True,
        )
        aiff_tmp.unlink(missing_ok=True)
        return target
    return aiff_tmp
