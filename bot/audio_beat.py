import asyncio
import json
from pathlib import Path
import librosa
import numpy as np


async def run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    """Асинхронно запускает внешнюю CLI-утилиту (ffmpeg / ffprobe)."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    return proc.returncode, stdout.decode(errors="ignore"), stderr.decode(errors="ignore")


async def get_media_duration(file_path: Path) -> float:
    """Возвращает длительность медиафайла в секундах через ffprobe."""
    code, out, _ = await run_cmd([
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(file_path),
    ])
    if code != 0 or not out.strip():
        return 12.0
    data = json.loads(out)
    return float(data.get("format", {}).get("duration", 12.0))


async def extract_audio_from_video(video_path: Path, out_wav: Path, out_audio_copy: Path) -> None:
    """Извлекает моно-WAV для анализа ритма и AAC-копию звука для финального видео."""
    code, _, err = await run_cmd([
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "22050",
        str(out_wav),
    ])
    if code != 0:
        raise RuntimeError(f"Не удалось извлечь WAV из видео: {err}")

    code2, _, err2 = await run_cmd([
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-c:a", "aac",
        "-b:a", "192k",
        str(out_audio_copy),
    ])
    if code2 != 0:
        raise RuntimeError(f"Не удалось сохранить аудиодорожку: {err2}")


def analyze_beats_and_cuts(
    wav_path: Path,
    max_duration: float = 25.0,
    mode: str = "insane_edit",
) -> tuple[float, list[float], list[float]]:
    """Находит BPM, метки битов и точки склейки кадров под ритм."""
    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    total_dur = min(float(librosa.get_duration(y=y, sr=sr)), max_duration)
    if total_dur <= 1.0:
        total_dur = 8.0

    y_slice = y[: int(total_dur * sr)]

    tempo, beat_frames = librosa.beat.beat_track(y=y_slice, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0]) if tempo is not None else 120.0
    if bpm <= 40 or bpm > 240:
        bpm = 120.0

    beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()
    beat_times = [round(float(t), 3) for t in beat_times if 0.0 < t < total_dur - 0.15]

    onset_env = librosa.onset.onset_strength(y=y_slice, sr=sr)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        backtrack=False,
    )
    onset_times = [
        round(float(t), 3)
        for t in librosa.frames_to_time(onset_frames, sr=sr)
        if 0.15 < t < total_dur - 0.15
    ]

    min_gap = {
        "insane_edit": 0.25,
        "hard_cuts": 0.25,
        "tiktok_punch": 0.35,
        "smooth_flow": 0.65,
    }.get(mode, 0.30)

    candidates = sorted(beat_times if mode == "smooth_flow" else (beat_times + onset_times))
    cuts: list[float] = [0.0]
    for t in candidates:
        if t - cuts[-1] >= min_gap and total_dur - t >= 0.22:
            cuts.append(t)

    if len(cuts) < 4:
        step = max(0.5, total_dur / 8.0)
        cuts = [round(i * step, 3) for i in range(int(total_dur / step))]
        if not cuts or cuts[0] != 0.0:
            cuts.insert(0, 0.0)

    cuts.append(round(total_dur, 3))
    return round(bpm, 1), cuts, beat_times
