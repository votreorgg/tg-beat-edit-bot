import asyncio
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class UserEditSession:
    """Данные текущей сессии пользователя для сборки эдита."""

    session_dir: Path
    audio_wav: Optional[Path] = None
    audio_src: Optional[Path] = None
    duration_sec: float = 0.0
    bpm: float = 120.0
    cut_times: list[float] = field(default_factory=list)
    beat_times: list[float] = field(default_factory=list)
    images: list[Path] = field(default_factory=list)
    effect_mode: str = "insane_edit"  # "insane_edit" | "tiktok_punch" | "hard_cuts" | "smooth_flow"
    caption_text: Optional[str] = None
    album_tasks: dict[str, asyncio.Task] = field(default_factory=dict)


class SessionManager:
    """Управляет сессиями пользователей и очисткой временных файлов."""

    def __init__(self, base_work_dir: Path):
        self.base_work_dir = base_work_dir
        self._sessions: dict[int, UserEditSession] = {}

    def get_or_create(self, user_id: int) -> UserEditSession:
        if user_id not in self._sessions:
            s_dir = self.base_work_dir / f"user_{user_id}"
            s_dir.mkdir(parents=True, exist_ok=True)
            self._sessions[user_id] = UserEditSession(session_dir=s_dir)
        return self._sessions[user_id]

    def reset(self, user_id: int) -> UserEditSession:
        if user_id in self._sessions:
            for task in self._sessions[user_id].album_tasks.values():
                if not task.done():
                    task.cancel()
        s_dir = self.base_work_dir / f"user_{user_id}"
        if s_dir.exists():
            shutil.rmtree(s_dir, ignore_errors=True)
        s_dir.mkdir(parents=True, exist_ok=True)
        session = UserEditSession(session_dir=s_dir)
        self._sessions[user_id] = session
        return session
