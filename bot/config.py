from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Настройки бота и параметров рендера."""

    bot_token: str
    work_dir: Path = Path("temp_work")
    target_width: int = 1080
    target_height: int = 1920
    fps: int = 30
    max_duration_sec: float = 25.0
    max_images_per_edit: int = 30

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
settings.work_dir.mkdir(parents=True, exist_ok=True)
