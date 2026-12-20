"""Настройки приложения и пути к данным."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from . import secret_store

log = logging.getLogger(__name__)


def app_root() -> Path:
    """Папка программы: рядом с .exe в установленной версии, корень проекта — при запуске из исходников."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def app_data_dir() -> Path:
    """Каталог данных пользователя (%APPDATA%\\ChessVisionAI на Windows)."""
    override = os.environ.get("CHESSVISION_HOME")
    if override:
        base = Path(override)
    elif os.name == "nt" and os.environ.get("APPDATA"):
        base = Path(os.environ["APPDATA"]) / "ChessVisionAI"
    else:
        base = Path.home() / ".chessvision"
    base.mkdir(parents=True, exist_ok=True)
    return base


@dataclass
class EngineSettings:
    path: str = ""
    threads: int = max(1, (os.cpu_count() or 2) - 1)
    hash_mb: int = 256
    multipv: int = 3
    preview_depth: int = 12
    preview_time: float = 0.6
    deep_depth: int = 24
    deep_time: float = 8.0
    review_time: float = 0.35
    review_depth: int = 16


@dataclass
class CaptureSettings:
    region: tuple[int, int, int, int] | None = None  # left, top, width, height
    fps: float = 8.0
    region_is_board: bool = False
    stable_frames: int = 2
    monitor: int = 1


@dataclass
class LLMSettings:
    provider: str = "none"  # none | ollama | openai | anthropic
    model: str = ""
    base_url: str = ""
    api_key: str = field(default="", repr=False)  # только в памяти: хранится в Credential Manager, не в файле
    timeout: float = 120.0
    language: str = "ru"


@dataclass
class Settings:
    engine: EngineSettings = field(default_factory=EngineSettings)
    capture: CaptureSettings = field(default_factory=CaptureSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    mode: str = "training"  # training | rated
    show_arrows: bool = True
    player_name: str = "Я"
    auto_review: bool = True

    # ---- сериализация -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        del data["llm"]["api_key"]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Settings":
        s = cls()
        for section_name, section_cls in (
            ("engine", EngineSettings),
            ("capture", CaptureSettings),
            ("llm", LLMSettings),
        ):
            raw = data.get(section_name) or {}
            known = {f.name for f in fields(section_cls)}
            values = {k: v for k, v in raw.items() if k in known}
            if section_name == "capture" and values.get("region") is not None:
                values["region"] = tuple(int(v) for v in values["region"])
            setattr(s, section_name, section_cls(**{**asdict(section_cls()), **values}))
        for key in ("mode", "show_arrows", "player_name", "auto_review"):
            if key in data:
                setattr(s, key, data[key])
        return s

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or settings_path()
        if path.exists():
            try:
                s = cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                log.warning("Не удалось прочитать настройки %s: %s — используются значения по умолчанию", path, exc)
                s = cls()
            if s.llm.api_key:
                s._move_key_out_of_file(path)
            else:
                s.llm.api_key = secret_store.api_key(s.llm.provider)
            return s
        return cls()

    def _move_key_out_of_file(self, path: Path) -> None:
        """Прежние версии хранили ключ в settings.json открытым текстом."""
        key = self.llm.api_key
        provider = self.llm.provider
        if provider not in secret_store.ENV_VARS:
            provider = "anthropic" if key.startswith("sk-ant-") else "openai"
        store = secret_store.default_store()
        if not secret_store.persistent(store):
            store.set(provider, key)
            log.warning("API-ключ лежит в %s открытым текстом: на этой системе защищённого хранилища нет", path)
            return
        try:
            store.set(provider, key)
            if store.get(provider) != key:
                raise secret_store.SecretStoreError("записанный ключ не читается")
            self.save(path)
        except (OSError, secret_store.SecretStoreError) as exc:
            log.warning("Не удалось перенести API-ключ из %s в диспетчер учётных данных: %s", path, exc)
            return
        self.llm.api_key = key if provider == self.llm.provider else ""
        log.info("API-ключ (%s) перенесён из файла настроек в диспетчер учётных данных Windows", provider)

    def save(self, path: Path | None = None) -> None:
        path = path or settings_path()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)


def settings_path() -> Path:
    return app_data_dir() / "settings.json"


def find_stockfish(configured: str = "") -> str | None:
    """Ищет исполняемый файл Stockfish: настройка → env → PATH → типовые места."""
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured))
    env = os.environ.get("STOCKFISH_PATH")
    if env:
        candidates.append(Path(env))
    for name in ("stockfish", "stockfish.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for folder in (app_root() / "engines", app_root() / "stockfish", app_data_dir() / "engines"):
        if folder.is_dir():
            candidates.extend(sorted(folder.glob("**/stockfish*.exe")))
            candidates.extend(sorted(folder.glob("**/stockfish")))
    local = os.environ.get("LOCALAPPDATA")
    if local:
        winget = Path(local) / "Microsoft" / "WinGet"
        candidates.append(winget / "Links" / "stockfish.exe")
        pkgs = winget / "Packages"
        if pkgs.is_dir():
            candidates.extend(sorted(pkgs.glob("Stockfish.Stockfish*/**/stockfish*.exe")))
    for c in candidates:
        try:
            if c.is_file():
                return str(c)
        except OSError:
            continue
    return None
