"""API-ключи в диспетчере учётных данных Windows (Credential Manager).

Ключ шифруется системой для текущего пользователя и не попадает в ``settings.json``.
Для каждого провайдера LLM — отдельная запись «ChessVisionAI/<провайдер>»; её видно в
«Панель управления → Диспетчер учётных данных → Учётные данные Windows → Общие».

На других системах хранилища нет: ключ можно задать переменной окружения.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)

SERVICE = "ChessVisionAI"
ENV_VARS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}

_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2  # хранится на этом компьютере, не синхронизируется по домену
_ERROR_NOT_FOUND = 1168
_MAX_BLOB = 2560


class SecretStoreError(RuntimeError):
    """Хранилище недоступно или отказало. Текст ошибки никогда не содержит ключ."""


class SecretStore(Protocol):
    def get(self, name: str) -> str: ...

    def set(self, name: str, value: str) -> None: ...

    def delete(self, name: str) -> None: ...


class _CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


class WindowsCredentialStore:
    def __init__(self, service: str = SERVICE) -> None:
        self.service = service
        api = ctypes.WinDLL("advapi32", use_last_error=True)
        pcred = ctypes.POINTER(_CREDENTIALW)
        self._write, self._read, self._delete, self._free = api.CredWriteW, api.CredReadW, api.CredDeleteW, api.CredFree
        self._write.argtypes, self._write.restype = [pcred, wintypes.DWORD], wintypes.BOOL
        self._read.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(pcred)]
        self._read.restype = wintypes.BOOL
        self._delete.argtypes, self._delete.restype = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD], wintypes.BOOL
        self._free.argtypes, self._free.restype = [ctypes.c_void_p], None

    def _target(self, name: str) -> str:
        return f"{self.service}/{name}"

    def get(self, name: str) -> str:
        out = ctypes.POINTER(_CREDENTIALW)()
        if not self._read(self._target(name), _CRED_TYPE_GENERIC, 0, ctypes.byref(out)):
            code = ctypes.get_last_error()
            if code == _ERROR_NOT_FOUND:
                return ""
            raise SecretStoreError(f"диспетчер учётных данных: ошибка чтения {code}")
        try:
            cred = out.contents
            return ctypes.string_at(cred.CredentialBlob, cred.CredentialBlobSize).decode("utf-16-le")
        except UnicodeDecodeError as exc:
            raise SecretStoreError("запись в диспетчере учётных данных повреждена") from exc
        finally:
            self._free(out)

    def set(self, name: str, value: str) -> None:
        if not value:
            self.delete(name)
            return
        blob = value.encode("utf-16-le")
        if len(blob) > _MAX_BLOB:
            raise SecretStoreError("ключ слишком длинный для диспетчера учётных данных")
        buf = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
        cred = _CREDENTIALW(
            Type=_CRED_TYPE_GENERIC,
            TargetName=self._target(name),
            Comment="API-ключ AI-тренера ChessVision AI",
            CredentialBlobSize=len(blob),
            CredentialBlob=ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)),
            Persist=_CRED_PERSIST_LOCAL_MACHINE,
            UserName=name,
        )
        if not self._write(ctypes.byref(cred), 0):
            raise SecretStoreError(f"диспетчер учётных данных: ошибка записи {ctypes.get_last_error()}")

    def delete(self, name: str) -> None:
        if not self._delete(self._target(name), _CRED_TYPE_GENERIC, 0):
            code = ctypes.get_last_error()
            if code != _ERROR_NOT_FOUND:
                raise SecretStoreError(f"диспетчер учётных данных: ошибка удаления {code}")


class MemoryStore:
    """Хранилище в памяти: для тестов и систем без Credential Manager (ключ живёт до выхода)."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    def get(self, name: str) -> str:
        return self._data.get(name, "")

    def set(self, name: str, value: str) -> None:
        if value:
            self._data[name] = value
        else:
            self._data.pop(name, None)

    def delete(self, name: str) -> None:
        self._data.pop(name, None)


_store: SecretStore | None = None


def default_store() -> SecretStore:
    global _store
    if _store is None:
        _store = WindowsCredentialStore(service_name()) if sys.platform == "win32" else MemoryStore()
    return _store


def service_name() -> str:
    """У копии с отдельной папкой данных (CHESSVISION_HOME) свои записи: ключи основной она не трогает."""
    home = os.environ.get("CHESSVISION_HOME")
    if not home:
        return SERVICE
    return f"{SERVICE}-{hashlib.sha256(str(Path(home).resolve()).lower().encode()).hexdigest()[:8]}"


def use_store(store: SecretStore | None) -> None:
    """Подменяет хранилище (тесты); None — снова выбрать автоматически."""
    global _store
    _store = store


def api_key(provider: str) -> str:
    """Сохранённый ключ провайдера или пустая строка. Сбой хранилища не мешает запуску приложения."""
    if provider not in ENV_VARS:
        return ""
    try:
        return default_store().get(provider)
    except SecretStoreError as exc:
        log.warning("Ключ %s не прочитан: %s", provider, exc)
        return ""


def persistent(store: SecretStore) -> bool:
    return isinstance(store, WindowsCredentialStore)
