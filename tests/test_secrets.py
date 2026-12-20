"""API-ключи: диспетчер учётных данных Windows, перенос из старого файла настроек, страница настроек."""

import json
import logging
import sys
import uuid

import pytest

from chessvision import secret_store
from chessvision.config import LLMSettings, Settings
from chessvision.llm.providers import make_provider
from chessvision.secret_store import MemoryStore, SecretStoreError, WindowsCredentialStore

KEY = "test-key-0123456789"
windows = pytest.mark.skipif(sys.platform != "win32", reason="диспетчер учётных данных есть только в Windows")


@pytest.fixture
def credentials():
    """Настоящий Credential Manager, но с отдельным именем службы; записи удаляются."""
    store = WindowsCredentialStore(f"ChessVisionAI-test-{uuid.uuid4().hex[:8]}")
    secret_store.use_store(store)
    yield store
    for name in secret_store.ENV_VARS:
        store.delete(name)


@windows
def test_credential_manager_roundtrip(credentials):
    assert credentials.get("openai") == ""
    credentials.set("openai", KEY)
    credentials.set("anthropic", "другой ключ")
    assert WindowsCredentialStore(credentials.service).get("openai") == KEY  # не кеш объекта
    assert credentials.get("anthropic") == "другой ключ"
    credentials.set("openai", "новый")
    assert credentials.get("openai") == "новый"
    credentials.delete("openai")
    credentials.delete("openai")  # повторное удаление — не ошибка
    assert credentials.get("openai") == "" and credentials.get("anthropic")


@windows
def test_too_long_key_is_reported_without_the_key(credentials):
    with pytest.raises(SecretStoreError) as err:
        credentials.set("openai", "x" * 3000)
    assert "xxx" not in str(err.value)


def test_key_never_gets_into_settings_file(tmp_path):
    s = Settings()
    s.llm = LLMSettings(provider="openai", api_key=KEY)
    s.save(tmp_path / "s.json")
    text = (tmp_path / "s.json").read_text(encoding="utf-8")
    assert KEY not in text and "api_key" not in text
    assert KEY not in repr(s)


@windows
@pytest.mark.parametrize("provider, key, where", [("openai", KEY, "openai"), ("none", "sk-ant-x", "anthropic"), ("ollama", KEY, "openai")])
def test_old_plain_text_key_is_moved(tmp_path, credentials, caplog, provider, key, where):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"llm": {"provider": provider, "api_key": key, "model": "m"}}), encoding="utf-8")
    with caplog.at_level(logging.DEBUG):
        s = Settings.load(path)
    assert credentials.get(where) == key
    assert key not in path.read_text(encoding="utf-8") and key not in caplog.text
    assert s.llm.model == "m"
    assert s.llm.api_key == (key if provider == where else "")
    assert Settings.load(path).llm.api_key == s.llm.api_key


def test_failed_move_keeps_the_key_in_the_file(tmp_path, monkeypatch, caplog):
    class Broken(MemoryStore):
        def set(self, name, value):
            raise SecretStoreError("отказ")

    secret_store.use_store(Broken())
    monkeypatch.setattr(secret_store, "persistent", lambda _store: True)
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"llm": {"provider": "openai", "api_key": KEY}}), encoding="utf-8")
    assert Settings.load(path).llm.api_key == KEY
    assert KEY in path.read_text(encoding="utf-8") and KEY not in caplog.text


def test_unreadable_store_does_not_stop_the_app(tmp_path):
    class Broken(MemoryStore):
        def get(self, name):
            raise SecretStoreError("отказ")

    secret_store.use_store(Broken())
    s = Settings()
    s.llm.provider = "openai"
    s.save(tmp_path / "s.json")
    assert Settings.load(tmp_path / "s.json").llm.api_key == ""


def test_separate_data_folder_has_its_own_records(monkeypatch, tmp_path):
    monkeypatch.setenv("CHESSVISION_HOME", str(tmp_path))
    own = secret_store.service_name()
    monkeypatch.delenv("CHESSVISION_HOME")
    assert secret_store.service_name() == "ChessVisionAI" != own


def test_environment_key_goes_only_to_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    assert make_provider(LLMSettings(provider="openai")).api_key == KEY
    assert make_provider(LLMSettings(provider="openai", base_url="http://localhost:1234/v1")).api_key == ""
    assert make_provider(LLMSettings(provider="openai", api_key="своё")).api_key == "своё"


def test_settings_page_saves_replaces_and_deletes(qtbot, memory_secrets):
    from chessvision.config import settings_path
    from chessvision.controller import AppController
    from chessvision.ui.pages import SettingsPage

    ctrl = AppController(Settings())
    page = SettingsPage(ctrl)
    qtbot.addWidget(page)
    try:
        assert not page.api_key.isEnabled() and not page.key_delete.isEnabled()
        page.provider.setCurrentIndex(page.provider.findData("openai"))
        assert page.api_key.isEnabled()
        page.api_key.setText(KEY)
        page.save()
        assert memory_secrets.get("openai") == KEY and ctrl.settings.llm.api_key == KEY
        assert KEY not in settings_path().read_text(encoding="utf-8")
        assert page.api_key.text() == "" and "сохранён" in page.api_key.placeholderText()
        page.save()  # пустое поле не стирает ключ
        assert memory_secrets.get("openai") == KEY
        page.provider.setCurrentIndex(page.provider.findData("anthropic"))
        assert "не задан" in page.api_key.placeholderText() and not page.key_delete.isEnabled()
        page.provider.setCurrentIndex(page.provider.findData("openai"))
        page.key_delete.click()
        assert memory_secrets.get("openai") == "" and ctrl.settings.llm.api_key == ""
    finally:
        ctrl.shutdown()
