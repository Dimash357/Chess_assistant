@echo off
chcp 65001 >nul
rem Запуск автотестов. Тесты с маркером engine пропускаются, если Stockfish не найден.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Сначала запустите run.bat, чтобы создать окружение.
    exit /b 1
)
".venv\Scripts\python.exe" -m pytest tests %*
