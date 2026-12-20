@echo off
chcp 65001 >nul
rem Запуск ChessVision AI. При первом запуске создаёт окружение .venv и ставит зависимости.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ChessVision] Создаю виртуальное окружение .venv ...
    py -3.12 -m venv .venv || (
        echo Не найден Python 3.12. Установите его: winget install Python.Python.3.12
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (
        echo Ошибка установки зависимостей.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -m chessvision %*
if errorlevel 1 pause
