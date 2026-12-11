@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || (
        echo Install 64-bit Python 3.12 with: winget install Python.Python.3.12 1>&2
        exit /b 1
    )
)

fc /b requirements.txt .venv\.installed >nul 2>&1 || (
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: -r requirements.txt || exit /b 1
    copy /y requirements.txt .venv\.installed >nul
)

".venv\Scripts\python.exe" main.py %*
exit /b %errorlevel%
