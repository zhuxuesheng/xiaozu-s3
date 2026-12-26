@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set "PY=C:\Users\boe\.espressif\python_env\idf5.5_py3.11_env\Scripts\python.exe"
"%PY%" xiangqi_server.py %*
echo.
pause
