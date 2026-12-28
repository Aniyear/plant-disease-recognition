@echo off
rem Starts the web app and opens it in the browser. Close this window to stop it.
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -m app.app
pause
