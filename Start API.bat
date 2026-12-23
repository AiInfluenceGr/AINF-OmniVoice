@echo off
rem OmniVoice REST API - double-click to start, then open http://127.0.0.1:8002/docs
rem Shares the model, voices/ and outputs/ with Start OmniVoice.bat (same ENGINE).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The Python environment is missing. Run "Setup OmniVoice.bat" first.
  pause
  exit /b 1
)
if not defined OMNIVOICE_API_KEY set "OMNIVOICE_API_KEY=ainf-local"
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" -m api.server %*
pause
