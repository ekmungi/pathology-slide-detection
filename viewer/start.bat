@echo off
rem Starts the slide viewer and opens it in your browser. Close this window to stop it.
rem Options pass through to the viewer, for example:  start.bat --port 8010   or   start.bat --device cpu
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
  echo uv is not installed. Install it from https://docs.astral.sh/uv/ and run this file again.
  pause
  exit /b 1
)
echo Starting the slide viewer. A browser tab opens when it is ready.
echo To stop the viewer, close this window.
uv run python -m slideviewer %*
echo.
echo The viewer has stopped. Read the lines above if it stopped by itself.
pause
