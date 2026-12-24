@echo off
setlocal
if exist "%~dp0python\python.exe" (
    "%~dp0python\python.exe" -u "%~dp0selftest.py" %*
) else (
    python -u "%~dp0selftest.py" %*
)
pause
