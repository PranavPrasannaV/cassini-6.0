@echo off
setlocal
if exist "%~dp0python\python.exe" (
    "%~dp0python\python.exe" -u "%~dp0cassini.py" %*
) else (
    python -u "%~dp0cassini.py" %*
)
