@echo off
rem Cassini 6 self-test: checks that the engine starts, finds the GPU and plays.
cd /d "%~dp0"
"%~dp0python\python.exe" -u "%~dp0selftest.py" %*
pause
