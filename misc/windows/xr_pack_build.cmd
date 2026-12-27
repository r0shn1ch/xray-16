@echo off
python "%~dp0..\..\.github\scripts\nightly.py" --windows-legacy "%~1" "%~2" --patch "%~3"
exit /b %errorlevel%
