@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Start-DeepShield.ps1" -EnableOpenAI
pause
