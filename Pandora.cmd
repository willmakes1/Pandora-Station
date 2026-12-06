@echo off
setlocal
set "PANDORA_MANAGER=%~dp0distribution\installer\manage.ps1"
if exist "%~dp0installer\manage.ps1" set "PANDORA_MANAGER=%~dp0installer\manage.ps1"
if not exist "%PANDORA_MANAGER%" if exist "%~dp0..\installer\manage.ps1" set "PANDORA_MANAGER=%~dp0..\installer\manage.ps1"
if not exist "%PANDORA_MANAGER%" (
  echo Extract the complete Pandora ZIP before running this launcher.
  pause
  exit /b 1
)
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%PANDORA_MANAGER%" -EntryRoot "%~dp0." %*
set "PANDORA_RESULT=%ERRORLEVEL%"
if not "%PANDORA_RESULT%"=="0" echo Pandora did not complete this operation. Read the message above.
pause
exit /b %PANDORA_RESULT%
