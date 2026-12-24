@echo off
setlocal
cd /d "%~dp0"
set "VENV=%LOCALAPPDATA%\PhishingEmailDetectionModel\venv-312"
set "VPY=%VENV%\Scripts\python.exe"

where py >nul 2>&1
if errorlevel 1 goto no_python
py -3.12 -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
if errorlevel 1 goto no_python

if not exist "%VPY%" (
  echo Creating isolated Python 3.12 environment...
  py -3.12 -m venv "%VENV%"
  if errorlevel 1 goto failed
)
"%VPY%" -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
if errorlevel 1 goto failed

echo Installing required packages from binary wheels...
"%VPY%" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto failed

echo Starting the Phishing Email Detection Model...
"%VPY%" -m streamlit run app.py --server.address 127.0.0.1
if errorlevel 1 goto failed
exit /b 0

:no_python
echo Python 3.12 is required for this Windows launcher.
echo Open Command Prompt and run: py install 3.12
echo If that command is unavailable, install Python 3.12 from python.org.
echo Your existing Python version does not need to be uninstalled.
pause
exit /b 1

:failed
echo Setup did not finish. Check the error above and send a screenshot.
pause
exit /b 1
