@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"

pyinstaller --onefile --noconsole --clean --name "沉金分层工具" gui.py
if errorlevel 1 (
    echo.
    echo Build failed.
    exit /b 1
)

set "EXE_PATH=%CD%\dist\沉金分层工具.exe"
if not exist "%EXE_PATH%" (
    echo Build failed: executable not found at "%EXE_PATH%".
    exit /b 1
)

for %%I in ("%EXE_PATH%") do set "EXE_BYTES=%%~zI"
set /a EXE_MIB=EXE_BYTES / 1048576
echo.
echo EXE: "%EXE_PATH%"
echo Size: %EXE_BYTES% bytes (%EXE_MIB% MiB)
endlocal
