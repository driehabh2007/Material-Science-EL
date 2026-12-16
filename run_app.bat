@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Creating the project Python environment...
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3 -m venv venv
    ) else (
        python -m venv venv
    )
    if errorlevel 1 goto setup_error
)

"%PYTHON%" -c "import streamlit,numpy,pandas,sklearn,xgboost,joblib,matplotlib" >nul 2>&1
if errorlevel 1 (
    echo Installing project dependencies. This may take several minutes and requires internet access...
    "%PYTHON%" -m pip install -r requirements.txt
    if errorlevel 1 goto setup_error
)

echo Starting the LPBF dashboard. Keep this window open while using it.
"%PYTHON%" -m streamlit run app\app.py
if errorlevel 1 goto run_error
goto end

:setup_error
echo.
echo Setup failed. Check that Python 3 is installed and that this computer has internet access.
echo You can also follow the Quick start steps in README.md.
pause
exit /b 1

:run_error
echo.
echo The dashboard stopped with an error. Read the message above, then check README.md.
pause
exit /b 1

:end
endlocal
