@echo off
REM Reproduce every number, model and figure (Windows). Run from the project folder with the venv active.
cd /d "%~dp0src"
python prep.py || goto :err
python evaluate.py || goto :err
python screening.py || goto :err
python sensitivity.py || goto :err
python build_artifacts.py || goto :err
cd /d "%~dp0"
echo Done. Start the dashboard with:  streamlit run app/app.py
goto :eof
:err
echo Something failed - see the message above.
