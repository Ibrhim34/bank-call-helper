@echo off
cd /d "%~dp0"
if exist .venv\ready.txt goto run
echo First run: installing, this takes a few minutes...
py -3.12 -m venv .venv || goto fail
.venv\Scripts\python -m pip install -r requirements.txt || goto fail
echo ok> .venv\ready.txt
:run
.venv\Scripts\python -m streamlit run app.py --server.showEmailPrompt=false
pause
exit /b
:fail
echo Setup failed. Check that Python 3.12 is installed and you are online.
pause
