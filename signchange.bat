@echo off
setlocal
cd /d "%~dp0"

set "USE_SQLITE=1"
set "PYTHONUNBUFFERED=1"

set "PY_EXE=%~dp0venv_dl\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=C:\Users\Likhitha\AppData\Local\Programs\Python\Python311\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

if not exist "%~dp0frontend\dist\index.html" (
    echo Building React frontend...
    call npm --prefix "%~dp0frontend" run build
)

if not exist "%~dp0db.sqlite3" (
    echo Initializing SQLite database...
    "%PY_EXE%" "%~dp0manage.py" migrate
    "%PY_EXE%" "%~dp0manage.py" seed_isl_data
)

echo.
echo Starting SignSpeak ISL Website at http://127.0.0.1:8000/
echo Press Ctrl+C in this window to stop the server.
echo.

start "" http://127.0.0.1:8000/
"%PY_EXE%" -u "%~dp0manage.py" runserver 127.0.0.1:8000 --noreload
pause
