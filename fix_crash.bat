@echo off
echo ======================================================
echo  FIXING NUMPY CRASH FOR PYTHON 3.13
echo ======================================================
echo.

:: 1. Uninstall the broken Numpy
echo [1/3] Removing broken libraries...
pip uninstall -y numpy

:: 2. Force install a binary version of Numpy compatible with Python 3.13
:: We use >=2.1.0 because that is the version supporting Python 3.13
echo.
echo [2/3] Installing compatible Numpy binary...
pip install --only-binary=:all: "numpy>=2.1.0"

:: 3. Re-install Flask just in case
echo.
echo [3/3] Verifying web server...
pip install flask flask-cors

echo.
echo ======================================================
echo  FIX COMPLETE.
echo ======================================================
echo Now double-click 'start_server.bat' to run the app.
pause