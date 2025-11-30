@echo off
echo ======================================================
echo  UPGRADING TO STABLE NUMPY (PYTHON 3.13 FIX)
echo ======================================================
echo.

:: 1. Force uninstall the broken version
echo [1/3] Removing broken Numpy...
venv\Scripts\python.exe -m pip uninstall -y numpy

:: 2. Install Numpy 2.1+ (Binaries ONLY)
:: This prevents pip from trying to compile it from source again
echo.
echo [2/3] Installing stable Numpy binaries...
venv\Scripts\python.exe -m pip install --force-reinstall --only-binary=:all: "numpy>=2.1.0"

:: 3. Verify
echo.
echo [3/3] Verification...
venv\Scripts\python.exe -c "import numpy; print(f'SUCCESS: Numpy {numpy.__version__} is working!')"

echo.
echo ======================================================
echo  FIX COMPLETE. TRY RUNNING APP.PY NOW.
echo ======================================================
pause