@echo off
echo ======================================================
echo  INSTALLING DEPENDENCIES INTO VIRTUAL ENVIRONMENT
echo ======================================================
echo.

:: 1. Ensure we use the PYTHON from the VENV
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found in 'venv' folder.
    echo Please create it using: python -m venv venv
    pause
    exit
)

:: 2. Install Flask explicitly into the venv
echo [1/3] Installing Flask web server...
venv\Scripts\python.exe -m pip install flask flask-cors

:: 3. Try RDKit (It will fail on Python 3.13, we ignore the error)
echo.
echo [2/3] Attempting RDKit installation...
venv\Scripts\python.exe -m pip install rdkit-pypi || echo [WARNING] RDKit installation failed (Expected on Python 3.13). App will run in Simulation Mode.

:: 4. Install PyTorch CPU
echo.
echo [3/3] Ensuring PyTorch is ready...
venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
venv\Scripts\python.exe -m pip install torch-geometric

echo.
echo ======================================================
echo  DONE. LAUNCHING APP...
echo ======================================================
venv\Scripts\python.exe app.py
pause