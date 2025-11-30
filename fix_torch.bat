@echo off
echo ========================================================
echo  CLEANING AND REINSTALLING PYTORCH (PYTHON 3.13 FIX)
echo ========================================================
echo.

:: 0. CRITICAL FIX: Prevent Intel OpenMP DLL Conflict crashes
set KMP_DUPLICATE_LIB_OK=TRUE
setx KMP_DUPLICATE_LIB_OK TRUE

:: 1. Uninstall EVERYTHING to ensure no conflicts
echo [1/4] Uninstalling conflicting packages...
pip uninstall -y torch torchvision torchaudio torch-geometric torch-scatter torch-sparse torch-cluster numpy

:: 2. Install Numpy
echo.
echo [2/4] Installing clean Numpy...
pip install numpy

:: 3. Install Latest Supported PyTorch for Python 3.13
:: Removed version pinning (==2.2.0) to allow pip to find the 3.13 compatible version
echo.
echo [3/4] Installing PyTorch (CPU)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

:: 4. Install Graph dependencies
echo.
echo [4/4] Installing PyTorch Geometric...
pip install torch-geometric

echo.
echo ========================================================
echo  VERIFICATION TEST
echo ========================================================
echo Running a quick test to see if Torch imports correctly...
python -c "import torch; print('SUCCESS: Torch ' + torch.__version__ + ' imported!'); x = torch.rand(5, 3); print(x)"

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [FATAL] Torch still crashed.
    echo NOTE: If this fails, consider uninstalling Python 3.13 and installing Python 3.10.
) else (
    echo.
    echo [SUCCESS] Torch is working! You can now run 'python app.py'.
)
echo ========================================================
pause