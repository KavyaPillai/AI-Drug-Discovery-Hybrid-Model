@echo off
echo ======================================================
echo  INSTALLING MISSING WEB DEPENDENCIES
echo ======================================================
echo.

echo [1/2] Installing Flask and CORS support...
pip install flask==3.0.0 flask-cors==4.0.0

echo.
echo [2/2] Installing Scientific Libraries (RDKit)...
:: Removing version constraint to allow finding the latest compatible version
pip install rdkit-pypi

echo.
echo ======================================================
echo  INSTALLATION COMPLETE
echo ======================================================
pause