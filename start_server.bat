@echo off
echo ======================================================
echo  STARTING DRUG DISCOVERY SERVER
echo ======================================================
echo.

:: 1. Force fix for Intel OpenMP crash
set KMP_DUPLICATE_LIB_OK=TRUE

:: 2. Run the application
python app.py

:: 3. If crash happens, keep window open so you can read error
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo ======================================================
    echo  ERROR: Server stopped unexpectedly!
    echo  Please read the error message above.
    echo ======================================================
    pause
)