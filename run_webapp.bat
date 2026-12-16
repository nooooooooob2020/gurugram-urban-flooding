@echo off
echo ========================================================
echo GURUGRAM FLOOD ENGINE: 5-TIER HYDRODYNAMIC ^& AI SUITE
echo ========================================================
echo.
echo 1. Launching interactive web application in your default browser...
echo    URL: http://localhost:8000/map.html
echo.
echo 2. Starting local HTTP server on port 8000...
echo    Press Ctrl+C at any time in this window to stop the server.
echo ========================================================
start "" "http://localhost:8000/map.html"
python -m http.server 8000 --directory "%~dp0webapp"
pause
