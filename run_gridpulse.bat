@echo off
setlocal
title GridPulse - Spatiotemporal Outage Forecasting Server
set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
cd /d "%PROJECT_ROOT%"
set "PYTHONPATH=%PROJECT_ROOT%"

if not exist "%PROJECT_ROOT%\frontend\dist\index.html" (
    echo [Setup] Building frontend production bundle...
    pushd "%PROJECT_ROOT%\frontend"
    if not exist "node_modules" call npm install
    call npm run build
    popd
)

set "LAN_IP=<your-local-ip>"
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' -and $_.PrefixOrigin -ne 'WellKnown' } | Select-Object -First 1 -ExpandProperty IPAddress)" 2^>nul`) do set "LAN_IP=%%I"

echo ======================================================================
echo           GridPulse - Live Web Dashboard and API Server
echo ======================================================================
echo.
echo   Local Access:        http://localhost:8000
echo   Same Network (LAN):  http://%LAN_IP%:8000
echo.
echo   (Any phone, tablet, or PC on this Wi-Fi can open the LAN URL above!)
echo.
echo ======================================================================
echo.

start "" cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8000"
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
pause
