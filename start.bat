@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist ".env" (
    echo [ERROR] .env file not found. Copy .env.example to .env first.
    pause
    exit /b 1
)

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

echo [1/4] Scanning for Android Wireless Debugging via mDNS...
set "FOUND_ADDR="
for /f "tokens=1,2,3" %%a in ('adb mdns services 2^>nul') do (
    echo %%b | findstr /C:"_adb-tls-connect._tcp" >nul
    if !errorlevel! equ 0 (
        set "FOUND_ADDR=%%c"
    )
)

if defined FOUND_ADDR (
    for /f "tokens=1,2 delims=:" %%i in ("!FOUND_ADDR!") do (
        set "NEW_IP=%%i"
        set "NEW_PORT=%%j"
    )
    echo [OK] Discovered phone at !NEW_IP!:!NEW_PORT!

    powershell -NoProfile -Command ^
        "$c = Get-Content '.env';" ^
        "$c = $c -replace '^PHONE_IP=.*', 'PHONE_IP=!NEW_IP!';" ^
        "$c = $c -replace '^ADB_PORT=.*', 'ADB_PORT=!NEW_PORT!';" ^
        "Set-Content '.env' $c"
) else (
    echo [WARN] No mDNS device found. Falling back to PHONE_IP and ADB_PORT in .env...
    for /f "tokens=1,2 delims==" %%k in ('findstr /B "PHONE_IP= ADB_PORT=" .env') do (
        if "%%k"=="PHONE_IP" set "NEW_IP=%%l"
        if "%%k"=="ADB_PORT" set "NEW_PORT=%%l"
    )
)

echo [2/4] Connecting ADB to %NEW_IP%:%NEW_PORT%...
adb connect %NEW_IP%:%NEW_PORT%

echo [3/4] Opening Duplicate Advisor UI in browser...
start "" http://127.0.0.1:8000

echo [4/4] Starting Card Game Advisor...
python -m src.main
pause
