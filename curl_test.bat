@echo off
setlocal enabledelayedexpansion

set "INPUT_FILE=inp.csv"
set "PREFIX=https://"
set "PYTHON_SCRIPT=syn_img_scraper.py"

:: Create folders if they don't exist
if not exist "reachable" mkdir "reachable"
if not exist "unreachable" mkdir "unreachable"

:: Set file paths inside the new folders
set "REACHABLE_FILE=reachable\reachable_%INPUT_FILE%"
set "UNREACHABLE_FILE=unreachable\unreachable_%INPUT_FILE%"

:: Initialize files with headers
echo url,status_code,time_connect > "%REACHABLE_FILE%"
echo url,status_code,time_connect > "%UNREACHABLE_FILE%"

for /f "tokens=*" %%a in (%INPUT_FILE%) do (
    set "url=%%a"
    
    if not "!url!"=="url" if not "!url!"=="" (
        set "full_url=%PREFIX%!url!"
        
        for /f "tokens=1,2 delims=," %%b in ('curl -Lsk -o NUL -w "%%{http_code},%%{time_connect}" --connect-timeout 5 "!full_url!"') do (
            set "status_code=%%b"
            set "time_connect=%%c"
        )

        if not "!status_code!"=="000" (
            echo !full_url!,!status_code!,!time_connect! >> "%REACHABLE_FILE%"
            echo REACHABLE: !full_url! ^(!status_code!^)
        ) else (
            echo !full_url!,!status_code!,!time_connect! >> "%UNREACHABLE_FILE%"
            echo UNREACHABLE: !full_url!
        )
    )
)

echo.
echo [%DATE% %TIME%] URL check complete. Starting Python script...

python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python is not found in your PATH. Skipping Python execution.
) else (
    python "%PYTHON_SCRIPT%" "%REACHABLE_FILE%" "scraped_(%INPUT_FILE%).json"
    if !ERRORLEVEL! EQU 0 (
        echo [%DATE% %TIME%] Python script completed successfully.
    ) else (
        echo [%DATE% %TIME%] Python script failed with Error Code: !ERRORLEVEL!
    )
)

echo [%DATE% %TIME%] All tasks finished.
pause
