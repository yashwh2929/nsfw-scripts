@echo off
setlocal enabledelayedexpansion

set "state_file=last_processed.txt"
set "batch_size=10"


if exist "%state_file%" (
    set /p start_num=<%state_file%
) else (
    set "start_num=1"
)

set /a end_num=start_num + batch_size - 1

echo --- Starting from file %start_num% to %end_num% ---


for /L %%i in (%start_num%, 1, %end_num%) do (
    set "filename=chunks\chunk_%%i.csv"
    
    if exist "!filename!" (
        echo Processing: !filename!
        d
        call curl_test.bat "!filename!"
    ) else (
        echo [Finished] !filename! not found. No more files to process.
        pause
        exit /b
    )
)


set /a next_start=end_num + 1
echo %next_start% > "%state_file%"

echo --- Batch complete. Next run will start at chunk_%next_start%.csv ---
pause
