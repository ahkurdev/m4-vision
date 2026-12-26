@echo off
title M4 Vision - BMW M4 Object Detection
cd /d "%~dp0"
if not exist "target\release\rust-vision-detect.exe" (
    echo [ERROR] Binary belum di-build: target\release\rust-vision-detect.exe
    pause
    exit /b 1
)
echo Membuka M4 Vision di http://127.0.0.1:8080 ...
start "" "http://127.0.0.1:8080"
"target\release\rust-vision-detect.exe"
pause
