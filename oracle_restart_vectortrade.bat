@echo off
title Restart VectorTrade on Oracle
ssh -i "C:\Users\%USERPROFILE%\.ssh\ssh-key-private-oracal.key" ubuntu@130.210.73.64 "cd ~/vectorTrade && git pull origin main && sudo systemctl restart vectortrade"
if %errorlevel% equ 0 (
    echo vectortrade restarted
) else (
    echo Error: failed with exit code %errorlevel%
)
pause
