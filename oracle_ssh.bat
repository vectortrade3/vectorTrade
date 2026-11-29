@echo off
title Oracle Server SSH
powershell -NoExit -Command "ssh -i 'C:\Users\%USERPROFILE%\.ssh\ssh-key-private-oracal.key' ubuntu@130.210.73.64"
