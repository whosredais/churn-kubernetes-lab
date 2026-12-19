@echo off
setlocal
set "LAB_STATE=C:\Users\REDA\Documents\Codex\2026-11-26\voici\work\lab-churn-kubernetes"
set "LAB_MINIKUBE=C:\Users\REDA\Documents\Codex\2026-11-26\voici\work\lab-kubernetes\tools\minikube.exe"
set "LAB_KUBECTL=C:\Users\REDA\Documents\Codex\2026-11-26\voici\work\lab-kubernetes\tools\kubectl.exe"
if exist "%LAB_MINIKUBE%" if exist "%LAB_KUBECTL%" goto localmachine
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Lab.ps1" -Action Stop
goto finished
:localmachine
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Lab.ps1" -Action Stop -StateDir "%LAB_STATE%" -MinikubePath "%LAB_MINIKUBE%" -KubectlPath "%LAB_KUBECTL%"
:finished
if errorlevel 1 pause
endlocal
