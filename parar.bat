@echo off
chcp 65001 >nul

REM Encerra a janela do servidor pelo título exato definido no iniciar.bat.
taskkill /fi "WINDOWTITLE eq ATHENA - Servidor" /t /f >nul 2>&1

REM Fallback robusto: encerra qualquer python.exe cujo CommandLine contenha servidor.py.
REM Evita dependência de WMIC (obsoleto em versões recentes do Windows).
powershell -NoProfile -ExecutionPolicy Bypass -Command "$procs = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'servidor.py' }; foreach ($p in $procs) { Stop-Process -Id $p.ProcessId -Force }" >nul 2>&1

REM ngrok: o iniciar.bat não abre mais (desligado por segurança). Se ele tiver sido
REM ligado pelo trecho comentado do iniciar.bat, a janela é encerrada pelo título.
taskkill /fi "WINDOWTITLE eq ATHENA - ngrok" /t /f >nul 2>&1

REM Mensagem final para confirmar o encerramento.
echo =========================================
echo       ATHENA ENCERRADA COM SUCESSO
echo =========================================
echo   Servidor finalizado.
echo =========================================
echo.
pause
