@echo off
chcp 65001 >nul

REM Encerra a janela do servidor ATHENA e todos os processos filhos.
taskkill /fi "WINDOWTITLE eq ATHENA — Servidor*" /t /f >nul 2>&1

REM Encerra a janela do ngrok e todos os processos filhos.
taskkill /fi "WINDOWTITLE eq ATHENA — ngrok*" /t /f >nul 2>&1

REM Mensagem final para confirmar o encerramento.
echo =========================================
echo       ATHENA ENCERRADA COM SUCESSO
echo =========================================
echo   Servidor e ngrok foram finalizados.
echo =========================================
echo.
pause
