@echo off
chcp 65001 >nul

REM Garante que o script rode a partir da pasta onde este arquivo está.
cd /d "%~dp0"

REM Abre uma nova janela para iniciar o servidor Flask da ATHENA.
REM A janela permanece aberta para exibir logs e possíveis erros.
start "ATHENA — Servidor" cmd /k "call .venv\Scripts\activate.bat && python servidor.py"

REM Aguarda 3 segundos para dar tempo do servidor iniciar.
timeout /t 3 /nobreak >nul

REM Abre uma segunda janela para criar o túnel externo com ngrok.
start "ATHENA — ngrok" cmd /k "ngrok http 5000"

REM Exibe resumo no terminal principal.
echo =========================================
echo          ATHENA INICIALIZADA
echo =========================================
echo   Servidor : http://localhost:5000
echo   Acesso externo: verifique janela ngrok
echo =========================================
echo.
pause
