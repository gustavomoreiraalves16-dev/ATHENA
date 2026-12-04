@echo off
chcp 65001 >nul

REM Garante que o script rode a partir da pasta onde este arquivo está.
cd /d "%~dp0"

set "PYTHON_VENV=.venv\Scripts\python.exe"

REM Valida pré-requisitos antes de abrir as janelas.
if not exist "%PYTHON_VENV%" (
	echo [ERRO] Python da venv nao encontrado em %PYTHON_VENV%
	echo Crie/ative o ambiente e instale dependencias: python -m venv .venv ^&^& .venv\Scripts\python.exe -m pip install -r requirements.txt
	pause
	exit /b 1
)

where ngrok >nul 2>&1
if errorlevel 1 (
	echo [ERRO] ngrok nao encontrado no PATH.
	echo Instale o ngrok e rode novamente.
	pause
	exit /b 1
)

REM Abre uma nova janela para iniciar o servidor Flask da ATHENA.
REM A janela permanece aberta para exibir logs e possíveis erros.
start "ATHENA - Servidor" cmd /k "%PYTHON_VENV% servidor.py"

REM Aguarda 3 segundos para dar tempo do servidor iniciar.
timeout /t 3 /nobreak >nul

REM Abre uma segunda janela para criar o túnel externo com ngrok.
start "ATHENA - ngrok" cmd /k "ngrok http 5000"

REM Exibe resumo no terminal principal.
echo =========================================
echo          ATHENA INICIALIZADA
echo =========================================
echo   Servidor : http://localhost:5000
echo   Acesso externo: verifique janela ngrok
echo =========================================
echo.
pause
