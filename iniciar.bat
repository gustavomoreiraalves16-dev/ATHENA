@echo off
chcp 65001 >nul

REM Garante que o script rode a partir da pasta onde este arquivo está.
cd /d "%~dp0"

set "PYTHON_VENV=.venv\Scripts\python.exe"

REM Valida pré-requisitos antes de abrir a janela do servidor.
if not exist "%PYTHON_VENV%" (
	echo [ERRO] Python da venv nao encontrado em %PYTHON_VENV%
	echo Crie/ative o ambiente e instale dependencias: python -m venv .venv ^&^& .venv\Scripts\python.exe -m pip install -r requirements.txt
	pause
	exit /b 1
)

REM Abre uma nova janela para iniciar o servidor Flask da ATHENA.
REM A janela permanece aberta para exibir logs e possíveis erros.
start "ATHENA - Servidor" cmd /k "%PYTHON_VENV% servidor.py"

REM KEEP: acesso externo pelo ngrok, DESLIGADO de propósito (08/12/2026, ver DECISOES.md).
REM Só ligue depois de configurar autenticação no próprio ngrok (ex.: OAuth do Google
REM restrito ao seu e-mail). Sem isso, a tela de login da ATHENA fica exposta na internet.
REM Para ligar, tire o "REM" das linhas abaixo e acrescente as opções de autenticação:
REM where ngrok >nul 2>&1
REM if errorlevel 1 (
REM 	echo [ERRO] ngrok nao encontrado no PATH.
REM 	pause
REM 	exit /b 1
REM )
REM timeout /t 3 /nobreak >nul
REM start "ATHENA - ngrok" cmd /k "ngrok http 5000 --oauth=google --oauth-allow-email=SEU_EMAIL"

REM Exibe resumo no terminal principal.
echo =========================================
echo          ATHENA INICIALIZADA
echo =========================================
echo   Servidor : http://localhost:5000
echo   Acesso externo: desligado (ver iniciar.bat)
echo =========================================
echo.
pause
