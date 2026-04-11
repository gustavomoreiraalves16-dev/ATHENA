# ATHENA - Interface Web

ATHENA – Artificial Tactical Heuristic Engine. IA pessoal construída do zero com NumPy, capaz de aprender, raciocinar e evoluir via feedback em tempo real.

Este projeto possui dois modos de uso:

- Terminal: continua funcionando normalmente via main.py
- Web: chat com Flask em página única responsiva

## Como rodar a interface web

1. pip install -r requirements.txt
2. Crie o .env local a partir do exemplo:
   - Windows (PowerShell): Copy-Item .env.example .env
   - Linux/macOS: cp .env.example .env
   - Ajuste usuário e senha no arquivo .env
3. python servidor.py
4. Acesse http://localhost:5000 no navegador
5. Para acessar pelo iPhone de fora de casa, instale o ngrok:
   - Baixe em ngrok.com
   - Execute: ngrok http 5000
   - Acesse o endereço https://xxxx.ngrok.io no Safari do iPhone
   - Toque em "Compartilhar" > "Adicionar à Tela de Início" para instalar como app

## Login padrão

- Definido via variáveis de ambiente no arquivo .env local:
  - ATHENA_USUARIO
  - ATHENA_SENHA

## Persistência de dados

A interface web e o modo terminal compartilham os mesmos arquivos na pasta data/:

- data/memoria.json
- data/vocabulario.json
- data/pesos.json
- data/treino.json

Assim, o aprendizado e o histórico permanecem entre sessões de terminal e web.
