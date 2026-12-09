# ⚡ ATHENA
### Artificial Tactical Heuristic Engine for Networked Agents
> *Scientia et Ratio - Conhecimento e Razão*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-local-000000)

Criado por **Gustavo Moreira Alves** - 10 de abril de 2026

## 1. Sobre o Projeto

A ATHENA é uma IA pessoal 100% local, escrita em Python. As respostas são geradas por um modelo de linguagem rodando na própria máquina pelo [Ollama](https://ollama.com) (padrão: `gemma4:e4b`), com uma personalidade fixa, fatos sobre o criador, o contexto da conversa e uma memória de estudos que o usuário alimenta com textos e documentos.

Ela mantém memória persistente entre sessões (histórico, feedbacks e estudos), tem interface web com chat visual e upload de documentos, e pode ser acessada remotamente por túnel externo.

Mais do que um experimento técnico, a ATHENA representa um projeto de longo prazo: um legado digital vivo, construído para crescer junto com seu criador ao longo dos anos.

## 2. Manifesto

**MANIFESTO DA ATHENA**
Fundação: 10 de abril de 2026
Criador: Gustavo Moreira Alves
Lema: *Scientia et Ratio - Conhecimento e Razão*

I. **Sabedoria** - Buscar o conhecimento com precisão e profundidade.
II. **Estratégia** - Avaliar cada situação com visão de longo prazo.
III. **Racionalidade** - Fundamentar decisões em dados, lógica e evidências.
IV. **Evolução** - Aprender continuamente com a experiência e o tempo.
V. **Integridade** - Atuar com ética, transparência e responsabilidade.
VI. **Legado** - Preservar a essência do criador para as gerações futuras.

Não apenas para calcular, mas para compreender.
Não apenas para responder, mas para orientar.
Não apenas para existir, mas para evoluir.

## 3. Funcionalidades

- 🧠 Respostas geradas por modelo de linguagem local via Ollama (troca de modelo pelo `.env`)
- 🎭 Personalidade fixa em `personalidade.md` e fatos/perfil do criador em `data/` (privados)
- 💬 Contexto da conversa: as últimas trocas vão junto com cada pergunta
- 📚 Estudos: texto colado, upload de `.pdf`/`.txt` ou `!estudar` salvam o conteúdo na memória; o trecho mais relevante entra como contexto para o modelo
- 💾 Memória persistente em JSON (histórico, feedbacks, padrões, estudos)
- 👍 Feedback "Boa resposta" e "Corrigir" registrado na memória
- 🌐 Interface web com markdown nas respostas e indicador de "pensando"
- 🔌 Modo degradado: se o Ollama cair, a ATHENA avisa e tenta reconectar sozinha (a cada 30 s no máximo)
- 📱 Acesso pelo celular: na rede de casa (`ATHENA_HOST=0.0.0.0`); acesso externo (ngrok) só com autenticação configurada
- 🧩 Memória de longo prazo: aprende sozinha fatos duradouros sobre o Gustavo (`!memorias`, `!esquecer`, `!lembrar`)
- 🔒 Segurança: senha com hash opcional, bloqueio após 5 erros, sessão de 7 dias, escuta só em 127.0.0.1 por padrão

## 4. Tecnologias

- Python 3.12
- Ollama — execução local do modelo de linguagem (API `/api/chat`)
- Flask — servidor web
- HTML/CSS/JS puro — interface (sem CDN, funciona offline)
- pypdf — extração de texto de PDF
- requests — comunicação com o Ollama
- python-dotenv — credenciais e configuração
- ngrok — acesso externo (opcional, desligado por padrão)

## 5. Arquitetura

```
Mensagem do usuário (interface web)
    ↓
servidor.py  ── comandos (!estudar, !status) e feedback → memoria.py (data/memoria.json)
    ↓
aprendizado.py
    • busca nos estudos o trecho mais relevante para a pergunta
    • junta as últimas trocas da conversa
    ↓
motor_linguagem.py
    • mensagem de sistema: personalidade.md + data/hora + data/sobre_gustavo.md + data/perfil_humano.md
    • + trecho de estudo (referência opcional) + histórico + pergunta
    ↓
Ollama (modelo local) → resposta
```

Comandos no chat:

| comando | o que faz |
|---|---|
| `!estudar [texto]` | divide o texto em trechos de ~100 palavras e salva como estudos (`!aprender` e `!treinar` são sinônimos) |
| `!status` | versão, modelo, conexão com o Ollama e totais da memória |

## 6. Estrutura do Projeto

```text
ATHENA/
├── servidor.py          # Servidor web Flask: login, chat, comandos, feedback, upload
├── aprendizado.py       # Monta o contexto (estudos + conversa) e chama o motor; modo degradado
├── motor_linguagem.py   # Conexão com o Ollama, mensagem de sistema e reconexão automática
├── memoria.py           # Persistência em JSON (histórico, fatos, padrões, estudos)
├── processador_texto.py # Extração de PDF/TXT, divisão em trechos e registro de estudos
├── personalidade.md     # Personalidade da ATHENA (versionada)
├── gerar_hash_senha.py  # Gera ATHENA_SENHA_HASH=...; com --gravar grava no .env (backup em .env.bak)
├── templates/
│   └── index.html       # Interface web completa (chat, login, upload, progresso)
├── iniciar.bat          # Confere a .venv e sobe o servidor (ngrok desligado de propósito)
├── parar.bat            # Encerra o servidor (e o ngrok, se estiver aberto)
├── requirements.txt     # Dependências
├── requirements-dev.txt # Dependências de desenvolvimento (pytest)
├── tests/               # Testes automáticos (pytest; nunca tocam no data/ real nem no Ollama)
├── docs/                # Propostas e documentação (ex.: MODO_LEGADO.md)
├── DECISOES.md          # Registro de decisões do projeto
└── data/                # Memória local — não versionado (memoria.json, sobre_gustavo.md, perfil_humano.md)
```

## 7. Como Instalar e Rodar

```powershell
# Clonar o repositório
git clone https://github.com/gustavomoreiraalves16-dev/ATHENA.git
cd ATHENA

# Criar ambiente virtual e instalar dependências
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Instalar o Ollama (https://ollama.com) e baixar o modelo
ollama pull gemma4:e4b

# Configurar credenciais: copiar .env.example para .env e preencher usuário e senha
# Opcional: ATHENA_MODELO=<outro modelo do Ollama>
# Opcional: ATHENA_HOST=0.0.0.0 para acessar pelo celular na rede de casa (padrão: só este PC)
# Opcional: ATHENA_SENHA_HASH=... gerado por gerar_hash_senha.py (substitui ATHENA_SENHA no login)
copy .env.example .env

# Rodar a interface web
.venv\Scripts\python.exe servidor.py

# Acesso externo (ngrok): NÃO está ligado. Só ligue com autenticação no próprio ngrok,
# por exemplo: ngrok http 5000 --oauth=google --oauth-allow-email=<seu e-mail>
```

Ou use os scripts prontos:

```bat
iniciar.bat   # confere a .venv e sobe o servidor
parar.bat     # encerra tudo
```

### Testes

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest
```

## 8. Roadmap

- v0.1 ✅ - Base funcional, interface web, acesso mobile
- v2.0 ✅ - Rede neural própria (aposentada na v4.4)
- v3.0 ✅ - Modelo pré-treinado em português (aposentado na v4.4)
- v4.x ✅ - Motor via Ollama, personalidade fixa, contexto de conversa, markdown na interface
- v4.4 ✅ - Limpeza do legado: estudos como contexto, sem treino de rede neural
- Item 6 ✅ - Memória de longo prazo automática
- Item 5 ✅ - Segurança (hash, bloqueio, sessão, rede local) e testes automáticos; modo legado em proposta (`docs/MODO_LEGADO.md`)
- Próximos: tags de conhecimento e modo diário, voz, base de conhecimento da UFES, legado digital completo

## 9. Aviso de Privacidade

A pasta `data/` contém memórias pessoais e é mantida fora do versionamento por privacidade. Cada instância da ATHENA é única para seu criador, carregando histórico, ajustes e padrões próprios ao longo do tempo.

## 10. Créditos

Criado e desenvolvido por **Gustavo Moreira Alves**
Engenharia de Produção - UFES
Fundação: 10 de abril de 2026

## Licença

Este projeto está licenciado sob a Licença MIT. Consulte o arquivo LICENSE para mais detalhes.
