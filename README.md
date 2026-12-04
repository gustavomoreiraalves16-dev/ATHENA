# ⚡ ATHENA
### Artificial Tactical Heuristic Engine for Networked Agents
> *Scientia et Ratio - Conhecimento e Razão*

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)

Criado por **Gustavo Moreira Alves** - 10 de abril de 2026

## 1. Sobre o Projeto

A ATHENA é uma IA pessoal construída do zero em Python, com um Transformer decoder-only (estilo GPT) implementado em PyTorch, sem uso de frameworks de machine learning prontos além da base matemática.

Ela aprende em tempo real com feedback do usuário, mantém memória persistente entre sessões e evolui continuamente com o uso. Além da interface de terminal, possui interface web completa com chat visual, upload de documentos para treinamento e acesso remoto via túnel externo.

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

- 🧠 Transformer decoder-only (GPT-style) com 4 blocos, d_model=128, 4 cabeças de atenção
- 💬 Aprendizado em tempo real com feedback positivo e correção supervisionada
- 💾 Memória persistente em JSON (histórico, fatos, padrões, estudos)
- 🌐 Interface web com chat visual e barra de progresso de treinamento
- 📄 Treinamento com arquivos .txt e .pdf via upload ou terminal
- 🧩 Quebra automática de textos longos em chunks para aprendizado progressivo
- 📱 Acesso pelo iPhone via navegador (ngrok)
- 🔒 Proteção por senha com sessão Flask

## 4. Tecnologias

- Python 3.x
- PyTorch — Transformer decoder-only do zero
- Flask — servidor web
- HTML/CSS/JS puro — interface
- pypdf — extração de texto de PDF
- python-dotenv — gerenciamento de credenciais
- ngrok — acesso externo

## 5. Arquitetura do Motor (v2.0)

O motor de linguagem da ATHENA é um **Transformer decoder-only** implementado do zero com PyTorch:

```
Entrada (tokens)
    ↓
Embedding de tokens + Embedding posicional (aprendíveis)
    ↓
4× TransformerBlock
    • MultiHeadAttention (4 cabeças, d_k=32, máscara causal)
    • FeedForward (d_model=128 → d_ff=512 → d_model=128)
    • Layer Normalization (Pre-LN) + Conexões residuais
    ↓
LayerNorm final
    ↓
Projeção linear → logits do vocabulário
```

A geração é autorregressiva com amostragem por temperatura (padrão T=0.8).
O vocabulário cresce dinamicamente conforme novos textos são vistos, e os pesos são expandidos sem perder o que foi aprendido.

## 6. Estrutura do Projeto

```text
ATHENA/
├── main.py              # Interface terminal (comandos !treinar, !aprender, !lembrar)
├── servidor.py          # Servidor web Flask com rotas de chat e treinamento
├── transformer.py       # Motor Transformer decoder-only (PyTorch)
├── aprendizado.py       # Camada de aprendizado online — conecta todos os módulos
├── tokenizador.py       # Tokenizador regex para português com vocabulário dinâmico
├── memoria.py           # Persistência em JSON (histórico, fatos, padrões, estudos)
├── processador_texto.py # Extração de PDF/TXT e divisão em chunks
├── pretreino.py         # Script standalone de pré-treino em grande corpus (opcional)
├── templates/
│   └── index.html       # Interface web completa (chat, login, upload, progresso)
├── iniciar.bat          # Inicia servidor Flask + ngrok em janelas separadas
├── parar.bat            # Encerra servidor e ngrok
├── requirements.txt     # Dependências com versões fixadas
└── data/                # Memória local — não versionado (vocabulario.json, pesos, etc.)
```

## 7. Como Instalar e Rodar

```bash
# Clonar o repositório
git clone https://github.com/gustavomoreiraalves16-dev/ATHENA.git
cd ATHENA

# Criar ambiente virtual
python -m venv .venv
.venv\Scripts\activate

# Instalar dependências
pip install -r requirements.txt

# Configurar credenciais
# Copiar .env.example para .env e preencher usuário e senha
copy .env.example .env

# Rodar no terminal
python main.py

# Rodar interface web
python servidor.py

# Em outro terminal (para acesso externo):
ngrok http 5000
```

Ou use os scripts prontos:

```bat
iniciar.bat   # abre servidor + ngrok automaticamente
parar.bat     # encerra tudo
```

## 8. Pré-treino (Opcional)

Para treinar a ATHENA em um corpus externo antes de usar:

1. Criar o arquivo `data/pretreino_pt.txt` com o corpus (uma sentença por linha)
2. Executar: `python pretreino.py`

O script constrói o vocabulário com os 50.000 tokens mais frequentes e treina o Transformer linha a linha, salvando checkpoints a cada 500 linhas.

## 9. Roadmap - Próximas Versões

- v0.1 ✅ - Base funcional, interface web, acesso mobile
- v2.0 ✅ - Transformer decoder-only (GPT-style) substituindo MLP
- v0.2 - Contexto de conversa e normalização
- v0.3 - Tags de conhecimento e modo diário
- v0.4 - Reconhecimento e síntese de voz
- v0.5 - Base de conhecimento da UFES
- v1.0 - Legado digital completo

## 10. Aviso de Privacidade

A pasta `data/` contém memórias pessoais e é mantida fora do versionamento por privacidade. Cada instância da ATHENA é única para seu criador, carregando histórico, ajustes e padrões próprios ao longo do tempo.

## 11. Créditos

Criado e desenvolvido por **Gustavo Moreira Alves**
Engenharia de Produção - UFES
Fundação: 10 de abril de 2026

## Licença

Este projeto está licenciado sob a Licença MIT. Consulte o arquivo LICENSE para mais detalhes.
