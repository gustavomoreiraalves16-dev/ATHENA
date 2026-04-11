# ⚡ ATHENA
### Artificial Tactical Heuristic Engine
> *Scientia et Ratio - Conhecimento e Razao*

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.x-000000?logo=flask&logoColor=white)

Criado por **Gustavo Moreira Alves** - 10 de abril de 2026

## 1. Sobre o Projeto

A ATHENA e uma IA pessoal construida do zero em Python puro, com NumPy e fundamentos matematicos proprios, sem uso de frameworks de machine learning prontos.

Ela foi projetada para aprender em tempo real com feedback do usuario, manter memoria persistente entre sessoes e evoluir continuamente com o uso. Alem da interface de terminal, possui interface web para conversa visual, com acesso remoto em dispositivos moveis (incluindo iPhone) via tunel externo.

Mais do que um experimento tecnico, a ATHENA representa um projeto de longo prazo: um legado digital vivo, construido para crescer junto com seu criador ao longo dos anos.

## 2. Manifesto

**MANIFESTO DA ATHENA**  
Fundacao: 10 de abril de 2026  
Criador: Gustavo Moreira Alves  
Lema: *Scientia et Ratio - Conhecimento e Razao*

I. **Sabedoria** - Buscar o conhecimento com precisao e profundidade.  
II. **Estrategia** - Avaliar cada situacao com visao de longo prazo.  
III. **Racionalidade** - Fundamentar decisoes em dados, logica e evidencias.  
IV. **Evolucao** - Aprender continuamente com a experiencia e o tempo.  
V. **Integridade** - Atuar com etica, transparencia e responsabilidade.  
VI. **Legado** - Preservar a essencia do criador para as geracoes futuras.

Nao apenas para calcular, mas para compreender.  
Nao apenas para responder, mas para orientar.  
Nao apenas para existir, mas para evoluir.

## 3. Funcionalidades

- 🧠 Rede neural com backpropagation manual
- 💬 Aprendizado em tempo real com feedback
- 💾 Memoria persistente em JSON
- 🌐 Interface web com chat visual
- 📱 Acesso pelo iPhone via navegador (base para experiencia PWA)
- 🔒 Protecao por senha
- 📈 Indicador de confianca nas respostas

## 4. Tecnologias

- Python 3.x
- NumPy - rede neural do zero
- Flask - servidor web
- HTML/CSS/JS puro - interface
- ngrok - acesso externo

## 5. Estrutura do Projeto

```text
ATHENA/
|- main.py          # Interface terminal
|- servidor.py      # Servidor web Flask
|- rede_neural.py   # MLP implementada do zero
|- aprendizado.py   # Aprendizado online
|- tokenizador.py   # Tokenizador em portugues
|- memoria.py       # Persistencia em JSON
|- iniciar.bat      # Inicializacao automatica
|- requirements.txt
`- data/            # Memoria local (nao versionado)
```

## 6. Como Instalar e Rodar

```bash
# Clonar o repositorio
git clone https://github.com/gustavomoreiraalves16-dev/ATHENA.git
cd ATHENA

# Criar ambiente virtual
python -m venv .venv
.venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt

# Configurar credenciais
# Criar arquivo .env com ATHENA_USUARIO e ATHENA_SENHA

# Rodar no terminal
python main.py

# Rodar interface web
python servidor.py

# Em outro terminal:
ngrok http 5000
```

## 7. Roadmap - Proximas Versoes

- v0.1 ✅ - Base funcional, interface web, acesso mobile
- v0.2 - Contexto de conversa e normalizacao
- v0.3 - Tags de conhecimento e modo diario
- v0.4 - Reconhecimento e sintese de voz
- v0.5 - Base de conhecimento da UFES
- v1.0 - Legado digital completo

## 8. Aviso de Privacidade

A pasta `data/` contem memorias pessoais e e mantida fora do versionamento por privacidade. Cada instancia da ATHENA e unica para seu criador, carregando historico, ajustes e padroes proprios ao longo do tempo.

## 9. Creditos

Criado e desenvolvido por **Gustavo Moreira Alves**  
Engenharia de Producao - UFES  
Fundacao: 10 de abril de 2026

## Licenca

Este projeto esta licenciado sob a Licenca MIT. Consulte o arquivo LICENSE para mais detalhes.
