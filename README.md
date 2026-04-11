# ⚡ ATHENA
### Artificial Tactical Heuristic Engine
> *Scientia et Ratio - Conhecimento e Razão*

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-2.x-000000?logo=flask&logoColor=white)

Criado por **Gustavo Moreira Alves** - 10 de abril de 2026

## 1. Sobre o Projeto

A ATHENA é uma IA pessoal construída do zero em Python puro, com NumPy e fundamentos matemáticos próprios, sem uso de frameworks de machine learning prontos.

Ela foi projetada para aprender em tempo real com feedback do usuário, manter memória persistente entre sessões e evoluir continuamente com o uso. Além da interface de terminal, possui interface web para conversa visual, com acesso remoto em dispositivos móveis (incluindo iPhone) via túnel externo.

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

- 🧠 Rede neural com backpropagation manual
- 💬 Aprendizado em tempo real com feedback
- 💾 Memória persistente em JSON
- 🌐 Interface web com chat visual
- 📱 Acesso pelo iPhone via navegador (base para experiência PWA)
- 🔒 Proteção por senha
- 📈 Indicador de confiança nas respostas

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
|- tokenizador.py   # Tokenizador em português
|- memoria.py       # Persistência em JSON
|- iniciar.bat      # Inicialização automática
|- requirements.txt
`- data/            # Memória local (não versionado)
```

## 6. Como Instalar e Rodar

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
# Criar arquivo .env com ATHENA_USUARIO e ATHENA_SENHA

# Rodar no terminal
python main.py

# Rodar interface web
python servidor.py

# Em outro terminal:
ngrok http 5000
```

## 7. Roadmap - Próximas Versões

- v0.1 ✅ - Base funcional, interface web, acesso mobile
- v0.2 - Contexto de conversa e normalização
- v0.3 - Tags de conhecimento e modo diário
- v0.4 - Reconhecimento e síntese de voz
- v0.5 - Base de conhecimento da UFES
- v1.0 - Legado digital completo

## 8. Aviso de Privacidade

A pasta `data/` contém memórias pessoais e é mantida fora do versionamento por privacidade. Cada instância da ATHENA é única para seu criador, carregando histórico, ajustes e padrões próprios ao longo do tempo.

## 9. Créditos

Criado e desenvolvido por **Gustavo Moreira Alves**  
Engenharia de Produção - UFES  
Fundação: 10 de abril de 2026

## Licença

Este projeto está licenciado sob a Licença MIT. Consulte o arquivo LICENSE para mais detalhes.
