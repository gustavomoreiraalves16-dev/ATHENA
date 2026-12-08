# Registro de decisões — ATHENA

| data | decisão | motivo | arquivos |
|---|---|---|---|
| 04/12/2026 | Sigla da ATHENA completada: "for Networked Agents" | A sigla antiga só cobria A-T-H-E. O N-A novo reflete a ATHENA como estrategista que coordena os agentes (Eris, Hades) | main.py (bootscreen, barras ampliadas para 61 colunas), README.md, templates/index.html, data/memoria.json, data/treino.json (data/ fora do Git, no .gitignore) |
| 08/12/2026 | Removida a "Confiança estimada: X%" da interface e o campo `confianca` do JSON de /mensagem | Era do sistema antigo (transformer próprio); o Gemma 4 via Ollama não fornece esse número, então o valor exibido não significava nada | servidor.py, templates/index.html |
| 08/12/2026 | Rodapé passa a mostrar "ATHENA v4.4 · <modelo>" (modelo vem de `MODELO` do motor_linguagem.py); saem "Memórias" e "Vocabulário"; /status devolve `versao`, `lema`, `modelo`; `VERSAO` = "4.4" | Memórias/vocabulário eram métricas do sistema antigo; o nome do modelo real é a informação útil | servidor.py, templates/index.html |
| 08/12/2026 | Respostas da ATHENA renderizadas em markdown por função JS própria (sem CDN), com escape de HTML antes da formatação; indicador "pensando..." e botão Enviar bloqueado durante a espera | ATHENA é 100% local; escape prévio evita injeção de HTML/script | templates/index.html |
| 08/12/2026 | Correção: motor_linguagem.py chama `load_dotenv()` antes de ler `ATHENA_MODELO` | O módulo era importado antes do `load_dotenv()` do servidor, então `ATHENA_MODELO` do .env era ignorado e sempre se usava o padrão | motor_linguagem.py |
