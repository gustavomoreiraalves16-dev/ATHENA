# Relatório do item 5 (segurança) e validação do item 6 (memória automática)

Data: 08/12/2026 · Branch: `item5-seguranca` (sem push, sem merge) · A `main` não foi tocada.

> **Importante sobre a branch:** o item 6 (memória automática) ainda não tinha commit na `main`.
> Por isso, o **primeiro commit da branch** é o item 6, exatamente como estava no seu disco. Com isso, a
> `main` continua sem o item 6, e a branch traz o item 6 **e** o item 5.

## Resumo

| Etapa | Resultado |
|---|---|
| Backup | `data\arquivo\memoria_antes_item5_2026-12-08_1957.json` |
| 1. Teste de ponta a ponta do item 6 (Ollama real) | 14/14 OK, rodado 2 vezes. Nenhum bug. Fatos certos, nada de perguntas gerais. Modelo 100% na GPU |
| 2. Contador de id de fato | `proximo_id_fato` no `memoria.json`, compatível com arquivos antigos |
| 3. Segurança | hash opcional, bloqueio, sessão de 7 dias, 127.0.0.1 por padrão, limites, cabeçalhos, **mais 14 correções da revisão adversária (eris)** |
| 4. Testes automáticos | **79 testes, todos passando** (3 rodadas seguidas, ~6 s), sem Ollama e sem tocar na memória real |
| 5. Modo legado | proposta em `docs/MODO_LEGADO.md`, com 13 perguntas para você decidir |
| Final | `py_compile` OK em todos os `.py`; servidor derrubado; porta 5000 livre; `data\memoria.json` real intocado (última alteração às 19:36, antes de tudo) |

Commits na branch, em ordem:
1. `Item 6: memoria de longo prazo automatica (extracao de fatos em segundo plano)`
2. `Etapa 2: contador persistente do proximo id de fato`
3. `Etapa 3: seguranca do login e do servidor`
4. `Etapa 4: testes automaticos com pytest`
5. `Etapa 3b: correcoes da revisao adversaria (eris) da seguranca`
6. `Etapa 5: proposta do modo legado`
7. `Relatorio do item 5, README e .env.example`

---

## Etapa 1: teste de ponta a ponta do item 6

Rodei com o Ollama real (`gemma4:e4b`), o test client do Flask e uma **cópia** da memória, com a seção de fatos zerada. Fiz 10 mensagens:

| # | Tipo | Gustavo | ATHENA (início) | s |
|---|---|---|---|---|
| 1 | saudação | Bom dia, ATHENA! | Bom dia, Gustavo. Estou pronta. | 21,4* |
| 2 | fato | Comecei nesta semana um estágio de PCM na Vale, na unidade de Tubarão. | Que notícia ótima, Gustavo. Um novo estágio na Vale, ainda mais em PCM… | 13,9 |
| 3 | geral | O que é TPM? | TPM significa Total Productive Maintenance… | 13,5 |
| 4 | fato | Minha rotina de treino agora é musculação de segunda a sexta, às 6h, antes da faculdade. | Entendi. Você estabeleceu uma rotina bem firme… | 11,0 |
| 5 | geral | Qual a diferença entre manutenção preventiva e preditiva? | A diferença principal está no **gatilho**… | 13,6 |
| 6 | fato | Minha meta é lançar o SIGMA em 2027. | Entendi, Gustavo. Lançar o SIGMA em 2027 é uma meta clara… | 12,2 |
| 7 | saudação | Obrigado! | Disponha, Gustavo… | 10,3 |
| 8 | geral | Me indica um livro sobre produtividade? | …sugiro "Getting Things Done" (GTD)… | 11,2 |
| 9 | geral | Que dia é hoje? | Hoje é terça-feira, 08 de dezembro de 2026. | 9,2 |
| 10 | saudação | Valeu, até mais tarde! | Até mais tarde, Gustavo. | 8,6 |

\* A primeira resposta inclui o carregamento do modelo.

**Fatos guardados** (iguais nas duas rodadas, só com redação levemente diferente):
- `f001` (conversa): Gustavo começou um estágio de PCM na Vale, na unidade de Tubarão.
- `f002` (conversa): Gustavo treina musculação de segunda a sexta, às 6h, antes da faculdade.
- `f003` (conversa): Gustavo planeja lançar o SIGMA em 2027.

**Verificações (14/14 OK):**
- os 3 fatos guardados;
- **nada** veio de TPM, preventiva/preditiva, livro, data ou saudações;
- nada veio das respostas da ATHENA, embora ela tenha citado a "Alves Soluções em PCM" na resposta 6;
- `!lembrar`, `!memorias`, `!esquecer` e `!status`;
- "Boa resposta" e "Corrigir" sem duplicar;
- **reinício simulado**: recarreguei o servidor a partir da cópia gravada; ele recuperou as últimas 6 trocas e os fatos.

**Tempo e GPU:**
- Tempo médio de resposta na conversa: 12,5 s.
- Medição controlada, com as mesmas 3 perguntas técnicas: **9,6 s sem** extração pendente contra **9,1 s com** extração pendente. A extração em paralelo não atrasou a resposta.
- `ollama ps` no meio e no fim da conversa: `gemma4:e4b … 100% GPU … 8192`.

Antes da etapa 1, um teste da regra dura com o modelo real tinha confirmado: quando só a ATHENA fala de você ("você é muito determinado…"), nada é guardado.

## Etapa 2: contador de id de fato
- Chave nova `proximo_id_fato` (inteiro) no `memoria.json`. Um id removido nunca volta, nem depois de reiniciar.
- Arquivos antigos sem a chave, ou com valor inválido (texto, `true`, abaixo do maior id), recebem o contador logo acima do maior id existente.
- `total_memorias()` e `buscar()` passaram a ignorar esse valor, que não é lista.

## Etapa 3: segurança

### Feito
- **Senha com hash (opcional):**
  - se `ATHENA_SENHA_HASH` existir e for válido, o login usa o hash; se não, continua a `ATHENA_SENHA`, como hoje;
  - um hash inválido ou incompleto **não tranca você fora**: o terminal mostra um aviso e o login volta para a `ATHENA_SENHA`;
  - o `gerar_hash_senha.py` pede a senha duas vezes, sem mostrar na tela, e **só imprime** a linha. Não grava nada.
- **Bloqueio:** 5 tentativas erradas seguidas bloqueiam por 5 minutos, por IP, em memória. A mensagem é clara e mostra quantas tentativas restam; no bloqueio a resposta é HTTP 429.
- **Sessão:** permanente por 7 dias, recriada no login, com cookie HttpOnly e SameSite=Lax.
- **Rede:** o servidor escuta só em `127.0.0.1`. `ATHENA_HOST=0.0.0.0` no `.env` libera a rede de casa. O terminal mostra onde está escutando e o modo de login.
- **Outros riscos:**
  - limite de 20 MB por requisição (erro 413 em JSON);
  - limite de 32.000 caracteres por mensagem;
  - no máximo 2.000 trechos por arquivo estudado;
  - poda dos estados de upload;
  - cabeçalhos `nosniff`, `X-Frame-Options: DENY` e `no-referrer`;
  - JSON com tipo errado responde 400, nunca 500;
  - erro técnico de upload aparece só no terminal.

### Revisão adversária (eris) e correções
Pela sua regra global, rodei a eris sobre a segurança nova. **Nenhum CRÍTICO confirmado.** O único risco crítico possível era a chave de sessão ser a do exemplo; conferi sem exibir o valor, e a sua não é a do exemplo e tem 32+ caracteres. Corrigi:

| Achado | Correção |
|---|---|
| **A2** Rajada de logins em paralelo furava o limite (simulação: 300 senhas testadas) | A tentativa é reservada dentro do lock antes de conferir a senha. Teste: 40 em paralelo, no máximo 5 conferidas |
| **A1** Pelo ngrok todos chegam como 127.0.0.1, então um atacante bloqueava todo mundo, inclusive o PC | Conexões locais com `X-Forwarded-For` usam o último IP do cabeçalho. O PC e os outros clientes não são afetados |
| **A3** Hash "quase certo" dava erro 500 em todo login | O hash é testado de verdade ao subir; se falhar, volta para a `ATHENA_SENHA`. Erro do hash conta como senha errada |
| **M1** Trocar a senha não derrubava sessões | A sessão guarda uma impressão HMAC das credenciais. Trocar a senha ou ativar o hash derruba as sessões antigas |
| **M2** Teclado do celular capitaliza o usuário e gastava as tentativas | Usuário sem diferenciar maiúsculas; campo sem autocapitalizar |
| **M3** A extração podia apagar fatos do `!lembrar` | Fatos com fonte "usuario" nunca são substituídos pela extração |
| **M4** Um fato esquecido durante uma extração em andamento voltava | As remoções ficam registradas, e a extração descarta o que foi esquecido no meio |
| **M5** `memoria.json` corrompido derrubava a subida com erro obscuro | Mensagem clara mandando restaurar de `data/arquivo/`. O arquivo não é alterado |
| **B1–B4** | tipos JSON, limite de trechos, erro técnico só no terminal, erros de login esquecidos após 15 min |
| **C0** (preventivo) | Chave de sessão do exemplo ou curta é trocada por uma aleatória, com aviso |

### Não corrigido (de propósito ou para você decidir)
1. **HTTPS e cookie `Secure`:** quebraria o acesso local por `http://`. O ngrok já entrega HTTPS por fora.
2. **Checagem de Origin/Referer nos POSTs (CSRF extra):** com `no-referrer`, alguns navegadores mandam `Origin: null` até no próprio site, e isso poderia barrar o seu login. SameSite=Lax mais JSON já cobrem o principal.
3. **CSP:** o `index.html` usa script e estilo embutidos. Exigiria um nonce ou mover o JS para um arquivo.
4. **"Sair" não revoga um cookie copiado** (só a troca de senha revoga). Exigiria uma lista de sessões no servidor.
5. **Servidor de desenvolvimento do Flask** atrás do ngrok. Para uso contínuo, considere o `waitress`.
6. **Autenticação no próprio ngrok** (`--oauth=google --oauth-allow-email=...`): é a proteção mais forte para o acesso remoto, mas depende da sua conta ngrok.
7. **`X-Forwarded-For` do ngrok:** a correção A1 supõe que o ngrok acrescenta esse cabeçalho, que é o comportamento padrão dele. **Confirme no primeiro uso remoto.** Sem o cabeçalho, o bloqueio volta a ser global para quem vem pelo túnel.
8. **Senha em texto no `.env`:** continua lá até você ativar o hash e apagar a `ATHENA_SENHA`.
9. **PDFs maliciosos** no pypdf e uploads simultâneos: só usuários logados conseguem enviar.
10. **Prompt de extração:** separa a pergunta e a resposta por títulos markdown. A eris sugeriu campos JSON contra injeção indireta (não confirmada).
11. **`data/` sem criptografia em disco:** isso está na proposta do modo legado.

## Etapa 4: testes automáticos
- `tests/` com pytest: **79 testes** em 8 arquivos.

  | arquivo | o que cobre |
  |---|---|
  | `test_login.py` | login, bloqueio, hash, host, limites, cabeçalhos |
  | `test_seguranca_eris.py` | correções da eris |
  | `test_comandos.py` | comandos |
  | `test_feedback.py` | feedback sem duplicar |
  | `test_contexto.py` | estudos, mensagem de sistema, histórico, modo degradado, reconexão |
  | `test_extracao.py` | extração, inclusive o caso em que só a ATHENA fala de você |
  | `test_memoria.py` | contador e concorrência |
  | `conftest.py` | fixtures (pasta temporária, Ollama falso, credenciais de teste) |
- **Garantias:**
  - cada teste roda numa pasta temporária, com memória e arquivos pessoais **sintéticos**;
  - uma verificação de sessão **falha se o `data\memoria.json` real mudar**;
  - o Ollama é simulado;
  - credenciais de teste vêm de variáveis de ambiente, não do seu `.env`.
- **Limite honesto:** no pytest, o caso "só a ATHENA fala de mim" verifica a estrutura do prompt (regra dura; a mensagem do Gustavo como única fonte) e que nada é salvo quando o modelo obedece. Se o modelo **de fato** obedece, isso foi verificado com o Ollama real (no item 6 e na etapa 1).
- `requirements-dev.txt` (pytest 9.2.0 instalado na `.venv`) e `pytest.ini`.
- `tests/manual/e2e_memoria_ollama.py`: o teste da etapa 1, com o Ollama real e uma cópia automática da memória. Não é coletado pelo pytest.

## Bugs encontrados e corrigidos
1. **Mensagem de bloqueio dizia "6 minutos"** em vez de 5 (arredondamento). Achado pelos testes.
2. **A1, A2 e A3** e os demais achados da eris (tabela acima).
3. *(Antes do item 5, ao implementar o item 6)* um id de fato substituído era reaproveitado na mesma execução. Já estava corrigido; a etapa 2 fechou o caso entre reinícios.

Na etapa 1 não houve bug.

## Pendências
- Responder as **13 perguntas** do `docs/MODO_LEGADO.md`.
- Decidir os itens "não corrigidos" acima, principalmente o OAuth no ngrok e o waitress.
- **Merge** da branch na `main`: decisão sua.
- O comando `pip uninstall` do legado (torch e outros) continua pendente desde o item 4.

---

## Como testar quando voltar (passo a passo)

No PowerShell, na pasta `C:\Projetos\ATHENA` (um comando por vez):

1. **Conferir a branch e os testes**
   ```powershell
   git status
   git log --oneline -8
   .venv\Scripts\python.exe -m pytest
   ```
   Esperado: `item5-seguranca` e `79 passed`.

2. **Subir o servidor** (com o Ollama aberto)
   ```powershell
   .venv\Scripts\python.exe servidor.py
   ```
   O terminal deve mostrar `Servidor escutando em http://127.0.0.1:5000` e `Login: ATHENA_SENHA do .env`.

3. **Entrar** em http://127.0.0.1:5000 com a sua senha de sempre. Ela continua funcionando.
   - Por causa da proteção de sessão, você vai precisar fazer login uma vez, mesmo se já estava logado antes.

4. **Testar o bloqueio** numa aba anônima: erre a senha 5 vezes e veja a mensagem de bloqueio de 5 minutos.
   - No mesmo navegador e IP, a senha certa também espera os 5 minutos.
   - Reiniciar o servidor zera o bloqueio.

5. **Testar a memória**: converse contando algo seu, depois rode `!memorias`, `!lembrar ...`, `!esquecer f00X` e `!status`.

6. **Ativar a senha com hash** (opcional, recomendado)
   1. Rode:
      ```powershell
      .venv\Scripts\python.exe gerar_hash_senha.py
      ```
      Digite a senha duas vezes (não aparece na tela).
   2. Copie a linha `ATHENA_SENHA_HASH='scrypt:...'` e cole no `.env`, **com as aspas simples**. Pode manter a `ATHENA_SENHA` por enquanto.
   3. Reinicie o servidor. O terminal deve mostrar `Login: senha com hash (ATHENA_SENHA_HASH)`.
   4. Entre com a senha. Todas as sessões antigas caem, e isso é esperado.
   5. Depois de confirmar que entra, apague a linha `ATHENA_SENHA` do `.env`.
   - **Para desfazer:** apague ou comente a linha do hash, e o login volta para a `ATHENA_SENHA`. Se o hash estiver inválido, o terminal avisa e usa a `ATHENA_SENHA` sozinho.

7. **Celular na rede de casa** (opcional): acrescente `ATHENA_HOST=0.0.0.0` no `.env`, reinicie e acesse `http://<IP do PC>:5000`.
   - Pelo ngrok não precisa disso: ele usa `localhost`.

8. **Teste com o Ollama real** (opcional, ~3 min):
   ```powershell
   .venv\Scripts\python.exe tests\manual\e2e_memoria_ollama.py
   ```

9. **Derrubar o servidor:** Ctrl+C no terminal (ou `parar.bat`).

---

## Ajustes antes do merge (pedidos depois do relatório)
1. **Desejo não é fato:** o prompt da extração ganhou a regra e o exemplo da família. Com o Ollama real (sem gravar memória), 12/12 em 2 rodadas: "Gustavo sonha em ter esposa, filhos, netos e bisnetos.", "Gustavo sonha em morar em Portugal um dia.", "Gustavo tem medo de não conseguir terminar a faculdade a tempo.", "Gustavo planeja fazer um mestrado...", fato real ("Gustavo montou um novo PC.") e pergunta geral (nada guardado).
2. `!memoria` e `!memória` funcionam como `!memorias`.
3. `iniciar.bat` sem ngrok (trecho comentado, só ligar com autenticação); `parar.bat` e README ajustados.

Testes: **85 passando** (79 + 6 novos).
