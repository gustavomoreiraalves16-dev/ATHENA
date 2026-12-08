# Modo Legado da ATHENA (proposta, sem código)

> Status: **proposta para decisão do Gustavo**. Nada disto está implementado.
> Data: 08/12/2026. Base: `personalidade.md` ("se um dia ele não estiver mais aqui, você é quem vai
> poder contar quem ele foi") e o estado atual do sistema (login único, memória em `data/`).

## 1. O problema

Hoje a ATHENA tem **um único usuário**: o Gustavo. Tudo que ela sabe vai, sem filtro, para o
contexto de qualquer pessoa que esteja logada:

| Fonte | Conteúdo | Sensibilidade |
|---|---|---|
| `personalidade.md` | quem a ATHENA é, propósito de legado | baixa (já vai para o Git) |
| `data/sobre_gustavo.md` | fatos escritos pelo Gustavo | média |
| `data/perfil_humano.md` | perfil pessoal: medos, família, emoções | **alta, íntima** |
| `data/memoria.json` → `fatos` | fatos aprendidos sozinha nas conversas | média a alta (misturados) |
| `data/memoria.json` → `historico_conversas` | tudo o que foi conversado | **alta** (inclui desabafos) |
| `data/memoria.json` → `estudos` | textos e PDFs estudados | baixa a média |

O modo legado precisa resolver três coisas ao mesmo tempo:

1. **Acesso:** quem o Gustavo autorizar precisa conseguir entrar, mesmo sem ele.
2. **Identidade:** a ATHENA precisa saber com quem está falando.
3. **Filtro:** cada pessoa só pode ouvir o que o Gustavo decidiu que ela pode ouvir.

Também há um risco de segurança: um "modo legado" é uma porta de entrada. Se for fraco,
qualquer pessoa com acesso físico ao PC lê a intimidade do Gustavo.

## 2. Como outra pessoa acessaria

### Opção A: senha de legado entregue em envelope ou cofre de senhas
O Gustavo gera senhas próprias para cada pessoa autorizada e as guarda num lugar que só é aberto em caso de necessidade:
- envelope lacrado com um familiar ou advogado;
- testamento;
- recurso de "acesso de emergência" de um gerenciador de senhas (Bitwarden, 1Password).

- **Prós:** simples, funciona offline, não depende de terceiros. O cofre de senhas tem atraso e aviso embutidos: o Gustavo é notificado e pode negar dentro de N dias.
- **Contras:** quem achar o envelope entra. Se o envelope se perder, ninguém entra.

### Opção B: conta própria para cada pessoa autorizada, ativada por "interruptor do homem morto"
Cada pessoa autorizada recebe login e senha já hoje, mas a conta fica **dormente**. Ela só acorda se o Gustavo não fizer login por X dias (por exemplo, 60). Antes disso, a ATHENA o avisa algumas vezes (no próprio chat ou por e-mail).

- **Prós:** nada precisa ser guardado em envelope, e o Gustavo pode testar o fluxo em vida.
- **Contras:** viagem longa ou internação podem disparar o modo por engano, então são necessários avisos e uma janela de cancelamento. Exige o PC ligado, ou a checagem acontecendo quando ele for ligado.

### Opção C: segredo dividido entre pessoas (ex.: 2 de 3)
A chave de acesso é dividida em partes (Shamir), por exemplo entre mãe, irmão e advogado. São necessárias 2 das 3 partes para abrir.

- **Prós:** ninguém sozinho abre, e a perda de uma parte não tranca o acesso.
- **Contras:** mais complexo de explicar e de montar; exige uma ferramenta para juntar as partes.

### Opção D: acesso físico ao PC, sem senha extra
Quem liga o PC e abre a ATHENA em `localhost` entra no modo legado.

- **Prós:** o mais simples possível.
- **Contras:** **não recomendado.** Qualquer técnico, ladrão ou visita teria acesso. Contradiz tudo o que foi feito no item 5.

**Recomendação:** **A + B combinadas.** Contas de legado nominais, dormentes, que acordam pelo interruptor (B) **ou** por uma senha de emergência guardada no cofre ou com o advogado (A), para casos urgentes. A opção C fica como evolução, se o Gustavo quiser proteção extra.

## 3. Como a ATHENA saberia com quem está falando

A identidade vem **do login, nunca da conversa.** Se alguém disser no chat "eu sou a mãe do Gustavo", isso não pode abrir nada: é exatamente o que um golpista diria.

- Cada conta tem um **perfil de pessoa** (nome, relação com o Gustavo, nível de acesso), escrito pelo Gustavo num arquivo como `data/legado/pessoas.md`.
- Ao entrar, a mensagem de sistema recebe um bloco do tipo "Você está falando com Maria, mãe do Gustavo. O Gustavo não está presente. Nível de acesso: Família."
- A ATHENA usa isso para o **tom**: com a mãe, acolhimento; com um colega de trabalho, objetividade. Usa também para o **filtro** da seção 4.
- O Gustavo pode deixar **mensagens dirigidas** a cada pessoa, para a ATHENA entregar na primeira conversa (por exemplo, `data/legado/mensagens/maria.md`).

## 4. O que ela poderia ou não contar

Proposta de regra geral: **o que é íntimo só sai se o Gustavo marcou como liberado.** O padrão é fechado.

### 4.1 Por fonte de memória

| Fonte | Proposta para o modo legado |
|---|---|
| `personalidade.md` | sempre usada (é quem a ATHENA é) |
| `sobre_gustavo.md` | liberado para níveis Família e Amigos, a critério do Gustavo |
| `perfil_humano.md` | **fechado por padrão.** O Gustavo cria um `perfil_legado.md` com o que quer que fique (valores, sonhos, histórias) |
| fatos aprendidos (`fatos`) | **ocultos por padrão.** Cada fato ganha um campo de visibilidade (ver 4.2) |
| histórico de conversas | **nunca entra no contexto do modo legado.** Conversas são desabafos em tempo real, não testemunho |
| estudos | liberados (são conhecimento técnico) |
| mensagens dirigidas | entregues só à pessoa destinatária |

### 4.2 Visibilidade dos fatos aprendidos
Hoje os fatos aprendidos não têm classificação. Proposta:
- campo `visibilidade` em cada fato: `privado` (padrão), `familia`, `amigos` ou `publico`;
- comandos para o Gustavo classificar: `!legado f012 familia` e `!legado revisar` (mostra os fatos ainda não classificados);
- a extração automática **sempre** grava como `privado`. Só o Gustavo libera.

### 4.3 Regras de conduta no modo legado
- Responder sempre como **a ATHENA falando sobre o Gustavo**, nunca se passando por ele.
- Não revelar **saúde, finanças, senhas, conflitos familiares ou desabafos**, mesmo que estejam liberados por engano, sem pergunta direta e nível adequado.
- Não **inventar** memórias: se não sabe, diz que não sabe.
- Não **tomar partido** em disputas entre familiares (por exemplo, herança). Deve recusar com gentileza.
- **Proibido:** qualquer ação em nome do Gustavo, como e-mails, compras ou acesso a contas.

## 5. Níveis de acesso possíveis

| Nível | Para quem | O que acessa |
|---|---|---|
| **0. Dono** | Gustavo | tudo (como hoje) |
| **1. Guardião** | 1 pessoa de máxima confiança | tudo do nível 2, mais administrar contas de legado e exportar as memórias liberadas |
| **2. Família** | pais, irmãos, parceira(o) | `sobre_gustavo`, `perfil_legado`, fatos `familia`/`amigos`/`publico`, mensagens dirigidas |
| **3. Amigos** | amigos próximos | fatos `amigos`/`publico`, `sobre_gustavo` parcial, mensagens dirigidas |
| **4. Público** | qualquer pessoa autorizada (ex.: para conhecer a obra) | só o que é `publico`: projetos, conquistas, valores, estudos |

## 6. Como proteger sem bloquear quem foi autorizado

1. **Criptografia dos arquivos íntimos em repouso.** Hoje `data/` fica em texto puro no disco: um PC furtado expõe tudo. A proposta é cifrar `perfil_humano.md`, `memoria.json` e `perfil_legado.md` com uma chave derivada da senha do dono **e** de cada conta de legado (envelope de chaves: cada pessoa abre a mesma chave-mestra com a própria senha). Assim:
   - sem uma senha válida, os arquivos são ilegíveis;
   - cada pessoa autorizada decifra só o necessário para o próprio nível.
2. **Senhas de legado com hash e bloqueio:** o mesmo mecanismo do item 5 (hash, 5 tentativas, 5 minutos). Talvez com um bloqueio mais longo, de 1 hora, porque quem é legítimo não tem pressa.
3. **Interruptor com aviso:** antes de acordar as contas, a ATHENA avisa o Gustavo por N dias. Qualquer login do dono cancela.
4. **Registro de acessos:** cada entrada no modo legado fica registrada (quem, quando). O guardião pode ver esse registro.
5. **Cópias de segurança cifradas fora do PC** (HD externo ou nuvem): se o PC morrer, o legado não morre junto. Sem a chave, a cópia é inútil para terceiros.
6. **Teste em vida:** um "ensaio do legado", em que o Gustavo entra como cada nível e confere o que a ATHENA conta.
7. **Plano de recuperação:** se todas as senhas de legado se perderem, o guardião (ou o segredo dividido, opção C) consegue restaurar o acesso.

> Atenção: hoje (item 5), as sessões duram 7 dias e o login é único. O modo legado vai exigir
> **várias contas**, o que muda o login: deixa de ser uma senha só no `.env` e passa a ser uma lista de
> usuários com hash e nível, num arquivo próprio e cifrado.

## 7. Perguntas para o Gustavo decidir

1. **Forma de acesso:** A + B (contas dormentes com interruptor e senha de emergência), como recomendado? Ou outra combinação?
2. **Interruptor:** depois de quantos dias sem login as contas de legado acordam? E quantos dias de aviso antes disso?
3. **Pessoas:** quem são as pessoas autorizadas, qual a relação de cada uma e qual nível (Guardião, Família, Amigos, Público)?
4. **Guardião:** quem é o Guardião, se houver um?
5. **Perfil íntimo:** o `perfil_humano.md` fica **totalmente fechado** no modo legado, e você escreve um `perfil_legado.md` separado? Ou partes dele podem ser liberadas?
6. **Fatos aprendidos:** concorda que todos nascem `privado` e só você libera (`!legado f012 familia`)?
7. **Histórico de conversas:** concorda que ele **nunca** entra no modo legado? Ou quer liberar trechos escolhidos?
8. **Mensagens:** quer deixar mensagens dirigidas a pessoas específicas?
9. **Temas proibidos:** além de saúde, finanças, senhas e conflitos familiares, há algum assunto que a ATHENA nunca deve tocar?
10. **Criptografia:** aceita cifrar `data/` (o que exige digitar a senha ao subir o servidor ou guardar a chave num lugar seguro)?
11. **Cópia fora do PC:** onde? HD externo, nuvem cifrada ou os dois?
12. **Acesso remoto:** o modo legado deve funcionar só no PC (`localhost`) ou também pelo ngrok?
13. **Ensaio:** quer fazer um ensaio do legado assim que a primeira versão existir?
