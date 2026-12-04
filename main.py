import os
import sys
from typing import Dict, List

# Garante saída UTF-8 para suportar acentos e símbolos no terminal Windows.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from aprendizado import AprendizadoOnline
from memoria import MemoriaAthena
from processador_texto import extrair_texto_pdf, extrair_texto_txt, treinar_texto_longo
from transformer import AthenaTransformer
from tokenizador import Tokenizador

VERSAO = "3.0.0-gpt2"
FUNDACAO = "10 de abril de 2026"
CRIADOR = "Gustavo Moreira Alves"
LEMA = "Scientia et Ratio"

ARQ_VOCAB = "data/vocabulario.json"
ARQ_PESOS = "data/pesos.json"
ARQ_MEMORIA = "data/memoria.json"
ARQ_TREINO = "data/treino.json"


def exibir_tela_inicial() -> None:
    print(
        """
=============================================================
                         A T H E N A
=============================================================
  Artificial Tactical Heuristic Engine for Networked Agents
  Criador : Gustavo Moreira Alves
  Fundação: 10 de abril de 2026

                     "Scientia et Ratio"
                    Conhecimento e Razão
=============================================================
  Inicializando módulos...
  ✔ Motor de Linguagem
  ✔ Memória e Aprendizado
  ✔ Base de Conhecimento
  ✔ Interface de Comando
=============================================================
  ATHENA está pronta.
=============================================================
""".strip("\n")
    )


def manifesto_athena() -> str:
    return (
        "MANIFESTO DA ATHENA\n"
        "Fundação: 10 de abril de 2026\n"
        "Criador: Gustavo Moreira Alves\n"
        "Lema: Scientia et Ratio — Conhecimento e Razão\n\n"
        "I.   Sabedoria   — Buscar o conhecimento com precisão e profundidade.\n"
        "II.  Estratégia  — Avaliar cada situação com visão de longo prazo.\n"
        "III. Racionalidade — Fundamentar decisões em dados, lógica e evidências.\n"
        "IV.  Evolução    — Aprender continuamente com a experiência e o tempo.\n"
        "V.   Integridade — Atuar com ética, transparência e responsabilidade.\n"
        "VI.  Legado      — Preservar a essência do criador para as gerações futuras.\n\n"
        "Não apenas para calcular, mas para compreender.\n"
        "Não apenas para responder, mas para orientar.\n"
        "Não apenas para existir, mas para evoluir."
    )


def formatar_resultado_busca(resultado: Dict[str, List[dict]]) -> str:
    linhas: List[str] = []
    total = sum(len(v) for v in resultado.values())
    linhas.append(f"Resultados encontrados: {total}")

    for secao in ["historico_conversas", "fatos", "preferencias", "padroes", "estudos"]:
        itens = resultado.get(secao, [])
        if not itens:
            continue

        linhas.append(f"\n[{secao}] ({len(itens)})")
        for item in itens[-5:]:
            if secao == "historico_conversas":
                texto = (
                    f"- {item.get('data_hora', '')} | U: {item.get('usuario', '')} | "
                    f"A: {item.get('athena', '')} | FB: {item.get('feedback', '')}"
                )
                if item.get("resposta_correta"):
                    texto += f" | Correção: {item['resposta_correta']}"
                linhas.append(texto)
            else:
                linhas.append(f"- {item.get('data_hora', '')} | {item.get('conteudo', '')}")

    return "\n".join(linhas)


def salvar_tudo(tokenizador: Tokenizador, rede: AthenaTransformer, memoria: MemoriaAthena, aprendizado: AprendizadoOnline) -> None:
    tokenizador.salvar_vocab(ARQ_VOCAB)
    rede.salvar_pesos(ARQ_PESOS)
    memoria.salvar()
    aprendizado.salvar_exemplos()


def iniciar_componentes() -> tuple:
    os.makedirs("data", exist_ok=True)

    tokenizador = Tokenizador()
    memoria = MemoriaAthena(ARQ_MEMORIA)

    vocab_carregado = tokenizador.carregar_vocab(ARQ_VOCAB)
    memoria_carregada = memoria.carregar()

    rede = AthenaTransformer(max(8, tokenizador.tamanho_vocab))
    pesos_carregados = rede.carregar_pesos(ARQ_PESOS)

    aprendizado = AprendizadoOnline(
        tokenizador,
        rede,
        memoria,
        ARQ_TREINO,
        ARQ_VOCAB,
        ARQ_PESOS,
    )
    treino_carregado = aprendizado.carregar_exemplos()

    # Caso não haja pesos salvos, fazemos aquecimento leve com histórico de treino.
    if treino_carregado and not pesos_carregados and aprendizado.exemplos:
        for exemplo in aprendizado.exemplos[-250:]:
            aprendizado.treinar_par(
                exemplo["entrada"],
                exemplo["saida"],
                epocas=2,
                registrar_exemplo=False,
            )

    return tokenizador, memoria, rede, aprendizado, {
        "vocab_carregado": vocab_carregado,
        "memoria_carregada": memoria_carregada,
        "pesos_carregados": pesos_carregados,
        "treino_carregado": treino_carregado,
    }


def exibir_status(memoria: MemoriaAthena, rede: AthenaTransformer, estado_carga: Dict[str, bool]) -> None:
    print("\nSTATUS DA ATHENA")
    print(f"Versão: {VERSAO}")
    print(f"Fundação: {FUNDACAO}")
    print(f"Criador: {CRIADOR}")
    print(f"Total de memórias: {memoria.total_memorias()}")
    print(f"Parâmetros do Transformer: {rede.contar_parametros():,}")
    print(f"Vocabulário carregado: {'sim' if estado_carga['vocab_carregado'] else 'não'}")
    print(f"Memória carregada: {'sim' if estado_carga['memoria_carregada'] else 'não'}")
    print(f"Pesos carregados: {'sim' if estado_carga['pesos_carregados'] else 'não'}")
    print(f"Histórico de treino carregado: {'sim' if estado_carga['treino_carregado'] else 'não'}")


def extrair_texto_para_treinamento(caminho_arquivo: str) -> str:
    """Lê arquivos suportados para o comando de treino longo."""
    extensao = os.path.splitext(caminho_arquivo)[1].lower()

    if extensao == ".pdf":
        return extrair_texto_pdf(caminho_arquivo)
    if extensao == ".txt":
        return extrair_texto_txt(caminho_arquivo)

    raise ValueError("Formato não suportado. Use arquivos .txt ou .pdf.")


def executar_treinamento_longo_terminal(texto: str, aprendizado: AprendizadoOnline, origem: str = "texto") -> int:
    """Executa treino em chunks exibindo progresso no terminal."""

    def callback_progresso(indice_atual: int, total_chunks: int, _chunk: str) -> None:
        print(f"[ATHENA] Treinando chunk {indice_atual}/{total_chunks}...")

    return treinar_texto_longo(texto, aprendizado, callback_progresso, origem=origem)


def loop_principal() -> None:
    exibir_tela_inicial()
    tokenizador, memoria, rede, aprendizado, estado_carga = iniciar_componentes()

    print("\nDigite uma mensagem ou use comandos (!aprender, !treinar, !lembrar, !status, !sobre, !sair).")

    while True:
        entrada = input("\nVocê: ").strip()
        if not entrada:
            continue

        if entrada.lower() == "!sair":
            salvar_tudo(tokenizador, rede, memoria, aprendizado)
            print("\nATHENA: Até breve. Conhecimento preservado para a próxima sessão.")
            break

        if entrada.lower().startswith("!treinar"):
            conteudo_treino = entrada[len("!treinar"):].strip()
            if not conteudo_treino:
                print("ATHENA: Use !treinar [texto longo] ou !treinar arquivo [caminho].")
                continue

            try:
                origem_treino = "texto"
                if conteudo_treino.lower().startswith("arquivo "):
                    caminho_arquivo = conteudo_treino[len("arquivo "):].strip().strip('"')
                    if not caminho_arquivo:
                        print("ATHENA: Use o formato !treinar arquivo [caminho].")
                        continue

                    caminho_arquivo = os.path.expanduser(caminho_arquivo)
                    if not os.path.exists(caminho_arquivo):
                        print("ATHENA: Arquivo não encontrado no caminho informado.")
                        continue

                    print("[ATHENA] Processando arquivo...")
                    texto_longo = extrair_texto_para_treinamento(caminho_arquivo)
                    origem_treino = "pdf" if caminho_arquivo.lower().endswith(".pdf") else "texto"
                else:
                    texto_longo = conteudo_treino

                total_chunks = executar_treinamento_longo_terminal(texto_longo, aprendizado, origem=origem_treino)
                memoria.registrar_conversa(
                    entrada,
                    f"Treinamento concluído. {total_chunks} chunks absorvidos.",
                    feedback="s",
                )
                salvar_tudo(tokenizador, rede, memoria, aprendizado)
                print(f"[ATHENA] Treinamento concluído. {total_chunks} chunks absorvidos.")
            except Exception as erro:
                print(f"ATHENA: Falha ao treinar texto longo: {erro}")

            continue

        if entrada.lower().startswith("!aprender"):
            conteudo = entrada[len("!aprender"):].strip()
            if not conteudo:
                print("ATHENA: Use o formato !aprender [conteúdo].")
                continue

            loss = aprendizado.aprender_conteudo(conteudo)
            memoria.registrar_conversa(entrada, f"Conteúdo aprendido. Loss final: {loss:.6f}", feedback="s")
            salvar_tudo(tokenizador, rede, memoria, aprendizado)
            print(f"ATHENA: Aprendizado registrado. Loss final: {loss:.6f}")
            continue

        if entrada.lower().startswith("!lembrar"):
            palavra = entrada[len("!lembrar"):].strip()
            if not palavra:
                print("ATHENA: Use o formato !lembrar [palavra-chave].")
                continue

            resultado = memoria.buscar(palavra)
            print(formatar_resultado_busca(resultado))
            continue

        if entrada.lower() == "!status":
            exibir_status(memoria, rede, estado_carga)
            continue

        if entrada.lower() == "!sobre":
            print("\n" + manifesto_athena())
            continue

        resposta = aprendizado.gerar_resposta(entrada)
        print(f"ATHENA: {resposta}")

        feedback = input("Resposta boa? (s/n): ").strip().lower()
        if feedback == "n":
            correta = input("Informe a resposta correta: ").strip()
            if correta:
                loss = aprendizado.aprender_com_feedback(entrada, correta)
                memoria.registrar_conversa(entrada, resposta, feedback="n", resposta_correta=correta)
                memoria.adicionar_padrao(f"Correção recebida para: {entrada}")
                print(f"ATHENA: Obrigada pela correção. Ajustei meus pesos agora. Loss final: {loss:.6f}")
            else:
                memoria.registrar_conversa(entrada, resposta, feedback="n", resposta_correta="")
                print("ATHENA: Entendido. Sem correção textual, não houve ajuste supervisionado.")
        else:
            # Reforço leve quando usuário aprova a resposta.
            aprendizado.treinar_par(entrada, resposta, epocas=3)
            memoria.registrar_conversa(entrada, resposta, feedback="s")

        salvar_tudo(tokenizador, rede, memoria, aprendizado)


if __name__ == "__main__":
    loop_principal()
