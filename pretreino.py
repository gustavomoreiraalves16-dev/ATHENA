import os
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from tokenizador import Tokenizador
from transformer import AthenaTransformer

# Garante saída UTF-8 no terminal Windows para mensagens com acentuação.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ARQ_VOCAB = "data/vocabulario.json"
ARQ_MODELO_REF = "data/pesos.json"
ARQ_MODELO_PT = "data/transformer.pt"
ARQ_PRETREINO = "data/pretreino_pt.txt"
MAX_TOKENS = 128
MIN_PALAVRAS = 20


def carregar_linhas(caminho: str) -> List[str]:
    """Lê todo o arquivo de pré-treino e retorna as linhas."""
    with open(caminho, "r", encoding="utf-8") as arquivo:
        return arquivo.readlines()


def treinar_linha(
    rede: AthenaTransformer,
    otimizador: torch.optim.Optimizer,
    ids_tokens: List[int],
) -> float:
    """
    Executa um passo de treino causal para uma linha.

    Estratégia:
      - entrada:  tokens [t1, t2, ..., t(n-1)]
      - alvo:     tokens [t2, t3, ..., tn]
    """
    # Trunca a sequência para respeitar a janela máxima definida no requisito.
    ids = ids_tokens[:MAX_TOKENS]
    if len(ids) < 2:
        return 0.0

    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor(ids[1:], dtype=torch.long)

    rede.train()
    otimizador.zero_grad()

    logits = rede(x)
    loss = F.cross_entropy(logits.squeeze(0), y)

    loss.backward()
    torch.nn.utils.clip_grad_norm_(rede.parameters(), 1.0)
    otimizador.step()

    return float(loss.item())


def ajustar_rede_vocab(rede: AthenaTransformer, tamanho_vocab: int) -> None:
    rede.ajustar_dimensao_io(tamanho_vocab, tamanho_vocab)


def main() -> None:
    if not os.path.exists(ARQ_PRETREINO):
        raise FileNotFoundError(f"Arquivo de pré-treino não encontrado: {ARQ_PRETREINO}")

    tokenizador = Tokenizador()
    if os.path.exists(ARQ_VOCAB):
        tokenizador.carregar_vocab(ARQ_VOCAB)

    linhas = carregar_linhas(ARQ_PRETREINO)
    total_linhas = len(linhas)
    frequencias: Dict[str, int] = {}

    print("[PRETREINO] Fase 1/2 - Construindo vocabulário completo...")

    # Fase 1: apenas expande vocabulário com todas as linhas, sem treinar.
    for linha in linhas:
        texto = linha.strip()
        if texto:
            tokens_linha = tokenizador.tokenizar(texto)
            for token in tokens_linha:
                frequencias[token] = frequencias.get(token, 0) + 1
            tokenizador.codificar(texto, expandir_vocab=True)

    # Mantém somente os 50000 tokens mais frequentes no vocabulário final.
    mais_frequentes: List[Tuple[str, int]] = sorted(
        frequencias.items(), key=lambda item: item[1], reverse=True
    )[:50000]

    tokenizador_filtrado = Tokenizador()
    for token, _freq in mais_frequentes:
        if token not in (Tokenizador.PAD, Tokenizador.UNK):
            tokenizador_filtrado.adicionar_token(token)

    tokenizador = tokenizador_filtrado

    tokenizador.salvar_vocab(ARQ_VOCAB)
    tamanho_vocab_final = tokenizador.tamanho_vocab
    print(
        f"[PRETREINO] Vocabulário final salvo em {ARQ_VOCAB} | "
        f"Tamanho: {tamanho_vocab_final}"
    )

    print("[PRETREINO] Fase 2/2 - Treinando Transformer com vocabulário fixo...")

    rede = AthenaTransformer(max(8, tamanho_vocab_final))
    rede.carregar_pesos(ARQ_MODELO_REF)

    # Requisito: antes de treinar, ajustar dimensão para o vocabulário final.
    ajustar_rede_vocab(rede, tamanho_vocab_final)

    # Requisito: usar Adam com learning rate 0.001 no pré-treino.
    otimizador = torch.optim.Adam(rede.parameters(), lr=0.001)

    loss_final = 0.0

    for indice, linha in enumerate(linhas, start=1):
        texto = linha.strip()

        # Treina apenas linhas com mais de 20 palavras.
        if len(texto.split()) > MIN_PALAVRAS:
            ids = tokenizador.codificar(texto, expandir_vocab=False)
            if len(ids) >= 2:
                loss_final = treinar_linha(rede, otimizador, ids)

        if indice % 100 == 0:
            print(f"[PRETREINO] Linha {indice}/{total_linhas} | Loss: {loss_final:.2f}")

        if indice % 500 == 0:
            rede.salvar(ARQ_MODELO_PT)

    # Garante persistência final mesmo se o total de linhas não for múltiplo de 500.
    rede.salvar(ARQ_MODELO_PT)
    tokenizador.salvar_vocab(ARQ_VOCAB)
    print(f"[PRETREINO] Concluído. Loss final: {loss_final:.2f}")


if __name__ == "__main__":
    main()
