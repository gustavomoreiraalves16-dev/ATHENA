import json
import os
from typing import Dict, List, Tuple

import numpy as np

from memoria import MemoriaAthena
from rede_neural import RedeNeural
from tokenizador import Tokenizador


class AprendizadoOnline:
    """
    Camada de aprendizado online em tempo real.

    Fluxo principal:
    - Gera resposta com rede neural
    - Recebe feedback do usuário
    - Se feedback negativo, aprende imediatamente com a resposta correta
    - Registra tudo em memória e dataset de treino
    """

    def __init__(
        self,
        tokenizador: Tokenizador,
        rede: RedeNeural,
        memoria: MemoriaAthena,
        caminho_treino: str = "data/treino.json",
        caminho_vocab: str = "data/vocabulario.json",
        caminho_pesos: str = "data/pesos.json",
    ) -> None:
        self.tokenizador = tokenizador
        self.rede = rede
        self.memoria = memoria
        self.caminho_treino = caminho_treino
        self.caminho_vocab = caminho_vocab
        self.caminho_pesos = caminho_pesos
        self.exemplos: List[Dict[str, str]] = []
        # Controle de lote para agrupar notificações de crescimento de vocabulário.
        self._em_lote: bool = False
        self._lote_vocab_inicial: int = 0

        # Sempre que o tokenizador crescer, a rede é expandida imediatamente.
        self.tokenizador.registrar_callback_vocab_cresceu(self._ao_vocab_crescer)

    def _ao_vocab_crescer(self, tamanho_anterior: int, tamanho_atual: int) -> None:
        """
        Sincroniza crescimento de vocabulário com I/O da rede e persiste em JSON.

        O redimensionamento ocorre antes de qualquer train_step subsequente.
        """
        if tamanho_atual <= tamanho_anterior:
            return

        self.rede.ajustar_dimensao_io(tamanho_atual, tamanho_atual)
        self.tokenizador.salvar_vocab(self.caminho_vocab)
        self.rede.salvar_pesos(self.caminho_pesos)
        # Em modo lote, suprime notificação individual; será agrupada ao final do lote.
        if not self._em_lote:
            print(f"[ATHENA] Vocabulário atualizado: {tamanho_anterior} -> {tamanho_atual} tokens.")

    def carregar_exemplos(self) -> bool:
        if not os.path.exists(self.caminho_treino):
            return False
        with open(self.caminho_treino, "r", encoding="utf-8") as f:
            self.exemplos = json.load(f)
        return True

    def salvar_exemplos(self) -> None:
        os.makedirs(os.path.dirname(self.caminho_treino), exist_ok=True)
        with open(self.caminho_treino, "w", encoding="utf-8") as f:
            json.dump(self.exemplos, f, ensure_ascii=False, indent=2)

    def _garantir_dimensao_rede(self) -> None:
        """Mantém entrada/saída da rede alinhadas ao tamanho atual do vocabulário."""
        vocab = self.tokenizador.tamanho_vocab
        self.rede.ajustar_dimensao_io(vocab, vocab)

    def _iniciar_lote(self) -> None:
        """Marca início de um lote; agrupa notificações de vocabulário."""
        self._em_lote = True
        self._lote_vocab_inicial = self.tokenizador.tamanho_vocab

    def _finalizar_lote(self) -> None:
        """Encerra lote; exibe notificação única se o vocabulário cresceu."""
        self._em_lote = False
        vocab_atual = self.tokenizador.tamanho_vocab
        if vocab_atual > self._lote_vocab_inicial:
            print(f"[ATHENA] Vocabulário atualizado: {self._lote_vocab_inicial} -> {vocab_atual} tokens.")

    def _vetor_bag_of_words_ids(self, ids: List[int], tamanho: int) -> np.ndarray:
        """Converte ids de tokens para vetor bag-of-words normalizado."""
        vetor = np.zeros((tamanho,), dtype=np.float64)

        if not ids:
            return vetor

        for idx in ids:
            if 0 <= idx < tamanho:
                vetor[idx] += 1.0

        vetor /= max(1.0, float(len(ids)))
        return vetor

    def _vetor_bag_of_words(self, texto: str, expandir_vocab: bool = True) -> np.ndarray:
        """
        Cria vetor bag-of-words normalizado.

        Se um token aparece k vezes em n tokens, a feature recebe k/n.
        Isso reduz viés por frases longas.
        """
        ids = self.tokenizador.codificar(texto, expandir_vocab=expandir_vocab)
        self._garantir_dimensao_rede()
        tamanho = self.tokenizador.tamanho_vocab
        return self._vetor_bag_of_words_ids(ids, tamanho)

    def _similaridade_cosseno(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Similaridade cosseno entre dois vetores.

        cos(θ) = (a · b) / (||a|| * ||b||)
        Retorna valor entre 0 e 1; quanto maior, mais similar.
        """
        norma_a = float(np.linalg.norm(a))
        norma_b = float(np.linalg.norm(b))
        if norma_a == 0.0 or norma_b == 0.0:
            return 0.0
        return float(np.dot(a, b) / (norma_a * norma_b))

    def _encontrar_resposta_similar(
        self,
        vetor_pergunta: np.ndarray,
        limiar: float = 0.55,
    ) -> Tuple[str, float, str]:
        """
        Busca nos pares armazenados a resposta cuja entrada é mais similar à pergunta.

        Usa os últimos 500 pares para manter performance em bases grandes.
        Retorna (resposta, similaridade, tema_mais_proximo).
        """
        if not self.exemplos:
            return "", 0.0, ""

        tamanho = self.tokenizador.tamanho_vocab
        melhor_sim = -1.0
        melhor_resposta = ""
        melhor_tema = ""

        for exemplo in self.exemplos[-500:]:
            ids = self.tokenizador.codificar(exemplo["entrada"], expandir_vocab=False)
            vetor = self._vetor_bag_of_words_ids(ids, tamanho)
            sim = self._similaridade_cosseno(vetor_pergunta, vetor)
            if sim > melhor_sim:
                melhor_sim = sim
                melhor_resposta = exemplo["saida"]
                melhor_tema = exemplo["entrada"]

        if melhor_sim >= limiar:
            return melhor_resposta, melhor_sim, melhor_tema
        return "", max(0.0, melhor_sim), melhor_tema

    def _tokens_previstos(self, y_pred: np.ndarray, limite: float = 0.45, max_tokens: int = 12) -> List[str]:
        """Mantido para extensões futuras. Converte saída da rede em lista de tokens."""
        candidatos = np.argsort(y_pred)[::-1]
        selecionados: List[str] = []

        for idx in candidatos:
            if y_pred[idx] < limite:
                continue
            token = self.tokenizador.id_para_token.get(int(idx), Tokenizador.UNK)
            if token in (Tokenizador.PAD, Tokenizador.UNK):
                continue
            selecionados.append(token)
            if len(selecionados) >= max_tokens:
                break

        return selecionados

    def gerar_resposta(self, pergunta: str) -> str:
        """
        Gera resposta por similaridade cosseno com pares já aprendidos.

        Estratégia híbrida:
        1. Vetoriza a pergunta sem expandir vocab (geração não aprende palavras novas).
        2. Calcula similaridade cosseno com todas as entradas armazenadas.
        3. Se encontrar par similar acima do limiar, retorna a resposta com confiança.
        4. Se não encontrar, retorna frase honesta com o tema mais próximo.
        """
        ids = self.tokenizador.codificar(pergunta, expandir_vocab=False)
        self._garantir_dimensao_rede()
        tamanho = self.tokenizador.tamanho_vocab
        vetor_pergunta = self._vetor_bag_of_words_ids(ids, tamanho)

        # 1) Busca por similaridade nos pares conhecidos.
        resposta, confianca, tema_mais_proximo = self._encontrar_resposta_similar(vetor_pergunta)
        if resposta:
            confianca_pct = int(round(max(0.0, min(1.0, confianca)) * 100))
            return f"ATHENA (confiança: {confianca_pct}%): {resposta}"

        tema = tema_mais_proximo if tema_mais_proximo else "um tema ainda não catalogado"
        return (
            "Ainda estou aprendendo sobre isso. "
            f"O mais próximo que sei é sobre: {tema}. Pode me ensinar?"
        )

    def treinar_par(
        self,
        entrada_texto: str,
        saida_texto: str,
        epocas: int = 20,
        registrar_exemplo: bool = True,
    ) -> float:
        """Treina a rede em um par entrada-saída e retorna a última perda."""
        self._iniciar_lote()
        try:
            # 1) Codifica entrada e saída primeiro (pode crescer vocabulário e rede).
            ids_x = self.tokenizador.codificar(entrada_texto, expandir_vocab=True)
            ids_y = self.tokenizador.codificar(saida_texto, expandir_vocab=True)

            # 2) Garante dimensão final única antes de qualquer train_step.
            self._garantir_dimensao_rede()
            tamanho_final = self.tokenizador.tamanho_vocab

            # 3) Vetoriza os dois lados com a MESMA dimensão final.
            x = self._vetor_bag_of_words_ids(ids_x, tamanho_final)
            y = self._vetor_bag_of_words_ids(ids_y, tamanho_final)

            ultima_loss = 0.0
            for _ in range(max(1, epocas)):
                ultima_loss = self.rede.train_step(x.reshape(1, -1), y.reshape(1, -1))

            if registrar_exemplo:
                self.exemplos.append({"entrada": entrada_texto, "saida": saida_texto})
            return ultima_loss
        finally:
            self._finalizar_lote()

    def aprender_com_feedback(self, pergunta: str, resposta_correta: str) -> float:
        """Ajusta pesos imediatamente quando usuário marca resposta como ruim."""
        return self.treinar_par(pergunta, resposta_correta, epocas=35)

    def aprender_conteudo(self, conteudo: str) -> float:
        """Ensino explícito via comando !aprender."""
        self.memoria.adicionar_estudo(conteudo)
        self.memoria.adicionar_fato(conteudo)
        return self.treinar_par(conteudo, conteudo, epocas=25)

    def restaurar_treino_historico(self, limite: int = 500) -> Tuple[int, float]:
        """
        Reaplica treino dos exemplos salvos para reforço ao iniciar.

        Em bases grandes, usamos limite para preservar performance.
        """
        if not self.exemplos:
            return 0, 0.0

        usados = self.exemplos[-limite:]
        ultima_loss = 0.0
        for exemplo in usados:
            ultima_loss = self.treinar_par(
                exemplo["entrada"],
                exemplo["saida"],
                epocas=2,
                registrar_exemplo=False,
            )

        return len(usados), ultima_loss
