import json
import math
import os
import re
from typing import Dict, List, Tuple

import numpy as np

from memoria import MemoriaAthena
from motor_linguagem import MotorLinguagem
from transformer import AthenaTransformer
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
        rede: AthenaTransformer,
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

        # Motor GPT-2 pré-treinado em português; cai para modo degradado se indisponível.
        self.motor = MotorLinguagem()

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

    def _normalizar_texto(self, texto: str) -> str:
        """Limpa espaços excedentes para evitar pares inconsistentes no treino."""
        return " ".join((texto or "").strip().split())

    def _dividir_em_sentencas(self, texto: str) -> List[str]:
        """Separa o texto em sentenças curtas preservando pontuação final quando possível."""
        texto_normalizado = self._normalizar_texto(texto)
        if not texto_normalizado:
            return []

        sentencas = [parte.strip() for parte in re.split(r"(?<=[.!?])\s+", texto_normalizado) if parte.strip()]
        return sentencas if sentencas else [texto_normalizado]

    def _palavras_importantes(self, texto: str, limite: int = 6) -> List[str]:
        """
        Seleciona palavras mais informativas usando pontuação composta TF-IDF aproximada.

        Componentes da pontuação:
        - TF: frequência da palavra no texto atual, com amortecimento logarítmico para
          reduzir viés de termos muito repetidos.
        - IDF aproximada: calculada contra os últimos 150 pares do corpus local;
          palavras raras nos exemplos aprendidos recebem peso maior.
        - Bônus de comprimento: termos técnicos e específicos costumam ser mais longos;
          limitado a 15 caracteres para evitar tokens ruidosos.
        """
        stopwords = {
            "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "da", "do", "das", "dos",
            "e", "é", "em", "no", "na", "nos", "nas", "para", "por", "com", "sem", "que", "se",
            "ao", "aos", "à", "às", "como", "mais", "menos", "muito", "muita", "muitos", "muitas",
            "sobre", "entre", "ser", "ter", "foi", "são", "era", "sua", "seu", "suas", "seus",
            "este", "esta", "esse", "essa", "isto", "isso", "aquele", "aquela", "também", "já",
        }

        tokens = self.tokenizador.tokenizar(texto)
        total_tokens = max(1, len(tokens))

        # Conta frequência de cada candidato no texto atual (componente TF).
        contagem_texto: Dict[str, int] = {}
        for token in tokens:
            if len(token) <= 2 or token in stopwords:
                continue
            contagem_texto[token] = contagem_texto.get(token, 0) + 1

        if not contagem_texto:
            return []

        candidatos_unicos = list(contagem_texto.keys())

        # Estima frequência dos candidatos no corpus local usando os últimos 150 pares.
        # Verificação por substring é mais rápida que tokenizar cada exemplo novamente.
        exemplos_recentes = self.exemplos[-150:] if self.exemplos else []
        num_docs = max(1, len(exemplos_recentes))
        freq_corpus: Dict[str, int] = {}
        for exemplo in exemplos_recentes:
            texto_exemplo = exemplo.get("entrada", "").lower()
            for token in candidatos_unicos:
                if token in texto_exemplo:
                    freq_corpus[token] = freq_corpus.get(token, 0) + 1

        # Calcula pontuação composta: TF × IDF + bônus de comprimento.
        pontuacoes: Dict[str, float] = {}
        for token in candidatos_unicos:
            # TF com amortecimento logarítmico.
            tf = math.log(1 + contagem_texto[token]) / math.log(1 + total_tokens)

            # IDF: log((N+1) / (df+1)) — fórmula suavizada para evitar divisão por zero.
            df = freq_corpus.get(token, 0)
            idf = math.log((1 + num_docs) / (1 + df))

            # Bônus de comprimento normalizado a [0, 1].
            bonus_comprimento = min(len(token), 15) / 15.0

            pontuacoes[token] = (tf * idf) + (bonus_comprimento * 0.25)

        # Retorna os candidatos com maior pontuação, do mais ao menos relevante.
        candidatos_ordenados = sorted(candidatos_unicos, key=lambda t: -pontuacoes[t])
        return candidatos_ordenados[:limite]

    def _resumir_sentenca_para_entrada(self, sentenca: str) -> str:
        """Cria uma consulta curta a partir das palavras mais importantes da sentença."""
        palavras = self._palavras_importantes(sentenca, limite=6)
        if palavras:
            return " ".join(palavras)

        tokens = self.tokenizador.tokenizar(sentenca)
        return " ".join(tokens[:6]) if tokens else sentenca.strip()

    def _gerar_pares_do_conteudo(self, conteudo: str) -> List[Tuple[str, str]]:
        """Extrai pares pergunta-resposta automáticos a partir do texto informado."""
        texto = self._normalizar_texto(conteudo)
        if not texto:
            return []

        tokens = self.tokenizador.tokenizar(texto)
        if len(tokens) < 15:
            tema = " ".join(tokens[:3]).strip() or texto[:40].strip()
            return [
                (f"O que você sabe sobre {tema}?", texto),
                (tema, texto),
            ]

        pares: List[Tuple[str, str]] = []
        for sentenca in self._dividir_em_sentencas(texto):
            tokens_sentenca = self.tokenizador.tokenizar(sentenca)
            if not tokens_sentenca:
                continue
            entrada_resumida = self._resumir_sentenca_para_entrada(sentenca)
            if entrada_resumida:
                pares.append((entrada_resumida, sentenca))

        # Se nada útil foi extraído por sentença, cria fallback com o texto integral.
        if not pares:
            tema = " ".join(tokens[:3]).strip() or texto[:40].strip()
            pares.append((f"O que você sabe sobre {tema}?", texto))

        return pares

    def _buscar_conteudo_estudos(self, pergunta: str) -> str:
        """Retorna o conteúdo bruto mais relevante dos estudos para a pergunta dada."""
        palavras_busca = self._palavras_importantes(pergunta, limite=5)
        if not palavras_busca:
            return ""

        melhor_conteudo = ""
        melhor_pontuacao = 0

        for palavra in palavras_busca:
            resultado = self.memoria.buscar(palavra)
            for estudo in resultado.get("estudos", []):
                conteudo = self._normalizar_texto(estudo.get("conteudo", ""))
                if not conteudo:
                    continue

                conteudo_minusculo = conteudo.lower()
                pontuacao = sum(1 for termo in palavras_busca if termo.lower() in conteudo_minusculo)
                if pontuacao > melhor_pontuacao:
                    melhor_pontuacao = pontuacao
                    melhor_conteudo = conteudo

        return melhor_conteudo

    def _buscar_resposta_em_estudos(self, pergunta: str) -> str:
        """Procura conteúdo relevante nos estudos e retorna mensagem formatada."""
        conteudo = self._buscar_conteudo_estudos(pergunta)
        if conteudo:
            return f"Encontrei isso nos meus estudos: {conteudo}"
        return ""

    def gerar_resposta(self, pergunta: str) -> str:
        """
        Gera resposta com abordagem híbrida GPT-2 + recuperação por similaridade.

        Fluxo:
        1. Calcula similaridade cosseno da pergunta com pares conhecidos.
        2. Se confiança >= 0.85: usa resposta memorizada (alta confiança).
        3. Usa GPT-2 português com contexto dos estudos relevantes da memória.
        4. Fallback: busca formatada nos estudos registrados.
        5. Fallback final: melhor similaridade abaixo do limiar ou mensagem honesta.
        """
        ids = self.tokenizador.codificar(pergunta, expandir_vocab=False)
        self._garantir_dimensao_rede()
        tamanho = self.tokenizador.tamanho_vocab
        vetor_pergunta = self._vetor_bag_of_words_ids(ids, tamanho)

        # 1) Busca por similaridade nos pares conhecidos
        resposta, confianca, tema_mais_proximo = self._encontrar_resposta_similar(vetor_pergunta)

        # 2) Se confiança >= 0.85: usa diretamente a resposta memorizada
        if resposta and confianca >= 0.85:
            confianca_pct = int(round(confianca * 100))
            return f"ATHENA (confiança: {confianca_pct}%): {resposta}"

        # 3) Usa GPT-2 com contexto dos estudos relevantes da memória da ATHENA
        contexto = self._buscar_conteudo_estudos(pergunta)
        texto_gpt2 = self.motor.gerar_resposta(pergunta, contexto_athena=contexto or None)
        if texto_gpt2:
            return f"ATHENA (gerado): {texto_gpt2}"

        # 4) Tenta recuperar conteúdo relevante da memória de estudos
        resposta_estudo = self._buscar_resposta_em_estudos(pergunta)
        if resposta_estudo:
            return resposta_estudo

        # 5) Fallback: usa melhor resultado de similaridade (mesmo abaixo de 0.85)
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
        """Treina o Transformer em um par entrada-saída com cross-entropy loss."""
        self._iniciar_lote()
        try:
            # 1) Codifica entrada e saída (pode expandir vocabulário e o Transformer)
            ids_entrada = self.tokenizador.codificar(entrada_texto, expandir_vocab=True)
            ids_saida = self.tokenizador.codificar(saida_texto, expandir_vocab=True)

            # 2) Garante que o Transformer está sincronizado com o vocab atual
            self._garantir_dimensao_rede()

            # 3) Concatena entrada + saída como sequência LM contínua.
            # O Transformer aprende a prever cada próximo token dado o contexto anterior.
            ids_seq = ids_entrada + ids_saida

            ultima_loss = self.rede.treinar_sequencia(ids_seq, epocas=max(1, epocas))

            if registrar_exemplo:
                self.exemplos.append({"entrada": entrada_texto, "saida": saida_texto})
            return ultima_loss
        finally:
            self._finalizar_lote()

    def aprender_com_feedback(self, pergunta: str, resposta_correta: str) -> float:
        """Ajusta pesos imediatamente quando usuário marca resposta como ruim."""
        return self.treinar_par(pergunta, resposta_correta, epocas=35)

    def aprender_conteudo(self, conteudo: str, origem: str = "texto") -> float:
        """
        Ensina conteúdo gerando pares automáticos em vez de treinar o texto contra ele mesmo.

        Regras:
        - Conteúdos curtos viram pares diretos de pergunta-resposta.
        - Conteúdos longos geram pares por sentença com entradas resumidas.
        - Chunks de PDF também são salvos integralmente em estudos para busca futura.
        """
        texto = self._normalizar_texto(conteudo)
        if not texto:
            raise ValueError("Conteúdo vazio não pode ser aprendido.")

        pares = self._gerar_pares_do_conteudo(texto)
        if not pares:
            raise ValueError("Não foi possível extrair pares de aprendizado do conteúdo informado.")

        tokens = self.tokenizador.tokenizar(texto)
        if len(tokens) < 15:
            self.memoria.adicionar_fato(texto)

        if origem.lower() == "pdf":
            self.memoria.adicionar_estudo(texto)

        ultima_loss = 0.0
        for entrada, saida in pares:
            ultima_loss = self.treinar_par(entrada, saida, epocas=25)

        return ultima_loss

