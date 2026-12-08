"""aprendizado.py — camada entre o servidor e o motor de linguagem da ATHENA.

Responsabilidades:
  - Gerar respostas pelo modelo de linguagem (motor_linguagem.py, via Ollama),
    com as últimas trocas da conversa e os trechos de estudos relevantes como contexto.
  - Buscar nos estudos salvos em data/memoria.json o trecho mais relevante para a pergunta.

Modo degradado (Ollama fora do ar):
  Responde uma mensagem clara avisando que o modelo está indisponível e, se houver,
  inclui o trecho de estudo encontrado. Nada é inventado.
"""

import math
import re
from collections import deque
from typing import Dict, List

from memoria import MemoriaAthena
from motor_linguagem import MotorLinguagem

# Quantas trocas anteriores da conversa ficam guardadas para dar contexto ao modelo
MAX_TROCAS_HISTORICO = 6

# Resposta usada quando o modelo de linguagem não está acessível
MENSAGEM_SEM_MODELO = (
    "Estou sem acesso ao meu modelo de linguagem agora. Verifique se o Ollama está rodando."
)

# Palavras muito comuns, ignoradas na busca por estudos
STOPWORDS = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "da", "do", "das", "dos",
    "e", "é", "em", "no", "na", "nos", "nas", "para", "por", "com", "sem", "que", "se",
    "ao", "aos", "à", "às", "como", "mais", "menos", "muito", "muita", "muitos", "muitas",
    "sobre", "entre", "ser", "ter", "foi", "são", "era", "sua", "seu", "suas", "seus",
    "este", "esta", "esse", "essa", "isto", "isso", "aquele", "aquela", "também", "já",
}


def tokenizar(texto: str) -> List[str]:
    """Separa o texto em palavras minúsculas (letras acentuadas, números e apóstrofos)."""
    if not texto:
        return []
    return re.findall(r"[a-zA-ZÀ-ÖØ-öø-ÿ0-9']+", texto.lower())


class AprendizadoOnline:
    """Gera respostas pelo motor de linguagem usando a memória (estudos) como contexto."""

    def __init__(self, memoria: MemoriaAthena) -> None:
        self.memoria = memoria
        self.motor = MotorLinguagem()
        # Últimas trocas (pergunta, resposta) enviadas ao modelo como contexto da conversa
        self._historico_recente: deque = deque(maxlen=MAX_TROCAS_HISTORICO)

    @staticmethod
    def _normalizar_texto(texto: str) -> str:
        """Limpa espaços excedentes."""
        return " ".join((texto or "").strip().split())

    def _palavras_importantes(self, texto: str, limite: int = 6) -> List[str]:
        """
        Seleciona as palavras mais informativas do texto (pontuação TF-IDF aproximada).

        - TF: frequência da palavra no texto, com amortecimento logarítmico.
        - IDF aproximada: calculada contra os últimos 150 estudos; palavras raras
          nos estudos recebem peso maior.
        - Bônus de comprimento: termos técnicos costumam ser mais longos (limite de 15 letras).
        """
        tokens = tokenizar(texto)
        total_tokens = max(1, len(tokens))

        contagem_texto: Dict[str, int] = {}
        for token in tokens:
            if len(token) <= 2 or token in STOPWORDS:
                continue
            contagem_texto[token] = contagem_texto.get(token, 0) + 1

        if not contagem_texto:
            return []

        candidatos = list(contagem_texto.keys())

        estudos_recentes = self.memoria.dados.get("estudos", [])[-150:]
        num_docs = max(1, len(estudos_recentes))
        freq_corpus: Dict[str, int] = {}
        for estudo in estudos_recentes:
            texto_estudo = str(estudo.get("conteudo", "")).lower()
            for token in candidatos:
                if token in texto_estudo:
                    freq_corpus[token] = freq_corpus.get(token, 0) + 1

        pontuacoes: Dict[str, float] = {}
        for token in candidatos:
            tf = math.log(1 + contagem_texto[token]) / math.log(1 + total_tokens)
            idf = math.log((1 + num_docs) / (1 + freq_corpus.get(token, 0)))
            bonus_comprimento = min(len(token), 15) / 15.0
            pontuacoes[token] = (tf * idf) + (bonus_comprimento * 0.25)

        return sorted(candidatos, key=lambda t: -pontuacoes[t])[:limite]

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

    def gerar_resposta(self, pergunta: str) -> str:
        """
        Gera a resposta da ATHENA.

        1. Caminho principal: o motor de linguagem responde com a personalidade, os fatos
           do Gustavo, as últimas trocas da conversa e o trecho de estudo relevante.
           O motor tenta reconectar ao Ollama sozinho se ele estava fora do ar.
        2. Modo degradado: aviso claro de que o modelo está indisponível, com o trecho
           de estudo encontrado, se houver.
        As respostas saem sem prefixo, para não sujar a memória ao receber feedback.
        """
        contexto = self._buscar_conteudo_estudos(pergunta)

        texto = self.motor.gerar_resposta(
            pergunta,
            contexto_athena=contexto or None,
            historico=list(self._historico_recente),
        )
        if texto:
            # Guarda a troca (resposta encurtada para não estourar o contexto)
            self._historico_recente.append((pergunta, texto[:1500]))
            return texto

        if contexto:
            return f"{MENSAGEM_SEM_MODELO}\n\nEncontrei isso nos meus estudos: {contexto}"
        return MENSAGEM_SEM_MODELO
