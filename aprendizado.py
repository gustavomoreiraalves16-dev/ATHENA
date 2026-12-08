"""aprendizado.py — camada entre o servidor e o motor de linguagem da ATHENA.

Responsabilidades:
  - Gerar respostas pelo modelo de linguagem (motor_linguagem.py, via Ollama),
    com as últimas trocas da conversa e os trechos de estudos relevantes como contexto.
  - Buscar nos estudos salvos em data/memoria.json o trecho mais relevante para a pergunta.
  - Memória de longo prazo: depois de cada resposta do modelo, uma thread em segundo plano
    pede ao motor os fatos duradouros da troca e os salva em "fatos" (fonte "conversa").
    Os fatos mais recentes entram como contexto em toda resposta.
  - Continuidade: ao iniciar, recupera as últimas trocas das últimas 24 horas.

Modo degradado (Ollama fora do ar):
  Responde uma mensagem clara avisando que o modelo está indisponível e, se houver,
  inclui o trecho de estudo encontrado. Nada é inventado.
"""

import math
import queue
import re
import threading
from collections import deque
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from memoria import MemoriaAthena, normalizar_fato
from motor_linguagem import MotorLinguagem

# Quantas trocas anteriores da conversa ficam guardadas para dar contexto ao modelo
MAX_TROCAS_HISTORICO = 6

# Quantos fatos aprendidos (os mais recentes) vão no contexto e na extração (num_ctx 8192)
MAX_FATOS_CONTEXTO = 60

# Tamanho máximo de um fato aceito da extração (caracteres)
MAX_TAMANHO_FATO = 300

# Só recupera do memoria.json as trocas mais novas que isso ao iniciar
JANELA_HISTORICO = timedelta(hours=24)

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
        self._carregar_historico_recente()

        # Fila e thread única da extração de fatos (nunca roda em paralelo consigo mesma)
        self._fila_extracao: "queue.Queue[tuple]" = queue.Queue()
        threading.Thread(target=self._trabalhador_extracao, name="athena-memoria", daemon=True).start()

    def _carregar_historico_recente(self) -> None:
        """
        Recupera do memoria.json as últimas trocas das últimas 24 horas.

        Ignora comandos ("!..."), respostas do modo degradado e duplicatas antigas de feedback
        (troca idêntica à anterior).
        """
        limite = datetime.now() - JANELA_HISTORICO
        trocas: List[tuple] = []
        with self.memoria.lock:
            conversas = list(self.memoria.dados.get("historico_conversas", []))

        for item in conversas:
            pergunta = str(item.get("usuario", "")).strip()
            resposta = str(item.get("athena", "")).strip()
            if not pergunta or not resposta or pergunta.startswith("!"):
                continue
            if resposta.startswith(MENSAGEM_SEM_MODELO):
                continue
            try:
                momento = datetime.strptime(str(item.get("data_hora", "")), "%d/%m/%Y %H:%M:%S")
            except ValueError:
                continue
            if momento < limite:
                continue
            if trocas and trocas[-1] == (pergunta, resposta[:1500]):
                continue
            trocas.append((pergunta, resposta[:1500]))

        self._historico_recente.extend(trocas[-MAX_TROCAS_HISTORICO:])
        if trocas:
            print(f"[ATHENA] Conversa recente recuperada: {min(len(trocas), MAX_TROCAS_HISTORICO)} troca(s) das últimas 24 h.")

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
            fatos=self.memoria.fatos_recentes(MAX_FATOS_CONTEXTO),
        )
        if texto:
            # Guarda a troca (resposta encurtada para não estourar o contexto)
            self._historico_recente.append((pergunta, texto[:1500]))
            self.agendar_extracao(pergunta, texto)
            return texto

        if contexto:
            return f"{MENSAGEM_SEM_MODELO}\n\nEncontrei isso nos meus estudos: {contexto}"
        return MENSAGEM_SEM_MODELO

    # ------------------------------------------------------------------
    # Memória de longo prazo (fatos aprendidos nas conversas)
    # ------------------------------------------------------------------

    def agendar_extracao(self, pergunta: str, resposta: str) -> None:
        """Coloca a troca na fila de extração; não bloqueia a resposta ao usuário."""
        # Mensagens de uma palavra só ("oi", "valeu") não trazem fatos: poupa uma chamada ao modelo.
        if len(tokenizar(pergunta)) < 2:
            return
        self._fila_extracao.put((pergunta, resposta))

    def _trabalhador_extracao(self) -> None:
        """Thread única: processa a fila de extração uma troca por vez. Nunca derruba o chat."""
        while True:
            pergunta, resposta = self._fila_extracao.get()
            try:
                self.processar_extracao(pergunta, resposta)
            except Exception as erro:
                print(f"[ATHENA] Memória: erro inesperado na extração ({erro.__class__.__name__}: {erro}).")
            finally:
                self._fila_extracao.task_done()

    def processar_extracao(self, pergunta: str, resposta: str) -> int:
        """
        Pede ao motor os fatos da troca, valida e salva. Retorna quantos fatos foram salvos.

        Validação: texto não vazio e com até MAX_TAMANHO_FATO caracteres; "substitui" com id
        inexistente vira null; fato igual a um já guardado (ou repetido na mesma resposta) é descartado.
        Fatos ensinados pelo Gustavo (!lembrar, fonte "usuario") nunca são apagados pela extração.
        Fato esquecido (!esquecer) enquanto o modelo trabalhava não volta.
        """
        geracao_inicial = self.memoria.geracao_remocoes
        existentes = self.memoria.fatos_recentes(MAX_FATOS_CONTEXTO)
        sugeridos = self.motor.extrair_fatos(pergunta, resposta, existentes)
        if not sugeridos:
            return 0

        with self.memoria.lock:
            atuais = self.memoria.fatos_recentes(len(self.memoria.dados["fatos"]))
            fonte_por_id = {str(f.get("id", "")).lower(): f.get("fonte") for f in atuais}
            textos_existentes = {normalizar_fato(f.get("conteudo", "")) for f in atuais}
            esquecidos = self.memoria.removidos_desde(geracao_inicial)

            salvos = 0
            for item in sugeridos:
                if not isinstance(item, dict):
                    continue
                texto = " ".join(str(item.get("fato") or "").split())
                if not texto or len(texto) > MAX_TAMANHO_FATO:
                    continue
                chave = normalizar_fato(texto)
                if chave in textos_existentes or chave in esquecidos:
                    continue

                substitui: Optional[str] = item.get("substitui")
                alvo = substitui.strip().lower() if isinstance(substitui, str) else ""
                # Só substitui fatos aprendidos em conversa; os do !lembrar ficam.
                if alvo in fonte_por_id and fonte_por_id[alvo] != "usuario":
                    self.memoria.remover_fato(alvo)
                    fonte_por_id.pop(alvo, None)

                self.memoria.adicionar_fato(texto, fonte="conversa")
                textos_existentes.add(chave)
                salvos += 1

            if salvos:
                self.memoria.salvar()

        if salvos:
            print(f"[ATHENA] Memória: aprendi {salvos} fato(s).")
        return salvos
