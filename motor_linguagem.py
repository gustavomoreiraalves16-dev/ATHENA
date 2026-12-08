"""motor_linguagem.py — Motor de linguagem via Ollama para o sistema ATHENA.

Versão   : 4.4.0-ollama
Modelo   : gemma4:e4b (executado localmente pelo Ollama, GPU via Vulkan)
           Pode ser trocado sem mexer no código: ATHENA_MODELO=<modelo> no .env

Pré-requisito:
  O Ollama deve estar instalado e em execução (https://ollama.com).
  O modelo deve estar disponível: ollama pull gemma4:e4b

Modo degradado:
  Se o Ollama não estiver acessível, gerar_resposta() retorna "" e o
  AprendizadoOnline responde avisando que o modelo está indisponível.
  A cada chamada em modo degradado, tenta reconectar (no máximo a cada 30 s).

Mudanças da 4.4.0:
  - Recebe as últimas trocas da conversa (historico) e manda junto ao modelo
  - Data e hora atuais entram na mensagem de sistema

Mudanças da 4.3.0:
  - Perfil humano lido de data/perfil_humano.md (privado), com regra de discrição

Mudanças da 4.2.0:
  - Personalidade lida de personalidade.md (versionado no Git)
  - Fatos sobre o Gustavo lidos de data/sobre_gustavo.md (privado, fora do Git)
  - Os arquivos são relidos a cada mensagem: editar não exige reiniciar o servidor

Mudanças da 4.1.0:
  - Usa /api/chat com mensagem de sistema (formato nativo de cada modelo)
  - Contexto da memória entra como referência opcional, não como verdade
  - Modo "pensar" desligado (respostas rápidas), contexto de 8192 tokens
  - Limite padrão de tokens maior (respostas não são mais cortadas no meio)
"""

import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()

# Pasta do projeto (onde está este arquivo)
PASTA_PROJETO = Path(__file__).resolve().parent

# Personalidade (pública, vai para o Git) e fatos pessoais (privados, em data/)
ARQ_PERSONALIDADE = PASTA_PROJETO / "personalidade.md"
ARQ_SOBRE_GUSTAVO = PASTA_PROJETO / "data" / "sobre_gustavo.md"
ARQ_PERFIL_HUMANO = PASTA_PROJETO / "data" / "perfil_humano.md"

# Regra de discrição aplicada ao perfil humano (informação sensível)
DISCRICAO = (
    "Use o perfil abaixo com discrição. Ele serve para você entender o Gustavo, não para ser citado. "
    "Não mencione medos, família, emoções, treino ou assuntos pessoais a menos que o Gustavo traga o "
    "assunto ou que isso seja diretamente relevante para o que ele pediu. Em perguntas técnicas ou de "
    "trabalho, responda só o que foi pedido."
)

# Endpoints da API local do Ollama
OLLAMA_BASE = "http://localhost:11434"
OLLAMA_CHAT = f"{OLLAMA_BASE}/api/chat"

# Modelo a ser usado pelo Ollama (sobrescrevível pelo .env)
MODELO = os.getenv("ATHENA_MODELO", "gemma4:e4b")

# Intervalo mínimo entre tentativas de reconexão ao Ollama em modo degradado (segundos)
INTERVALO_RECONEXAO = 30

# Tamanho da janela de contexto (cabe 100% na RX 6600 com o gemma4:e4b)
NUM_CTX = 8192

# Personalidade mínima, usada só se personalidade.md não existir
SISTEMA_RESERVA = (
    "Você é a ATHENA (Artificial Tactical Heuristic Engine for Networked Agents), "
    "assistente pessoal de Gustavo Moreira Alves. Lema: Scientia et Ratio (Conhecimento e Razão).\n"
    "Neste contexto, PCM significa Planejamento e Controle da Manutenção.\n"
    "Regras:\n"
    "- Responda sempre em português do Brasil, de forma direta e natural.\n"
    "- Siga exatamente o formato e o tamanho que o usuário pedir.\n"
    "- Se não souber algo ou não tiver acesso a uma informação, diga isso claramente. Nunca invente "
    "normas, números, datas ou fatos."
)


def _ler(arquivo: Path) -> str:
    """Lê um arquivo de texto UTF-8; devolve "" se não existir ou der erro."""
    try:
        return arquivo.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeDecodeError):
        return ""


DIAS_SEMANA = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira",
               "sexta-feira", "sábado", "domingo"]

# Quantas trocas anteriores da conversa vão junto com cada pergunta
# KEEP: repete o limite do aprendizado.py de propósito; protege quando outro módulo (ex.: voz)
# chamar o motor direto, sem passar pelo aprendizado.py.
MAX_TROCAS = 6


def montar_sistema() -> str:
    """Monta a mensagem de sistema: personalidade + data/hora + fatos sobre o Gustavo."""
    agora = datetime.now()
    partes = [
        _ler(ARQ_PERSONALIDADE) or SISTEMA_RESERVA,
        f"# Momento atual\nAgora é {DIAS_SEMANA[agora.weekday()]}, {agora:%d/%m/%Y}, {agora:%H:%M} "
        "(horário de Brasília). Use isso para datas, prazos, idades e saudações.",
    ]
    sobre = _ler(ARQ_SOBRE_GUSTAVO)
    if sobre:
        partes.append("# O que você sabe sobre o Gustavo\n" + sobre)
    perfil = _ler(ARQ_PERFIL_HUMANO)
    if perfil:
        partes.append("# Perfil pessoal do Gustavo\n" + DISCRICAO + "\n\n" + perfil)
    return "\n\n".join(partes)


class MotorLinguagem:
    """
    Motor de linguagem baseado no Ollama.

    Responsabilidades:
      - Verificar se o Ollama está em execução na inicialização
      - Gerar respostas contextualizadas com a personalidade da ATHENA

    Modo degradado:
      Se o Ollama não estiver acessível, self.disponivel será False e
      gerar_resposta() retornará "". O AprendizadoOnline avisa que o modelo
      está indisponível. gerar_resposta() tenta reconectar a cada 30 s no máximo.
    """

    def __init__(self) -> None:
        # Indica se o Ollama está acessível; False ativa modo degradado
        self.disponivel: bool = False
        # Alguns modelos não aceitam o parâmetro "think"; detectado no primeiro uso
        self._suporta_think: bool = True
        # Momento da última tentativa de conexão (limita as reconexões a uma a cada 30 s)
        self._ultima_tentativa: float = time.monotonic()

        # Testa conectividade com o Ollama ao inicializar
        try:
            resposta = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
            if resposta.status_code == 200:
                self.disponivel = True
                print(f"[ATHENA] Motor Ollama ({MODELO}): conectado com sucesso.")
                print(f"[ATHENA] Personalidade: {'personalidade.md' if ARQ_PERSONALIDADE.exists() else 'reserva interna'}"
                      f" | Fatos: {'sim' if ARQ_SOBRE_GUSTAVO.exists() else 'não'}"
                      f" | Perfil humano: {'sim' if ARQ_PERFIL_HUMANO.exists() else 'não'}")
            else:
                print(f"[ATHENA] Motor Ollama: resposta inesperada ({resposta.status_code}). Modo degradado ativado.")
        except requests.exceptions.RequestException:
            print("[ATHENA] Motor Ollama: servidor não encontrado em localhost:11434. Modo degradado ativado.")

    def _tentar_reconectar(self) -> None:
        """Em modo degradado, refaz o teste do /api/tags (no máximo uma vez a cada 30 s)."""
        agora = time.monotonic()
        if agora - self._ultima_tentativa < INTERVALO_RECONEXAO:
            return
        self._ultima_tentativa = agora
        try:
            resposta = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
            if resposta.status_code == 200:
                self.disponivel = True
                print(f"[ATHENA] Motor Ollama ({MODELO}): reconectado. Modo degradado desativado.")
        except requests.exceptions.RequestException:
            pass

    @staticmethod
    def _montar_mensagens(sistema: str, pergunta: str, historico: Optional[list]) -> list:
        """Sistema + últimas trocas da conversa + pergunta atual."""
        mensagens = [{"role": "system", "content": sistema}]
        for pergunta_ant, resposta_ant in (historico or [])[-MAX_TROCAS:]:
            mensagens.append({"role": "user", "content": str(pergunta_ant)})
            mensagens.append({"role": "assistant", "content": str(resposta_ant)})
        mensagens.append({"role": "user", "content": pergunta})
        return mensagens

    def gerar_resposta(
        self,
        pergunta: str,
        contexto_athena: Optional[str] = None,
        max_tokens: int = 1024,
        temperatura: float = 0.7,
        historico: Optional[list] = None,
    ) -> str:
        """
        Gera resposta via Ollama.

        Args:
            pergunta        : mensagem do usuário
            contexto_athena : fatos/estudos relevantes da memória da ATHENA
            max_tokens      : limite de tokens gerados
            temperatura     : criatividade (0 = determinístico, >1 = mais aleatório)
            historico       : lista de (pergunta, resposta) das últimas trocas da conversa

        Returns:
            Texto da resposta gerada, ou "" se o Ollama estiver indisponível.
        """
        if not self.disponivel:
            self._tentar_reconectar()
            if not self.disponivel:
                return ""

        sistema = montar_sistema()
        if contexto_athena and contexto_athena.strip():
            sistema += (
                "\n\nTrechos da memória da ATHENA que podem ser úteis (use só o que for relevante "
                "para a pergunta; se algum trecho estiver errado ou contradizer conhecimento técnico "
                "consolidado, ignore-o e responda corretamente):\n"
                f"{contexto_athena.strip()}"
            )

        dados = {
            "model": MODELO,
            "messages": self._montar_mensagens(sistema, pergunta, historico),
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperatura,
                "num_ctx": NUM_CTX,
            },
        }
        if self._suporta_think:
            dados["think"] = False

        try:
            resposta = requests.post(OLLAMA_CHAT, json=dados, timeout=120)
            if resposta.status_code == 400 and "think" in dados:
                # Modelo sem suporte a "think": tenta de novo sem o parâmetro
                self._suporta_think = False
                dados.pop("think")
                resposta = requests.post(OLLAMA_CHAT, json=dados, timeout=120)
            resposta.raise_for_status()
            return resposta.json().get("message", {}).get("content", "").strip()

        except Exception as erro:
            print(f"[ATHENA] Motor Ollama: erro na geração — {erro}")
            return ""
