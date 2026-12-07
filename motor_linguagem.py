"""motor_linguagem.py — Motor de linguagem via Ollama para o sistema ATHENA.

Versão   : 4.1.0-ollama
Modelo   : gemma4:e4b (executado localmente pelo Ollama, GPU via Vulkan)
           Pode ser trocado sem mexer no código: ATHENA_MODELO=<modelo> no .env

Pré-requisito:
  O Ollama deve estar instalado e em execução (https://ollama.com).
  O modelo deve estar disponível: ollama pull gemma4:e4b

Modo degradado:
  Se o Ollama não estiver acessível, gerar_resposta() retorna "" e o
  AprendizadoOnline usa automaticamente o sistema de fallback por similaridade.

Mudanças da 4.1.0:
  - Usa /api/chat com mensagem de sistema (formato nativo de cada modelo)
  - Contexto da memória entra como referência opcional, não como verdade
  - Modo "pensar" desligado (respostas rápidas), contexto de 8192 tokens
  - Limite padrão de tokens maior (respostas não são mais cortadas no meio)
"""

import os
from typing import Optional

import requests

# Endpoints da API local do Ollama
OLLAMA_BASE = "http://localhost:11434"
OLLAMA_CHAT = f"{OLLAMA_BASE}/api/chat"

# Modelo a ser usado pelo Ollama (sobrescrevível pelo .env)
MODELO = os.getenv("ATHENA_MODELO", "gemma4:e4b")

# Tamanho da janela de contexto (cabe 100% na RX 6600 com o gemma4:e4b)
NUM_CTX = 8192

# Personalidade base da ATHENA (será expandida na etapa 4 do roteiro)
SISTEMA = (
    "Você é a ATHENA (Artificial Tactical Heuristic Engine for Networked Agents), "
    "assistente pessoal de Gustavo Moreira Alves. Lema: Scientia et Ratio.\n"
    "Gustavo é estudante de Engenharia de Produção na UFES e fundador da Alves Soluções em PCM. "
    "Neste contexto, PCM significa Planejamento e Controle da Manutenção.\n"
    "Regras:\n"
    "- Responda sempre em português do Brasil, de forma direta e natural.\n"
    "- Siga exatamente o formato e o tamanho que o usuário pedir.\n"
    "- Se não souber algo ou não tiver acesso a uma informação, diga isso claramente. Nunca invente "
    "normas, números, datas ou fatos."
)


class MotorLinguagem:
    """
    Motor de linguagem baseado no Ollama.

    Responsabilidades:
      - Verificar se o Ollama está em execução na inicialização
      - Gerar respostas contextualizadas com a personalidade da ATHENA

    Modo degradado:
      Se o Ollama não estiver acessível, self.disponivel será False e
      gerar_resposta() retornará "". O sistema híbrido do AprendizadoOnline
      usará o fallback por similaridade.
    """

    def __init__(self) -> None:
        # Indica se o Ollama está acessível; False ativa modo degradado
        self.disponivel: bool = False
        # Alguns modelos não aceitam o parâmetro "think"; detectado no primeiro uso
        self._suporta_think: bool = True

        # Testa conectividade com o Ollama ao inicializar
        try:
            resposta = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
            if resposta.status_code == 200:
                self.disponivel = True
                print(f"[ATHENA] Motor Ollama ({MODELO}): conectado com sucesso.")
            else:
                print(f"[ATHENA] Motor Ollama: resposta inesperada ({resposta.status_code}). Modo degradado ativado.")
        except requests.exceptions.RequestException:
            print("[ATHENA] Motor Ollama: servidor não encontrado em localhost:11434. Modo degradado ativado.")

    def gerar_resposta(
        self,
        pergunta: str,
        contexto_athena: Optional[str] = None,
        max_tokens: int = 1024,
        temperatura: float = 0.7,
    ) -> str:
        """
        Gera resposta via Ollama.

        Args:
            pergunta        : mensagem do usuário
            contexto_athena : fatos/estudos relevantes da memória da ATHENA
            max_tokens      : limite de tokens gerados
            temperatura     : criatividade (0 = determinístico, >1 = mais aleatório)

        Returns:
            Texto da resposta gerada, ou "" se o Ollama estiver indisponível.
        """
        if not self.disponivel:
            return ""

        sistema = SISTEMA
        if contexto_athena and contexto_athena.strip():
            sistema += (
                "\n\nTrechos da memória da ATHENA que podem ser úteis (use só o que for relevante "
                "para a pergunta; se algum trecho estiver errado ou contradizer conhecimento técnico "
                "consolidado, ignore-o e responda corretamente):\n"
                f"{contexto_athena.strip()}"
            )

        dados = {
            "model": MODELO,
            "messages": [
                {"role": "system", "content": sistema},
                {"role": "user", "content": pergunta},
            ],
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
