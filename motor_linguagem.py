"""motor_linguagem.py — Motor de linguagem via Ollama (Mistral) para o sistema ATHENA.

Versão   : 4.0.0-ollama
Modelo   : mistral (executado localmente pelo Ollama)

Pré-requisito:
  O Ollama deve estar instalado e em execução (https://ollama.com).
  O modelo Mistral deve estar disponível: ollama pull mistral

Modo degradado:
  Se o Ollama não estiver acessível, gerar_resposta() retorna "" e o
  AprendizadoOnline usa automaticamente o sistema de fallback por similaridade.
"""

import requests
from typing import Optional

# Endpoint da API local do Ollama
OLLAMA_URL = "http://localhost:11434/api/generate"

# Modelo a ser usado pelo Ollama
MODELO = "mistral"


class MotorLinguagem:
    """
    Motor de linguagem baseado no Ollama com o modelo Mistral.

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

        # Testa conectividade com o Ollama ao inicializar
        try:
            resposta = requests.get("http://localhost:11434/api/tags", timeout=3)
            if resposta.status_code == 200:
                self.disponivel = True
                print("[ATHENA] Motor Ollama (Mistral): conectado com sucesso.")
            else:
                print(f"[ATHENA] Motor Ollama: resposta inesperada ({resposta.status_code}). Modo degradado ativado.")
        except requests.exceptions.RequestException:
            print("[ATHENA] Motor Ollama: servidor não encontrado em localhost:11434. Modo degradado ativado.")

    def gerar_resposta(
        self,
        pergunta: str,
        contexto_athena: Optional[str] = None,
        max_tokens: int = 200,
        temperatura: float = 0.7,
    ) -> str:
        """
        Gera resposta via Ollama com o modelo Mistral.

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

        # Monta o prompt com ou sem contexto da memória
        if contexto_athena and contexto_athena.strip():
            prompt = (
                f"Você é ATHENA, assistente pessoal de Gustavo Moreira Alves.\n"
                f"Lema: Scientia et Ratio. Responda de forma direta e natural em português.\n"
                f"Use o contexto abaixo para enriquecer sua resposta.\n\n"
                f"Contexto: {contexto_athena}\n\n"
                f"Usuário: {pergunta}\n"
                f"ATHENA:"
            )
        else:
            prompt = (
                f"Você é ATHENA, assistente pessoal de Gustavo Moreira Alves.\n"
                f"Lema: Scientia et Ratio. Responda de forma direta e natural em português.\n"
                f"Responda com base no seu conhecimento geral.\n\n"
                f"Usuário: {pergunta}\n"
                f"ATHENA:"
            )

        try:
            resposta = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODELO,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "num_predict": max_tokens,
                        "temperature": temperatura,
                    },
                },
                timeout=60,
            )
            resposta.raise_for_status()
            return resposta.json().get("response", "").strip()

        except Exception as erro:
            print(f"[ATHENA] Motor Ollama: erro na geração — {erro}")
            return ""
