"""Fixtures dos testes da ATHENA.

Garantias:
  - Nenhum teste toca no data/memoria.json real: cada teste roda numa pasta temporária
    (cwd) com uma memória sintética, e uma verificação de sessão confere que o arquivo real
    não mudou.
  - Nenhum teste depende do Ollama: requests.get/post do motor são substituídos.
  - Credenciais de teste vêm de variáveis de ambiente; o .env real não é usado
    (o load_dotenv não sobrescreve variáveis que já existem).
"""

import hashlib
import importlib
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

MEMORIA_REAL = RAIZ / "data" / "memoria.json"
USUARIO = "gustavo-teste"
SENHA = "senha-de-teste-123"
FORMATO_DATA = "%d/%m/%Y %H:%M:%S"


def _impressao_digital(caminho: Path):
    if not caminho.exists():
        return None
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


@pytest.fixture(scope="session", autouse=True)
def memoria_real_intocada():
    """Falha a sessão se o data/memoria.json real for alterado por qualquer teste."""
    antes = _impressao_digital(MEMORIA_REAL)
    yield
    assert _impressao_digital(MEMORIA_REAL) == antes, "Os testes alteraram o data/memoria.json real!"


def momento(horas_atras: float) -> str:
    return (datetime.now() - timedelta(hours=horas_atras)).strftime(FORMATO_DATA)


def memoria_sintetica() -> dict:
    return {
        "historico_conversas": [],
        "fatos": [],
        "preferencias": [],
        "padroes": [],
        "estudos": [],
    }


class RespostaFalsa:
    def __init__(self, conteudo: str, status_code: int = 200):
        self.status_code = status_code
        self._conteudo = conteudo

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return {"message": {"content": self._conteudo}}


class OllamaFalso:
    """Substitui o Ollama: registra as chamadas e devolve respostas programadas."""

    def __init__(self):
        self.chamadas_chat = []
        self.chamadas_extracao = []
        self.resposta_chat = "Resposta simulada da ATHENA."
        self.respostas_extracao = []   # str (conteúdo) ou Exception, consumidas em ordem

    def post(self, url, json=None, timeout=None):
        if json.get("format") == "json":
            self.chamadas_extracao.append(json)
            item = self.respostas_extracao.pop(0) if self.respostas_extracao else '{"fatos": []}'
            if callable(item):          # permite simular algo acontecendo durante a chamada
                item = item()
            if isinstance(item, Exception):
                raise item
            return RespostaFalsa(item)
        self.chamadas_chat.append(json)
        return RespostaFalsa(self.resposta_chat)

    @property
    def ultimo_sistema(self) -> str:
        return self.chamadas_chat[-1]["messages"][0]["content"]


@pytest.fixture
def arquivos_pessoais(tmp_path, monkeypatch):
    """Personalidade e fatos pessoais sintéticos (não lê os arquivos reais do Gustavo)."""
    import motor_linguagem

    pasta = tmp_path / "pessoais"
    pasta.mkdir()
    personalidade = pasta / "personalidade.md"
    sobre = pasta / "sobre_gustavo.md"
    perfil = pasta / "perfil_humano.md"
    personalidade.write_text("Você é a ATHENA de teste. Personalidade sintética.", encoding="utf-8")
    sobre.write_text("Gustavo estuda engenharia (fato sintético).", encoding="utf-8")
    perfil.write_text("Perfil humano sintético.", encoding="utf-8")
    monkeypatch.setattr(motor_linguagem, "ARQ_PERSONALIDADE", personalidade)
    monkeypatch.setattr(motor_linguagem, "ARQ_SOBRE_GUSTAVO", sobre)
    monkeypatch.setattr(motor_linguagem, "ARQ_PERFIL_HUMANO", perfil)
    return {"personalidade": personalidade, "sobre": sobre, "perfil": perfil}


@pytest.fixture
def criar_app(tmp_path, monkeypatch, arquivos_pessoais):
    """
    Fábrica: cria um servidor novo numa pasta temporária, com memória sintética e Ollama falso.

    Uso: srv, ollama = criar_app(memoria=..., env={...}, ollama_disponivel=True)
    """
    import motor_linguagem
    import requests

    def fabrica(memoria=None, env=None, ollama_disponivel=True):
        pasta = tmp_path / "app"
        (pasta / "data").mkdir(parents=True, exist_ok=True)
        (pasta / "data" / "memoria.json").write_text(
            json.dumps(memoria if memoria is not None else memoria_sintetica(), ensure_ascii=False),
            encoding="utf-8",
        )
        monkeypatch.chdir(pasta)

        variaveis = {
            "ATHENA_USUARIO": USUARIO,
            "ATHENA_SENHA": SENHA,
            "ATHENA_SENHA_HASH": "",
            "ATHENA_FLASK_SECRET": "segredo-so-para-testes-0123456789abcdef",
            "ATHENA_HOST": "",
        }
        variaveis.update(env or {})
        for chave, valor in variaveis.items():
            monkeypatch.setenv(chave, valor)

        # Sem Ollama: o teste de conexão do motor falha na hora; o chat usa o OllamaFalso.
        def get_falso(*_a, **_k):
            raise requests.exceptions.ConnectionError("Ollama desligado nos testes")

        ollama = OllamaFalso()
        monkeypatch.setattr(motor_linguagem.requests, "get", get_falso)
        monkeypatch.setattr(motor_linguagem.requests, "post", ollama.post)

        sys.modules.pop("servidor", None)
        srv = importlib.import_module("servidor")
        assert os.path.abspath(srv.MEMORIA.caminho_arquivo) != str(MEMORIA_REAL)
        srv.APRENDIZADO.motor.disponivel = ollama_disponivel
        return srv, ollama

    yield fabrica
    sys.modules.pop("servidor", None)


@pytest.fixture
def app_logado(criar_app):
    """Servidor padrão + cliente já autenticado."""
    srv, ollama = criar_app()
    cliente = srv.app.test_client()
    autenticar(srv, cliente)
    return srv, ollama, cliente


def autenticar(srv, cliente) -> None:
    """Marca a sessão do cliente como logada (com a versão das credenciais atuais)."""
    with cliente.session_transaction() as sessao:
        sessao["autenticado"] = True
        sessao["versao_credenciais"] = srv.VERSAO_CREDENCIAIS


def enviar(cliente, texto: str) -> dict:
    resposta = cliente.post("/mensagem", json={"mensagem": texto})
    return resposta.get_json()


def esperar_extracao(srv) -> None:
    srv.APRENDIZADO._fila_extracao.join()
