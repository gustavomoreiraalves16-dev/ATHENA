"""Montagem do contexto: mensagem de sistema, estudos, fatos, histórico e modo degradado."""

import time
from datetime import datetime

import motor_linguagem
from conftest import enviar, momento


def test_sistema_tem_personalidade_data_hora_e_fatos_pessoais(arquivos_pessoais):
    sistema = motor_linguagem.montar_sistema()
    assert sistema.startswith("Você é a ATHENA de teste.")
    assert "# Momento atual" in sistema and datetime.now().strftime("%d/%m/%Y") in sistema
    assert "# O que você sabe sobre o Gustavo\nGustavo estuda engenharia" in sistema
    assert "# Perfil pessoal do Gustavo\n" + motor_linguagem.DISCRICAO in sistema
    assert "aprendeu sobre o Gustavo nas conversas" not in sistema     # sem fatos, sem a seção


def test_sistema_usa_reserva_sem_personalidade(arquivos_pessoais):
    arquivos_pessoais["personalidade"].unlink()
    assert motor_linguagem.montar_sistema().startswith(motor_linguagem.SISTEMA_RESERVA)


def test_sistema_inclui_fatos_aprendidos_com_data_e_discricao(arquivos_pessoais):
    fatos = [{"id": "f001", "conteudo": "Gustavo começou estágio na Vale.", "data_hora": "05/12/2026 10:00:00"}]
    sistema = motor_linguagem.montar_sistema(fatos)
    assert "# O que você aprendeu sobre o Gustavo nas conversas\n" + motor_linguagem.DISCRICAO_FATOS in sistema
    assert "- (05/12/2026) Gustavo começou estágio na Vale." in sistema


def test_mensagens_incluem_historico_em_ordem_e_limitado():
    historico = [(f"p{i}", f"r{i}") for i in range(10)]
    msgs = motor_linguagem.MotorLinguagem._montar_mensagens("SIS", "atual", historico)
    assert msgs[0] == {"role": "system", "content": "SIS"}
    assert msgs[-1] == {"role": "user", "content": "atual"}
    conteudos = [m["content"] for m in msgs[1:-1]]
    assert conteudos[:2] == ["p4", "r4"] and conteudos[-2:] == ["p9", "r9"]
    assert len(conteudos) == 2 * motor_linguagem.MAX_TROCAS


def test_chat_envia_historico_fatos_e_estudo_ao_modelo(app_logado):
    srv, ollama, c = app_logado
    enviar(c, "!estudar O compressor C-12 da linha 3 usa óleo ISO VG 46 e troca a cada 2000 horas.")
    srv.MEMORIA.adicionar_fato("Gustavo é responsável pela linha 3.", fonte="usuario")

    enviar(c, "Bom dia, tudo certo por aí?")
    enviar(c, "Qual óleo vai no compressor C-12?")

    chamada = ollama.chamadas_chat[-1]
    sistema = chamada["messages"][0]["content"]
    assert "Trechos da memória da ATHENA" in sistema and "ISO VG 46" in sistema       # estudo virou contexto
    assert "Gustavo é responsável pela linha 3." in sistema                         # fato no sistema
    assert chamada["messages"][1] == {"role": "user", "content": "Bom dia, tudo certo por aí?"}   # histórico
    assert chamada["messages"][2]["role"] == "assistant"
    assert chamada["messages"][-1] == {"role": "user", "content": "Qual óleo vai no compressor C-12?"}


def test_pergunta_sem_relacao_nao_leva_estudo(app_logado):
    _, ollama, c = app_logado
    enviar(c, "!estudar O compressor C-12 usa óleo ISO VG 46.")
    enviar(c, "Me conta uma curiosidade sobre astronomia?")
    assert "Trechos da memória da ATHENA" not in ollama.ultimo_sistema


def test_modo_degradado_avisa_e_inclui_estudo(app_logado):
    srv, ollama, c = app_logado
    enviar(c, "!estudar O compressor C-12 usa óleo ISO VG 46.")
    srv.APRENDIZADO.motor.disponivel = False
    srv.APRENDIZADO.motor._ultima_tentativa = time.monotonic()   # sem tentativa de reconexão agora
    r = enviar(c, "Qual óleo do compressor C-12?")["resposta"]
    assert r.startswith("Estou sem acesso ao meu modelo de linguagem agora.")
    assert "Encontrei isso nos meus estudos: O compressor C-12 usa óleo ISO VG 46." in r
    r = enviar(c, "Me conta uma piada?")["resposta"]
    assert r == "Estou sem acesso ao meu modelo de linguagem agora. Verifique se o Ollama está rodando."
    assert ollama.chamadas_chat == []


def test_reconexao_limitada_a_30_segundos(app_logado, monkeypatch):
    srv, _, _ = app_logado
    motor = srv.APRENDIZADO.motor
    motor.disponivel = False
    chamadas = []

    class Ok:
        status_code = 200

    monkeypatch.setattr(motor_linguagem.requests, "get", lambda *a, **k: chamadas.append(1) or Ok())
    motor._ultima_tentativa = time.monotonic()
    motor._tentar_reconectar()
    assert chamadas == [] and motor.disponivel is False
    motor._ultima_tentativa -= motor_linguagem.INTERVALO_RECONEXAO + 1
    motor._tentar_reconectar()
    assert chamadas == [1] and motor.disponivel is True


def test_historico_recuperado_ao_iniciar(criar_app):
    from conftest import memoria_sintetica

    mem = memoria_sintetica()
    mem["historico_conversas"] = [
        {"data_hora": momento(30), "usuario": "antiga", "athena": "fora das 24 h", "feedback": "", "resposta_correta": ""},
        {"data_hora": momento(5), "usuario": "!status", "athena": "status", "feedback": "", "resposta_correta": ""},
        {"data_hora": momento(4), "usuario": "degradada",
         "athena": "Estou sem acesso ao meu modelo de linguagem agora. Verifique se o Ollama está rodando.",
         "feedback": "", "resposta_correta": ""},
        {"data_hora": momento(3), "usuario": "como vai?", "athena": "Bem.", "feedback": "", "resposta_correta": ""},
        {"data_hora": momento(3), "usuario": "como vai?", "athena": "Bem.", "feedback": "s", "resposta_correta": ""},
        {"data_hora": "data quebrada", "usuario": "x", "athena": "y", "feedback": "", "resposta_correta": ""},
    ] + [
        {"data_hora": momento(2 - i * 0.1), "usuario": f"p{i}", "athena": f"r{i}", "feedback": "", "resposta_correta": ""}
        for i in range(6)
    ]
    srv, _ = criar_app(memoria=mem)
    assert list(srv.APRENDIZADO._historico_recente) == [(f"p{i}", f"r{i}") for i in range(6)]

    mem["historico_conversas"] = mem["historico_conversas"][:6]
    srv, _ = criar_app(memoria=mem)
    assert list(srv.APRENDIZADO._historico_recente) == [("como vai?", "Bem.")]
