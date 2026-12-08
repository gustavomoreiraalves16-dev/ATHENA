"""Extração de fatos (memória de longo prazo) com o Ollama simulado."""

import json
import time

import motor_linguagem
from conftest import enviar, esperar_extracao


def fatos(srv):
    return srv.MEMORIA.fatos_recentes(1000)


def test_extracao_salva_fato_com_id_e_fonte(app_logado):
    srv, ollama, c = app_logado
    ollama.respostas_extracao.append('{"fatos": [{"fato": "Gustavo começou estágio de PCM na Vale.", "substitui": null}]}')
    enviar(c, "Comecei um estágio de PCM na Vale!")
    esperar_extracao(srv)
    f = fatos(srv)
    assert len(f) == 1
    assert f[0]["id"] == "f001" and f[0]["fonte"] == "conversa" and "Vale" in f[0]["conteudo"]
    assert srv.MEMORIA.dados["proximo_id_fato"] == 2


def test_chamada_de_extracao_usa_json_think_false_temperatura_e_num_ctx(app_logado):
    srv, ollama, c = app_logado
    enviar(c, "Comecei a treinar musculação às 6h.")
    esperar_extracao(srv)
    chamada = ollama.chamadas_extracao[-1]
    assert chamada["format"] == "json" and chamada["think"] is False
    assert chamada["options"]["temperature"] == 0.2
    assert chamada["options"]["num_ctx"] == motor_linguagem.NUM_CTX
    assert chamada["model"] == motor_linguagem.MODELO


def test_so_a_athena_fala_de_mim_nada_e_guardado(app_logado):
    """
    A resposta da ATHENA traz uma "informação" sobre o Gustavo que ele não disse.
    O prompt deve deixar a mensagem dele como única fonte (regra dura) e, quando o modelo
    segue a regra e devolve lista vazia, nada é salvo.
    """
    srv, ollama, c = app_logado
    ollama.resposta_chat = "Claro! Você é muito determinado e adora maratonas, então um relógio esportivo é ótimo."
    ollama.respostas_extracao.append('{"fatos": []}')
    enviar(c, "Me sugere um presente para o dia dos pais?")
    esperar_extracao(srv)

    assert fatos(srv) == []
    instrucoes = ollama.chamadas_extracao[-1]["messages"][0]["content"]
    conteudo = ollama.chamadas_extracao[-1]["messages"][1]["content"]
    assert "REGRA DURA" in instrucoes and "NUNCA é fonte de fato" in instrucoes
    assert 'a ATHENA diz "você é muito determinado"' in instrucoes
    # A fala da ATHENA aparece só na seção de contexto, depois da mensagem do Gustavo.
    secao_gustavo = conteudo.split("# MENSAGEM DO GUSTAVO (única fonte de fatos)\n")[1].split("\n\n# RESPOSTA DA ATHENA")[0]
    assert secao_gustavo == "Me sugere um presente para o dia dos pais?"
    assert "# RESPOSTA DA ATHENA (só contexto; NUNCA é fonte de fato)\nClaro! Você é muito determinado" in conteudo


def test_prompt_leva_fatos_guardados_e_o_que_ja_sabe(app_logado):
    srv, ollama, c = app_logado
    srv.MEMORIA.adicionar_fato("Gustavo torce para o Flamengo.", fonte="usuario")
    enviar(c, "Hoje o treino foi pesado demais.")
    esperar_extracao(srv)
    conteudo = ollama.chamadas_extracao[-1]["messages"][1]["content"]
    assert "- f001: Gustavo torce para o Flamengo." in conteudo
    assert "Gustavo estuda engenharia (fato sintético)." in conteudo     # sobre_gustavo.md
    assert "Perfil humano sintético." in conteudo                        # perfil_humano.md


def test_substituicao_remove_o_antigo_e_nao_reaproveita_id(app_logado):
    srv, ollama, c = app_logado
    ollama.respostas_extracao += [
        '{"fatos": [{"fato": "Gustavo estagia na Vale.", "substitui": null}]}',
        '{"fatos": [{"fato": "Gustavo saiu da Vale e estagia na ArcelorMittal.", "substitui": "f001"}]}',
    ]
    enviar(c, "Estou estagiando na Vale.")
    esperar_extracao(srv)
    enviar(c, "Saí da Vale e agora estagio na ArcelorMittal.")
    esperar_extracao(srv)
    f = fatos(srv)
    assert [x["id"] for x in f] == ["f002"] and "ArcelorMittal" in f[0]["conteudo"]


def test_validacao_descarta_lixo_duplicata_e_id_inexistente(app_logado):
    srv, ollama, c = app_logado
    srv.MEMORIA.adicionar_fato("Gustavo torce para o Flamengo.", fonte="usuario")
    ollama.respostas_extracao.append(json.dumps({"fatos": [
        {"fato": "gustavo torce para o flamengo", "substitui": None},       # duplicata
        {"fato": "Gustavo quer fazer mestrado.", "substitui": "f999"},       # id inexistente -> só adiciona
        {"fato": "Gustavo quer fazer mestrado.", "substitui": None},         # repetido na mesma resposta
        {"fato": "", "substitui": None},
        {"fato": "x" * 400, "substitui": None},
        "não é dict",
    ]}))
    enviar(c, "Penso em fazer mestrado depois da graduação.")
    esperar_extracao(srv)
    assert [x["conteudo"] for x in fatos(srv)] == ["Gustavo torce para o Flamengo.", "Gustavo quer fazer mestrado."]


def test_falhas_da_extracao_nao_quebram_o_chat(app_logado):
    srv, ollama, c = app_logado
    ollama.respostas_extracao += ["isto não é json", ConnectionError("Ollama caiu"), '{"outra": 1}', '[1, 2]']
    for i in range(4):
        r = enviar(c, f"Mensagem número {i} com algumas palavras")
        assert r["resposta"] == "Resposta simulada da ATHENA."
    esperar_extracao(srv)
    assert fatos(srv) == []
    assert len(srv.MEMORIA.dados["historico_conversas"]) == 4


def test_mensagem_de_uma_palavra_e_degradado_nao_geram_extracao(app_logado):
    srv, ollama, c = app_logado
    enviar(c, "oi")
    enviar(c, "Valeu!")
    esperar_extracao(srv)
    assert ollama.chamadas_extracao == []

    srv.APRENDIZADO.motor.disponivel = False
    srv.APRENDIZADO.motor._ultima_tentativa = time.monotonic()
    enviar(c, "Comecei um estágio novo hoje na Vale")
    esperar_extracao(srv)
    assert ollama.chamadas_extracao == []


def test_extracao_nao_atrasa_a_resposta(app_logado):
    srv, ollama, c = app_logado
    original = ollama.post

    def post_lento(url, json=None, timeout=None):
        if json.get("format") == "json":
            time.sleep(1.5)
        return original(url, json=json, timeout=timeout)

    srv_motor = motor_linguagem.requests
    antigo = srv_motor.post
    srv_motor.post = post_lento
    try:
        inicio = time.monotonic()
        enviar(c, "Comecei a correr todo domingo de manhã.")
        assert time.monotonic() - inicio < 1.0
        esperar_extracao(srv)
    finally:
        srv_motor.post = antigo


def test_memoria_grava_de_forma_atomica_e_valida(app_logado):
    srv, ollama, c = app_logado
    ollama.respostas_extracao.append('{"fatos": [{"fato": "Gustavo mora em Vitória.", "substitui": null}]}')
    enviar(c, "Me mudei para Vitória este mês.")
    esperar_extracao(srv)
    import os
    caminho = srv.MEMORIA.caminho_arquivo
    assert not os.path.exists(caminho + ".tmp")
    with open(caminho, encoding="utf-8") as arquivo:
        dados = json.load(arquivo)
    assert dados["fatos"][0]["conteudo"] == "Gustavo mora em Vitória." and dados["proximo_id_fato"] == 2


def test_desejo_nao_vira_fato(app_logado):
    """
    "No futuro quero ter esposa, filhos..." não pode virar "Gustavo tem uma família...".
    O prompt traz a regra e o exemplo; quando o modelo escreve como desejo, é isso que fica salvo.
    """
    srv, ollama, c = app_logado
    ollama.respostas_extracao.append(
        '{"fatos": [{"fato": "Gustavo sonha em ter esposa, filhos, netos e bisnetos.", "substitui": null}]}')
    enviar(c, "No futuro eu quero ter esposa, filhos, netos e bisnetos.")
    esperar_extracao(srv)

    instrucoes = ollama.chamadas_extracao[-1]["messages"][0]["content"]
    assert "DESEJO NÃO É FATO" in instrucoes
    assert "QUER, PLANEJA, SONHA ou TEME" in instrucoes
    assert 'CERTO: "Gustavo sonha em ter esposa, filhos, netos e bisnetos."' in instrucoes
    assert 'ERRADO: "Gustavo tem uma família que inclui esposa, filhos, netos e bisnetos."' in instrucoes
    assert [f["conteudo"] for f in fatos(srv)] == ["Gustavo sonha em ter esposa, filhos, netos e bisnetos."]
