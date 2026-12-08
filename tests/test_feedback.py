"""Feedback ("Boa resposta" / "Corrigir") atualiza a troca gravada, sem duplicar."""

from conftest import enviar


def _conversa(app_logado, pergunta="Qual a diferença entre MTBF e MTTR?"):
    srv, ollama, c = app_logado
    ollama.resposta_chat = "MTBF é o tempo entre falhas; MTTR é o tempo de reparo."
    resposta = enviar(c, pergunta)["resposta"]
    return srv, c, pergunta, resposta


def test_toda_troca_normal_e_gravada(app_logado):
    srv, _, pergunta, resposta = _conversa(app_logado)
    hist = srv.MEMORIA.dados["historico_conversas"]
    assert len(hist) == 1
    assert hist[0]["usuario"] == pergunta and hist[0]["athena"] == resposta and hist[0]["feedback"] == ""


def test_boa_resposta_atualiza_sem_duplicar(app_logado):
    srv, c, pergunta, resposta = _conversa(app_logado)
    r = c.post("/feedback", json={"mensagem": pergunta, "resposta": resposta, "aprovado": True})
    assert r.get_json() == {"status": "ok", "acao": "feedback_positivo"}
    hist = srv.MEMORIA.dados["historico_conversas"]
    assert len(hist) == 1 and hist[0]["feedback"] == "s"


def test_corrigir_atualiza_a_mesma_entrada(app_logado):
    srv, c, pergunta, resposta = _conversa(app_logado)
    c.post("/feedback", json={"mensagem": pergunta, "resposta": resposta, "aprovado": True})
    r = c.post("/feedback", json={"mensagem": pergunta, "resposta": resposta,
                                  "correta": "MTBF: tempo médio entre falhas.", "aprovado": False})
    assert r.get_json()["acao"] == "correcao_registrada"
    hist = srv.MEMORIA.dados["historico_conversas"]
    assert len(hist) == 1
    assert hist[0]["feedback"] == "n" and hist[0]["resposta_correta"] == "MTBF: tempo médio entre falhas."
    assert srv.MEMORIA.dados["padroes"][-1]["conteudo"].startswith("Correção recebida via web")


def test_feedback_atualiza_a_ultima_ocorrencia_da_mesma_troca(app_logado):
    srv, c, pergunta, resposta = _conversa(app_logado)
    enviar(c, pergunta)   # mesma pergunta e mesma resposta simulada, duas vezes
    c.post("/feedback", json={"mensagem": pergunta, "resposta": resposta, "aprovado": True})
    hist = srv.MEMORIA.dados["historico_conversas"]
    assert [h["feedback"] for h in hist] == ["", "s"]


def test_feedback_sem_troca_correspondente_cria_entrada(app_logado):
    srv, _, c = app_logado
    c.post("/feedback", json={"mensagem": "pergunta antiga", "resposta": "resposta antiga", "aprovado": True})
    hist = srv.MEMORIA.dados["historico_conversas"]
    assert len(hist) == 1 and hist[0]["feedback"] == "s"


def test_corrigir_sem_texto_e_recusado(app_logado):
    _, _, c = app_logado
    r = c.post("/feedback", json={"mensagem": "x", "resposta": "y", "aprovado": False})
    assert r.status_code == 400
    assert c.post("/feedback", json={"aprovado": True}).status_code == 400
