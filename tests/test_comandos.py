"""Comandos do chat: !status, !estudar (e sinônimos), !memorias, !esquecer, !lembrar."""

import io
import time

import pytest

from conftest import autenticar, enviar


def test_status(app_logado):
    srv, _, c = app_logado
    srv.MEMORIA.adicionar_fato("Gustavo gosta de café.", fonte="usuario")
    r = enviar(c, "!status")
    assert r["eh_comando"] is True
    texto = r["resposta"]
    for trecho in ("Versão: 4.4", "Modelo:", "Ollama conectado: sim", "Estudos: 0", "Fatos guardados: 1",
                   "Conversas registradas: 0", "Feedbacks: 0 bons, 0 corrigidos"):
        assert trecho in texto


@pytest.mark.parametrize("comando", ["!estudar", "!aprender", "!treinar"])
def test_estudar_e_sinonimos_salvam_estudo(app_logado, comando):
    srv, _, c = app_logado
    r = enviar(c, f"{comando} A termografia detecta pontos quentes em painéis elétricos.")
    assert r["resposta"] == "Estudo registrado: 1 trecho salvo na memória."
    estudos = srv.MEMORIA.dados["estudos"]
    assert len(estudos) == 1 and "termografia" in estudos[0]["conteudo"]


def test_estudar_texto_longo_vira_varios_trechos(app_logado):
    srv, _, c = app_logado
    frase = "Esta é uma frase de teste com exatamente dez palavras aqui. "
    r = enviar(c, "!estudar " + frase * 25)
    assert "trechos salvos" in r["resposta"]
    assert len(srv.MEMORIA.dados["estudos"]) >= 2


def test_estudar_vazio_mostra_uso(app_logado):
    _, _, c = app_logado
    assert enviar(c, "!estudar")["resposta"] == "Use o formato !estudar [texto]."


def test_lembrar_memorias_esquecer(app_logado):
    srv, _, c = app_logado
    assert enviar(c, "!memorias")["resposta"] == "Ainda não guardei nenhum fato sobre você."

    r = enviar(c, "!lembrar   Gustavo   torce para o Flamengo.")
    assert r["resposta"] == "Guardado como `f001`: Gustavo torce para o Flamengo."
    fato = srv.MEMORIA.fatos_recentes(10)[0]
    assert fato["fonte"] == "usuario" and fato["id"] == "f001"
    enviar(c, "!lembrar Gustavo prefere respostas diretas.")

    lista = enviar(c, "!memórias")["resposta"]    # com acento também funciona
    assert "1. `f001`" in lista and "2. `f002`" in lista
    assert time.strftime("%d/%m/%Y") in lista and "Flamengo" in lista

    assert enviar(c, "!esquecer f001")["resposta"] == "Pronto, esqueci o fato `f001`."
    assert [f["id"] for f in srv.MEMORIA.fatos_recentes(10)] == ["f002"]
    assert enviar(c, "!esquecer f001")["resposta"].startswith("Não encontrei")
    assert enviar(c, "!esquecer")["resposta"].startswith("Use o formato")
    assert enviar(c, "!lembrar")["resposta"].startswith("Use o formato")

    # Gravou no arquivo (da pasta temporária)
    srv.MEMORIA.carregar()
    assert [f["id"] for f in srv.MEMORIA.dados["fatos"]] == ["f002"]


def test_id_de_fato_esquecido_nunca_volta_mesmo_apos_reiniciar(criar_app):
    srv, _ = criar_app()
    c = srv.app.test_client()
    autenticar(srv, c)
    enviar(c, "!lembrar fato um")
    enviar(c, "!lembrar fato dois")
    enviar(c, "!esquecer f002")

    from memoria import MemoriaAthena
    reiniciada = MemoriaAthena(srv.MEMORIA.caminho_arquivo)
    reiniciada.carregar()
    assert reiniciada.adicionar_fato("fato três") == "f003"


def test_comandos_nao_entram_no_historico(app_logado):
    srv, _, c = app_logado
    for comando in ("!status", "!memorias", "!lembrar x y", "!estudar abc def"):
        enviar(c, comando)
    assert srv.MEMORIA.dados["historico_conversas"] == []


def test_upload_txt_vira_estudo(app_logado):
    srv, _, c = app_logado
    conteudo = "Lubrificação correta reduz o desgaste de rolamentos.".encode("utf-8")
    r = c.post("/treinar-arquivo", data={"arquivo": (io.BytesIO(conteudo), "notas.txt")},
               content_type="multipart/form-data")
    assert r.status_code == 200
    id_treino = r.get_json()["id_treino"]
    for _ in range(100):
        estado = c.get(f"/progresso-treinamento/{id_treino}").get_json()
        if estado["status"] in {"concluido", "erro"}:
            break
        time.sleep(0.05)
    assert estado["status"] == "concluido", estado
    assert "rolamentos" in srv.MEMORIA.dados["estudos"][-1]["conteudo"]


@pytest.mark.parametrize("comando", ["!memorias", "!memórias", "!memoria", "!memória", "!MEMORIA"])
def test_sinonimos_de_memorias(app_logado, comando):
    _, _, c = app_logado
    enviar(c, "!lembrar Gustavo gosta de café.")
    assert "Gustavo gosta de café." in enviar(c, comando)["resposta"]
