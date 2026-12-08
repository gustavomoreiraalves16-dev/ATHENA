"""Correções dos achados da revisão adversária (eris) do item 5."""

import io
import json
import threading
import time

import pytest

from conftest import SENHA, USUARIO, enviar, esperar_extracao, memoria_sintetica


def login(cliente, usuario=USUARIO, senha=SENHA, ip="10.0.0.1", headers=None):
    return cliente.post("/login", data={"usuario": usuario, "senha": senha},
                        environ_base={"REMOTE_ADDR": ip}, headers=headers or {})


# --- A2: requisições em paralelo não furam o limite de 5 tentativas ---
def test_rajada_paralela_testa_no_maximo_5_senhas(criar_app, monkeypatch):
    srv, _ = criar_app()
    conferidas = []
    original = srv.verificar_credenciais

    def lenta(usuario, senha):
        conferidas.append(1)
        time.sleep(0.05)          # imita o custo do hash
        return original(usuario, senha)

    monkeypatch.setattr(srv, "verificar_credenciais", lenta)
    codigos = []

    def tentar():
        codigos.append(login(srv.app.test_client(), senha="errada").status_code)

    threads = [threading.Thread(target=tentar) for _ in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(conferidas) <= 5
    assert codigos.count(429) >= 35


# --- B4: erros antigos deixam de contar ---
def test_erros_antigos_sao_esquecidos_depois_de_15_minutos(criar_app, monkeypatch):
    srv, _ = criar_app()
    relogio = {"t": 5000.0}
    monkeypatch.setattr(srv.time, "monotonic", lambda: relogio["t"])
    c = srv.app.test_client()
    for _ in range(4):
        login(c, senha="errada")
    relogio["t"] += 16 * 60
    assert [login(c, senha="errada").status_code for _ in range(4)] == [401] * 4


# --- A1: atrás do ngrok, cada cliente remoto tem seu próprio contador ---
def test_tunel_usa_x_forwarded_for_e_nao_tranca_o_pc(criar_app):
    srv, _ = criar_app()
    c = srv.app.test_client()
    atacante = {"X-Forwarded-For": "203.0.113.9"}
    for _ in range(5):
        login(c, senha="errada", ip="127.0.0.1", headers=atacante)
    assert login(c, ip="127.0.0.1", headers=atacante).status_code == 429               # atacante bloqueado
    assert login(c, ip="127.0.0.1", headers={"X-Forwarded-For": "198.51.100.4"}).status_code == 302
    assert login(c, ip="127.0.0.1").status_code == 302                                 # o próprio PC entra


def test_x_forwarded_for_falso_usa_o_ultimo_ip_e_e_ignorado_fora_da_maquina(criar_app):
    srv, _ = criar_app()
    c = srv.app.test_client()
    # O atacante inventa IPs no começo do cabeçalho; o túnel acrescenta o real no fim.
    for i in range(5):
        login(c, senha="errada", ip="127.0.0.1", headers={"X-Forwarded-For": f"1.1.1.{i}, 203.0.113.9"})
    assert login(c, ip="127.0.0.1", headers={"X-Forwarded-For": "9.9.9.9, 203.0.113.9"}).status_code == 429
    # De fora da máquina, o cabeçalho não muda nada: conta o IP da conexão.
    for i in range(5):
        login(c, senha="errada", ip="10.9.9.9", headers={"X-Forwarded-For": f"5.5.5.{i}"})
    assert login(c, ip="10.9.9.9").status_code == 429


# --- A3: hash que passa no formato mas o werkzeug não consegue usar ---
@pytest.mark.parametrize("ruim", ["scrypt:abc$s$h", "scrypt:1:1:1$s$h", "pbkdf2:sha256:x$s$h",
                                  "pbkdf2:md5x:1000$s$h", "scrypt:32768:8$cortado$abc"])
def test_hash_inutilizavel_volta_para_a_senha_do_env(criar_app, ruim):
    srv, _ = criar_app(env={"ATHENA_SENHA_HASH": ruim})
    assert srv.USAR_HASH is False
    assert login(srv.app.test_client()).status_code == 302


def test_erro_inesperado_do_hash_conta_como_senha_errada(criar_app, monkeypatch):
    from werkzeug.security import generate_password_hash

    srv, _ = criar_app(env={"ATHENA_SENHA_HASH": generate_password_hash("x")})

    def explode(*_a, **_k):
        raise ValueError("hash quebrado")

    monkeypatch.setattr(srv, "check_password_hash", explode)
    assert login(srv.app.test_client(), senha="x").status_code == 401


# --- M2: usuário sem diferenciar maiúsculas ---
def test_usuario_com_maiuscula_do_celular_entra(criar_app):
    srv, _ = criar_app()
    assert login(srv.app.test_client(), usuario=USUARIO.capitalize()).status_code == 302


# --- M1: sessão presa às credenciais ---
def test_trocar_a_senha_derruba_sessoes_antigas_e_reinicio_mantem(criar_app):
    srv, _ = criar_app()
    c = srv.app.test_client()
    assert login(c).status_code == 302
    cookie = c.get_cookie("session").value

    mesmo, _ = criar_app()                              # reinício com as mesmas credenciais
    c2 = mesmo.app.test_client()
    c2.set_cookie("session", cookie)
    assert c2.get("/status").status_code == 200

    trocada, _ = criar_app(env={"ATHENA_SENHA": "senha-nova-depois-do-vazamento"})
    c3 = trocada.app.test_client()
    c3.set_cookie("session", cookie)
    assert c3.get("/status").status_code == 401


def test_cookie_antigo_sem_versao_nao_vale(criar_app):
    srv, _ = criar_app()
    c = srv.app.test_client()
    with c.session_transaction() as sessao:
        sessao["autenticado"] = True               # cookie forjado/antigo, sem versao_credenciais
    assert c.get("/status").status_code == 401


# --- C0: chave de sessão do exemplo ou curta ---
@pytest.mark.parametrize("chave", ["curta", "troque_por_um_valor_longo_e_aleatorio"])
def test_chave_de_sessao_fraca_e_trocada_por_aleatoria(criar_app, chave):
    srv, _ = criar_app(env={"ATHENA_FLASK_SECRET": chave})
    assert srv.app.secret_key != chave and len(srv.app.secret_key) >= 32


def test_chave_de_sessao_boa_e_mantida(criar_app):
    boa = "k" * 40
    srv, _ = criar_app(env={"ATHENA_FLASK_SECRET": boa})
    assert srv.app.secret_key == boa


# --- B1: tipos errados no JSON não geram erro 500 ---
def test_json_com_tipos_errados_responde_400(app_logado):
    _, _, c = app_logado
    assert c.post("/mensagem", json={"mensagem": 123}).status_code == 400
    assert c.post("/mensagem", json=["lista"]).status_code == 400
    assert c.post("/feedback", json={"mensagem": ["x"], "aprovado": True}).status_code == 400
    assert c.post("/feedback", json="texto").status_code == 400


# --- B2/B3: upload grande demais e erro técnico sem detalhes na tela ---
def _estudar_arquivo(c, conteudo: bytes, nome: str) -> dict:
    r = c.post("/treinar-arquivo", data={"arquivo": (io.BytesIO(conteudo), nome)},
               content_type="multipart/form-data")
    id_treino = r.get_json()["id_treino"]
    for _ in range(100):
        estado = c.get(f"/progresso-treinamento/{id_treino}").get_json()
        if estado["status"] in {"concluido", "erro"}:
            return estado
        time.sleep(0.05)
    raise AssertionError("estudo não terminou")


def test_arquivo_com_trechos_demais_e_recusado(app_logado, monkeypatch):
    srv, _, c = app_logado
    monkeypatch.setattr(srv, "MAX_TRECHOS_POR_ARQUIVO", 2)
    texto = ("Frase de teste com várias palavras para encher o arquivo. " * 60).encode("utf-8")
    estado = _estudar_arquivo(c, texto, "grande.txt")
    assert estado["status"] == "erro" and "grande demais" in estado["mensagem"]
    assert srv.MEMORIA.dados["estudos"] == []


def test_erro_tecnico_no_upload_nao_vaza_detalhes(app_logado, monkeypatch):
    srv, _, c = app_logado

    def explode(_caminho):
        raise OSError(r"C:\caminho\interno\secreto.pdf: falha do pypdf")

    monkeypatch.setattr(srv, "extrair_texto_arquivo", explode)
    estado = _estudar_arquivo(c, b"%PDF-1.4 lixo", "doc.pdf")
    assert estado["status"] == "erro"
    assert "secreto" not in estado["mensagem"] and "não consegui ler" in estado["mensagem"]


# --- M3: a extração não apaga fatos do !lembrar ---
def test_extracao_nao_substitui_fato_do_usuario(app_logado):
    srv, ollama, c = app_logado
    enviar(c, "!lembrar Gustavo trabalha na Vale.")
    ollama.respostas_extracao.append(
        '{"fatos": [{"fato": "Gustavo trabalha na ArcelorMittal.", "substitui": "f001"}]}')
    enviar(c, "Hoje tive reunião sobre a ArcelorMittal no trabalho.")
    esperar_extracao(srv)
    conteudos = [f["conteudo"] for f in srv.MEMORIA.fatos_recentes(10)]
    assert conteudos == ["Gustavo trabalha na Vale.", "Gustavo trabalha na ArcelorMittal."]


# --- M4: fato esquecido durante a extração não volta ---
def test_fato_esquecido_durante_a_extracao_nao_volta(criar_app):
    mem = memoria_sintetica()
    mem["fatos"] = [{"id": "f001", "conteudo": "Gustavo mora em Vitória.", "data_hora": "01/12/2026 10:00:00",
                     "fonte": "conversa"}]
    srv, ollama = criar_app(memoria=mem)
    c = srv.app.test_client()
    from conftest import autenticar
    autenticar(srv, c)

    def esquece_no_meio():
        srv.MEMORIA.remover_fato("f001")          # o Gustavo usou !esquecer enquanto o modelo trabalhava
        return '{"fatos": [{"fato": "Gustavo mora em Vitória.", "substitui": null}]}'

    ollama.respostas_extracao.append(esquece_no_meio)
    enviar(c, "Hoje choveu muito aqui em Vitória.")
    esperar_extracao(srv)
    assert srv.MEMORIA.fatos_recentes(10) == []


# --- M5: memória corrompida para com mensagem clara e sem mexer no arquivo ---
def test_memoria_corrompida_para_com_mensagem_clara(tmp_path):
    from memoria import MemoriaAthena

    caminho = tmp_path / "memoria.json"
    caminho.write_text('{"fatos": [', encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrompido"):
        MemoriaAthena(str(caminho)).carregar()
    assert caminho.read_text(encoding="utf-8") == '{"fatos": ['

    caminho.write_text(json.dumps(["não é objeto"]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="formato esperado"):
        MemoriaAthena(str(caminho)).carregar()
