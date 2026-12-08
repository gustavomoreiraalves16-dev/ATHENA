"""Login: senha certa/errada, bloqueio por tentativas, sessão, hash e configuração de rede."""

import io

import pytest
from dotenv import dotenv_values
from werkzeug.security import check_password_hash, generate_password_hash

from conftest import SENHA, USUARIO


def login(cliente, usuario=USUARIO, senha=SENHA, ip="10.0.0.1"):
    return cliente.post("/login", data={"usuario": usuario, "senha": senha},
                        environ_base={"REMOTE_ADDR": ip})


def test_sem_login_redireciona_e_api_responde_401(criar_app):
    srv, _ = criar_app()
    c = srv.app.test_client()
    assert c.get("/").status_code == 302
    assert c.get("/login").status_code == 200
    r = c.post("/mensagem", json={"mensagem": "oi"})
    assert r.status_code == 401 and r.get_json() == {"erro": "não autenticado"}


def test_login_certo_cria_sessao_permanente_httponly_lax(criar_app):
    srv, _ = criar_app()
    c = srv.app.test_client()
    r = login(c)
    assert r.status_code == 302 and r.headers["Location"].endswith("/")
    cookie = r.headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie and "Expires=" in cookie
    with c.session_transaction() as sessao:
        assert sessao.get("autenticado") is True and sessao.permanent is True
    assert srv.app.permanent_session_lifetime.days == 7
    assert c.get("/status").status_code == 200


def test_login_aceita_espacos_nas_pontas_como_antes(criar_app):
    srv, _ = criar_app()
    assert login(srv.app.test_client(), usuario=f"  {USUARIO} ", senha=f" {SENHA}  ").status_code == 302


def test_login_errado_avisa_tentativas_restantes(criar_app):
    srv, _ = criar_app()
    r = login(srv.app.test_client(), senha="errada")
    assert r.status_code == 401
    assert "Restam 4 tentativas" in r.get_data(as_text=True)


def test_usuario_errado_com_senha_certa_nao_entra(criar_app):
    srv, _ = criar_app()
    assert login(srv.app.test_client(), usuario="outro").status_code == 401


def test_bloqueio_apos_5_erros_e_libera_depois_de_5_minutos(criar_app, monkeypatch):
    srv, _ = criar_app()
    relogio = {"t": 1000.0}
    monkeypatch.setattr(srv.time, "monotonic", lambda: relogio["t"])
    c = srv.app.test_client()

    codigos = [login(c, senha="errada").status_code for _ in range(5)]
    assert codigos == [401, 401, 401, 401, 429]

    r = login(c)   # senha certa durante o bloqueio
    assert r.status_code == 429
    assert "bloqueado" in r.get_data(as_text=True) and "5 minutos" in r.get_data(as_text=True)

    relogio["t"] += 4 * 60
    assert login(c).status_code == 429          # ainda bloqueado
    relogio["t"] += 61
    assert login(c).status_code == 302          # liberado após 5 min


def test_acerto_zera_a_contagem_de_erros(criar_app):
    srv, _ = criar_app()
    c = srv.app.test_client()
    for _ in range(4):
        login(c, senha="errada")
    assert login(c).status_code == 302
    assert [login(c, senha="errada").status_code for _ in range(4)] == [401] * 4


def test_bloqueio_e_por_ip(criar_app):
    srv, _ = criar_app()
    c = srv.app.test_client()
    for _ in range(5):
        login(c, senha="errada", ip="10.0.0.66")
    assert login(c, ip="10.0.0.66").status_code == 429
    assert login(c, ip="10.0.0.7").status_code == 302


def test_hash_configurado_passa_a_valer_no_lugar_da_senha(criar_app):
    srv, _ = criar_app(env={"ATHENA_SENHA_HASH": generate_password_hash("senha-nova-forte")})
    assert srv.USAR_HASH is True
    c = srv.app.test_client()
    assert login(c, senha=SENHA).status_code == 401           # a senha em texto não vale mais
    assert login(c, senha="senha-nova-forte").status_code == 302


def test_hash_invalido_nao_tranca_o_dono_fora(criar_app):
    srv, _ = criar_app(env={"ATHENA_SENHA_HASH": "colado-errado"})
    assert srv.USAR_HASH is False
    assert login(srv.app.test_client()).status_code == 302    # volta para ATHENA_SENHA


def test_sem_credenciais_configuradas_ninguem_entra(criar_app):
    srv, _ = criar_app(env={"ATHENA_USUARIO": "", "ATHENA_SENHA": ""})
    assert login(srv.app.test_client(), usuario="", senha="").status_code == 401


def test_gerar_hash_senha_linha_funciona_no_dotenv(tmp_path):
    import gerar_hash_senha

    linha = gerar_hash_senha.gerar_linha("minha senha $com $cifrão")
    arquivo = tmp_path / ".env"
    arquivo.write_text(linha + "\n", encoding="utf-8")
    valor = dotenv_values(arquivo)["ATHENA_SENHA_HASH"]
    assert check_password_hash(valor, "minha senha $com $cifrão")


def test_gerar_hash_senha_main_pede_duas_vezes_e_nao_grava(monkeypatch, capsys, tmp_path):
    import gerar_hash_senha

    monkeypatch.chdir(tmp_path)
    respostas = iter(["segredo", "segredo"])
    monkeypatch.setattr(gerar_hash_senha.getpass, "getpass", lambda _p="": next(respostas))
    assert gerar_hash_senha.main() == 0
    saida = capsys.readouterr().out
    assert "ATHENA_SENHA_HASH='scrypt:" in saida or "ATHENA_SENHA_HASH='pbkdf2:" in saida
    assert list(tmp_path.iterdir()) == []      # nada gravado

    respostas = iter(["uma", "outra"])
    monkeypatch.setattr(gerar_hash_senha.getpass, "getpass", lambda _p="": next(respostas))
    assert gerar_hash_senha.main() == 1


@pytest.mark.parametrize("valor, esperado", [("", "127.0.0.1"), ("0.0.0.0", "0.0.0.0")])
def test_host_padrao_local_e_liberavel_pelo_env(criar_app, valor, esperado):
    srv, _ = criar_app(env={"ATHENA_HOST": valor})
    assert srv.HOST == esperado
    assert f"escutando em http://{esperado}:5000" in srv.descrever_inicio()


def test_cabecalhos_de_seguranca(criar_app):
    srv, _ = criar_app()
    r = srv.app.test_client().get("/login")
    assert r.headers["X-Frame-Options"] == "DENY"
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["Referrer-Policy"] == "no-referrer"


def test_limites_de_tamanho(app_logado):
    srv, _, c = app_logado
    r = c.post("/mensagem", json={"mensagem": "a" * (srv.MAX_TAMANHO_MENSAGEM + 1)})
    assert r.status_code == 413

    srv.app.config["MAX_CONTENT_LENGTH"] = 1024     # reduz o limite só para o teste ser rápido
    grande = {"arquivo": (io.BytesIO(b"x" * 4096), "grande.txt")}
    r = c.post("/treinar-arquivo", data=grande, content_type="multipart/form-data")
    assert r.status_code == 413 and "grande demais" in r.get_json()["erro"]


def test_upload_rejeita_extensao_nao_suportada(app_logado):
    _, _, c = app_logado
    r = c.post("/treinar-arquivo", data={"arquivo": (io.BytesIO(b"MZ"), "virus.exe")},
               content_type="multipart/form-data")
    assert r.status_code == 400
