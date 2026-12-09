"""gerar_hash_senha.py --gravar: sempre num .env temporário, nunca no .env real."""

import os

from werkzeug.security import check_password_hash

import gerar_hash_senha as g

ORIGINAL = ("ATHENA_USUARIO=fulano\r\n"
            "ATHENA_SENHA=senha-velha\r\n"
            "# ATHENA_SENHA_HASH='comentario fica'\r\n"
            "ATHENA_FLASK_SECRET='abc$def'\r\n")


def _env(tmp_path, conteudo=ORIGINAL):
    caminho = tmp_path / ".env"
    caminho.write_bytes(conteudo.encode("utf-8"))
    return str(caminho)


def _ler(caminho):
    with open(caminho, "rb") as arquivo:
        return arquivo.read().decode("utf-8")


def _digitar(monkeypatch, *respostas):
    fila = list(respostas)
    monkeypatch.setattr(g.getpass, "getpass", lambda _prompt="": fila.pop(0))


def _hash_gravado(texto):
    linhas = [l for l in texto.split("\r\n") if l.startswith("ATHENA_SENHA_HASH=")]
    assert len(linhas) == 1
    return linhas[0].split("'")[1]


def test_gravar_acrescenta_linha_e_preserva_o_resto(tmp_path, monkeypatch, capsys):
    caminho = _env(tmp_path)
    _digitar(monkeypatch, "nova-senha", "nova-senha")
    assert g.main(["--gravar"], caminho_env=caminho) == 0

    texto = _ler(caminho)
    assert texto.startswith(ORIGINAL)                       # nada das linhas antigas mudou
    assert check_password_hash(_hash_gravado(texto), "nova-senha")
    assert _ler(caminho + ".bak") == ORIGINAL               # backup do .env anterior
    saida = capsys.readouterr().out
    assert caminho in saida and "nova-senha" not in saida   # mostra o caminho, nunca a senha
    assert not os.path.exists(caminho + ".tmp")


def test_gravar_substitui_hash_existente_e_remove_repetidos(tmp_path, monkeypatch):
    caminho = _env(tmp_path, ORIGINAL + "ATHENA_SENHA_HASH='antigo1'\r\nATHENA_MODELO=x\r\n"
                                        "ATHENA_SENHA_HASH='antigo2'\r\n")
    _digitar(monkeypatch, "outra", "outra")
    assert g.main(["--gravar"], caminho_env=caminho) == 0
    texto = _ler(caminho)
    assert "antigo" not in texto and "ATHENA_MODELO=x\r\n" in texto
    assert "# ATHENA_SENHA_HASH='comentario fica'" in texto
    assert check_password_hash(_hash_gravado(texto), "outra")


def test_arquivo_sem_quebra_no_fim(tmp_path, monkeypatch):
    caminho = _env(tmp_path, "ATHENA_USUARIO=fulano\r\nATHENA_SENHA=x")
    _digitar(monkeypatch, "s", "s")
    assert g.main(["--gravar"], caminho_env=caminho) == 0
    assert _ler(caminho).startswith("ATHENA_USUARIO=fulano\r\nATHENA_SENHA=x\r\nATHENA_SENHA_HASH='")


def test_senhas_diferentes_nao_gravam_nada(tmp_path, monkeypatch):
    caminho = _env(tmp_path)
    _digitar(monkeypatch, "uma", "outra")
    assert g.main(["--gravar"], caminho_env=caminho) == 1
    assert _ler(caminho) == ORIGINAL and not os.path.exists(caminho + ".bak")


def test_sem_gravar_so_mostra_e_nao_mexe(tmp_path, monkeypatch, capsys):
    caminho = _env(tmp_path)
    _digitar(monkeypatch, "abc", "abc")
    assert g.main([], caminho_env=caminho) == 0
    assert _ler(caminho) == ORIGINAL
    assert "ATHENA_SENHA_HASH='scrypt:" in capsys.readouterr().out


def test_opcao_desconhecida_e_env_ausente(tmp_path, monkeypatch):
    assert g.main(["--gravr"], caminho_env=_env(tmp_path)) == 2
    _digitar(monkeypatch, "abc", "abc")
    assert g.main(["--gravar"], caminho_env=str(tmp_path / "nao_existe.env")) == 1


def test_hash_gravado_e_aceito_pelo_servidor(tmp_path, monkeypatch, criar_app):
    """O .env gravado é lido pelo python-dotenv do jeito certo (o "$" do hash não é interpretado)."""
    from dotenv import dotenv_values

    caminho = _env(tmp_path)
    _digitar(monkeypatch, "senha-de-teste-123", "senha-de-teste-123")
    assert g.main(["--gravar"], caminho_env=caminho) == 0
    valores = dotenv_values(caminho)
    assert valores["ATHENA_USUARIO"] == "fulano" and valores["ATHENA_FLASK_SECRET"] == "abc$def"
    srv, _ = criar_app(env={"ATHENA_SENHA_HASH": valores["ATHENA_SENHA_HASH"], "ATHENA_SENHA": "outra-coisa"})
    assert srv.USAR_HASH is True
    from conftest import SENHA, USUARIO
    r = srv.app.test_client().post("/login", data={"usuario": USUARIO, "senha": SENHA})
    assert r.status_code == 302
