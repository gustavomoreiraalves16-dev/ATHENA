import os
import re
import secrets
import threading
from typing import Dict, Tuple

from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, session, url_for

from aprendizado import AprendizadoOnline
from memoria import MemoriaAthena
from rede_neural import RedeNeural
from tokenizador import Tokenizador

VERSAO = "1.1.0-web"
LEMA = "Scientia et Ratio"

ARQ_VOCAB = "data/vocabulario.json"
ARQ_PESOS = "data/pesos.json"
ARQ_MEMORIA = "data/memoria.json"
ARQ_TREINO = "data/treino.json"

load_dotenv()
USUARIO_ACESSO = os.getenv("ATHENA_USUARIO")
SENHA_ACESSO = os.getenv("ATHENA_SENHA")


def iniciar_componentes() -> Tuple[Tokenizador, MemoriaAthena, RedeNeural, AprendizadoOnline]:
    """Inicializa os mesmos componentes usados no modo terminal, apontando para data/."""
    os.makedirs("data", exist_ok=True)

    tokenizador = Tokenizador()
    memoria = MemoriaAthena(ARQ_MEMORIA)

    tokenizador.carregar_vocab(ARQ_VOCAB)
    memoria.carregar()

    dim_base = max(8, tokenizador.tamanho_vocab)
    rede = RedeNeural(
        tamanhos_camadas=[dim_base, 64, dim_base],
        ativacoes=["relu", "sigmoid"],
        taxa_aprendizado=0.08,
    )
    pesos_carregados = rede.carregar_pesos(ARQ_PESOS)

    aprendizado = AprendizadoOnline(
        tokenizador=tokenizador,
        rede=rede,
        memoria=memoria,
        caminho_treino=ARQ_TREINO,
        caminho_vocab=ARQ_VOCAB,
        caminho_pesos=ARQ_PESOS,
    )
    treino_carregado = aprendizado.carregar_exemplos()

    # Mantém aquecimento semelhante ao modo terminal quando há treino, mas sem pesos prévios.
    if treino_carregado and not pesos_carregados and aprendizado.exemplos:
        for exemplo in aprendizado.exemplos[-250:]:
            aprendizado.treinar_par(
                exemplo["entrada"],
                exemplo["saida"],
                epocas=2,
                registrar_exemplo=False,
            )

    return tokenizador, memoria, rede, aprendizado


def salvar_tudo(tokenizador: Tokenizador, rede: RedeNeural, memoria: MemoriaAthena, aprendizado: AprendizadoOnline) -> None:
    """Persiste vocabulário, pesos, memória e exemplos no mesmo formato JSON existente."""
    tokenizador.salvar_vocab(ARQ_VOCAB)
    rede.salvar_pesos(ARQ_PESOS)
    memoria.salvar()
    aprendizado.salvar_exemplos()


def extrair_confianca_e_texto(resposta_athena: str) -> Tuple[str, float]:
    """
    Extrai confiança da string retornada pelo mecanismo atual.

    Formato esperado: ATHENA (confiança: 87%): texto.
    """
    padrao = r"^ATHENA \(confiança: (\d+)%\):\s*(.*)$"
    match = re.match(padrao, resposta_athena, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return resposta_athena, 0.0

    percentual = int(match.group(1))
    texto = match.group(2).strip()
    confianca = max(0.0, min(1.0, percentual / 100.0))
    return texto, confianca


def normalizar_bool(valor) -> bool:
    """Normaliza diferentes representações de booleano vindas do JSON."""
    if isinstance(valor, bool):
        return valor
    if isinstance(valor, (int, float)):
        return valor != 0
    if isinstance(valor, str):
        return valor.strip().lower() in {"1", "true", "t", "sim", "s", "yes", "y"}
    return False


app = Flask(__name__)
# Chave randômica para sessão; pode ser fixa por variável de ambiente quando desejado.
app.secret_key = os.getenv("ATHENA_FLASK_SECRET", secrets.token_hex(24))

TOKENIZADOR, MEMORIA, REDE, APRENDIZADO = iniciar_componentes()
LOCK_MODELO = threading.Lock()


@app.before_request
def proteger_rotas() -> None:
    """Exige autenticação para qualquer rota, exceto a tela/processo de login."""
    rotas_livres = {"login", "login_post", "static"}
    if request.endpoint in rotas_livres:
        return

    autenticado = session.get("autenticado", False)
    if autenticado:
        return

    if request.path.startswith("/mensagem") or request.path.startswith("/feedback") or request.path.startswith("/status"):
        return jsonify({"erro": "não autenticado"}), 401

    return redirect(url_for("login"))


@app.get("/login")
def login() -> str:
    """Renderiza formulário simples de autenticação."""
    return render_template("index.html", modo_login=True, lema=LEMA)


@app.post("/login")
def login_post():
    """Valida usuário/senha e cria sessão autenticada."""
    usuario = (request.form.get("usuario") or "").strip()
    senha = (request.form.get("senha") or "").strip()

    if usuario == USUARIO_ACESSO and senha == SENHA_ACESSO:
        session["autenticado"] = True
        return redirect(url_for("home"))

    return render_template(
        "index.html",
        modo_login=True,
        lema=LEMA,
        erro_login="Credenciais inválidas. Tente novamente.",
    ), 401


@app.post("/logout")
def logout():
    """Encerra sessão atual."""
    session.clear()
    return redirect(url_for("login"))


@app.get("/")
def home() -> str:
    """Retorna a página principal do chat."""
    return render_template("index.html", modo_login=False, lema=LEMA)


@app.post("/mensagem")
def mensagem():
    """Recebe mensagem do usuário e devolve resposta e confiança normalizada."""
    payload: Dict[str, str] = request.get_json(silent=True) or {}
    mensagem_usuario = (payload.get("mensagem") or "").strip()

    if not mensagem_usuario:
        return jsonify({"erro": "mensagem vazia"}), 400

    with LOCK_MODELO:
        resposta_bruta = APRENDIZADO.gerar_resposta(mensagem_usuario)
        resposta_texto, confianca = extrair_confianca_e_texto(resposta_bruta)
        MEMORIA.registrar_conversa(mensagem_usuario, resposta_bruta, feedback="")
        salvar_tudo(TOKENIZADOR, REDE, MEMORIA, APRENDIZADO)

    return jsonify({"resposta": resposta_texto, "confianca": round(confianca, 2)})


@app.post("/feedback")
def feedback():
    """Aplica reforço positivo ou correção supervisionada após resposta da ATHENA."""
    payload = request.get_json(silent=True) or {}
    mensagem_usuario = (payload.get("mensagem") or "").strip()
    resposta_correta = (payload.get("correta") or "").strip()
    aprovado = normalizar_bool(payload.get("aprovado", False))

    if not mensagem_usuario:
        return jsonify({"erro": "mensagem é obrigatória"}), 400

    with LOCK_MODELO:
        if aprovado:
            resposta_bruta = APRENDIZADO.gerar_resposta(mensagem_usuario)
            APRENDIZADO.treinar_par(mensagem_usuario, resposta_bruta, epocas=3)
            MEMORIA.registrar_conversa(mensagem_usuario, resposta_bruta, feedback="s")
            resultado = {"status": "ok", "acao": "reforco_positivo"}
        else:
            if not resposta_correta:
                return jsonify({"erro": "resposta correta é obrigatória quando aprovado=false"}), 400

            perda = APRENDIZADO.aprender_com_feedback(mensagem_usuario, resposta_correta)
            MEMORIA.registrar_conversa(
                mensagem_usuario,
                resposta_correta,
                feedback="n",
                resposta_correta=resposta_correta,
            )
            MEMORIA.adicionar_padrao(f"Correção recebida via web para: {mensagem_usuario}")
            resultado = {
                "status": "ok",
                "acao": "correcao_aplicada",
                "loss": round(float(perda), 6),
            }

        salvar_tudo(TOKENIZADOR, REDE, MEMORIA, APRENDIZADO)

    return jsonify(resultado)


@app.get("/status")
def status():
    """Exibe informações gerais de versão, volume de memória e vocabulário."""
    with LOCK_MODELO:
        return jsonify(
            {
                "versao": VERSAO,
                "lema": LEMA,
                "total_memorias": MEMORIA.total_memorias(),
                "vocabulario": TOKENIZADOR.tamanho_vocab,
            }
        )


if __name__ == "__main__":
    # host 0.0.0.0 permite acesso por outros dispositivos da rede local.
    app.run(host="0.0.0.0", port=5000, debug=False)
