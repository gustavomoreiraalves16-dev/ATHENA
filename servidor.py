import os
import re
import secrets
import tempfile
import threading
from typing import Any, Dict, Tuple

from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, session, url_for

from aprendizado import AprendizadoOnline
from memoria import MemoriaAthena
from processador_texto import extrair_texto_pdf, extrair_texto_txt, quebrar_em_chunks, treinar_texto_longo
from transformer import AthenaTransformer
from tokenizador import Tokenizador

VERSAO = "3.0.0-gpt2"
LEMA = "Scientia et Ratio"
FUNDACAO = "10 de abril de 2026"

ARQ_VOCAB = "data/vocabulario.json"
ARQ_PESOS = "data/pesos.json"
ARQ_MEMORIA = "data/memoria.json"
ARQ_TREINO = "data/treino.json"
PASTA_UPLOADS_TEMP = os.path.join("data", "uploads_temp")
EXTENSOES_SUPORTADAS = {".pdf", ".txt"}

load_dotenv()
USUARIO_ACESSO = os.getenv("ATHENA_USUARIO")
SENHA_ACESSO = os.getenv("ATHENA_SENHA")


def iniciar_componentes() -> Tuple[Tokenizador, MemoriaAthena, AthenaTransformer, AprendizadoOnline]:
    """Inicializa os mesmos componentes usados no modo terminal, apontando para data/."""
    os.makedirs("data", exist_ok=True)

    tokenizador = Tokenizador()
    memoria = MemoriaAthena(ARQ_MEMORIA)

    tokenizador.carregar_vocab(ARQ_VOCAB)
    memoria.carregar()

    rede = AthenaTransformer(max(8, tokenizador.tamanho_vocab))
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


def salvar_tudo(tokenizador: Tokenizador, rede: AthenaTransformer, memoria: MemoriaAthena, aprendizado: AprendizadoOnline) -> None:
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
LOCK_TREINOS = threading.Lock()
TREINOS_ARQUIVO: Dict[str, Dict[str, Any]] = {}


def arquivo_suportado(nome_arquivo: str) -> bool:
    """Valida extensões aceitas para treinamento por upload."""
    extensao = os.path.splitext((nome_arquivo or ""))[1].lower()
    return extensao in EXTENSOES_SUPORTADAS


def extrair_texto_arquivo(caminho_arquivo: str) -> str:
    """Despacha a leitura conforme a extensão do arquivo enviado."""
    extensao = os.path.splitext(caminho_arquivo)[1].lower()
    if extensao == ".pdf":
        return extrair_texto_pdf(caminho_arquivo)
    if extensao == ".txt":
        return extrair_texto_txt(caminho_arquivo)
    raise ValueError("Formato de arquivo não suportado.")


def salvar_upload_temporario(arquivo) -> str:
    """Persiste o upload em arquivo temporário para permitir extração por caminho."""
    os.makedirs(PASTA_UPLOADS_TEMP, exist_ok=True)
    sufixo = os.path.splitext((arquivo.filename or ""))[1].lower()

    with tempfile.NamedTemporaryFile(delete=False, suffix=sufixo, dir=PASTA_UPLOADS_TEMP) as temporario:
        arquivo.save(temporario.name)
        return temporario.name


def atualizar_status_treino(id_treino: str, **campos: Any) -> None:
    """Atualiza estado do treino em memória para consulta pela interface web."""
    with LOCK_TREINOS:
        if id_treino not in TREINOS_ARQUIVO:
            return
        TREINOS_ARQUIVO[id_treino].update(campos)


def executar_treino_arquivo(id_treino: str, caminho_temporario: str) -> None:
    """Processa o arquivo enviado e executa o treino em segundo plano."""
    try:
        origem_treino = "pdf" if caminho_temporario.lower().endswith(".pdf") else "texto"
        atualizar_status_treino(
            id_treino,
            status="processando",
            mensagem="Processando arquivo...",
            percentual=3,
        )
        texto = extrair_texto_arquivo(caminho_temporario)
        chunks_previstos = quebrar_em_chunks(texto)
        if not chunks_previstos:
            raise ValueError("O arquivo não contém texto legível para treinamento.")

        atualizar_status_treino(
            id_treino,
            status="processando",
            mensagem="Processando arquivo...",
            percentual=4,
            total_chunks=len(chunks_previstos),
            chunks_concluidos=0,
        )

        def callback_progresso(indice_atual: int, total_chunks: int, _chunk: str) -> None:
            percentual = 5 + int(((indice_atual - 1) / max(1, total_chunks)) * 90)
            atualizar_status_treino(
                id_treino,
                status="treinando",
                mensagem=f"Treinando chunk {indice_atual}/{total_chunks}...",
                percentual=min(percentual, 95),
                total_chunks=total_chunks,
                chunks_concluidos=indice_atual - 1,
            )

        with LOCK_MODELO:
            total_chunks = treinar_texto_longo(texto, APRENDIZADO, callback_progresso, origem=origem_treino)
            salvar_tudo(TOKENIZADOR, REDE, MEMORIA, APRENDIZADO)

        atualizar_status_treino(
            id_treino,
            status="concluido",
            mensagem=f"Treinamento concluído. {total_chunks} chunks absorvidos pela ATHENA.",
            percentual=100,
            total_chunks=total_chunks,
            chunks_concluidos=total_chunks,
        )
    except Exception as erro:
        atualizar_status_treino(
            id_treino,
            status="erro",
            mensagem=f"Falha no treinamento: {erro}",
            percentual=100,
        )
    finally:
        if os.path.exists(caminho_temporario):
            os.remove(caminho_temporario)


@app.before_request
def proteger_rotas() -> None:
    """Exige autenticação para qualquer rota, exceto a tela/processo de login."""
    rotas_livres = {"login", "login_post", "static"}
    if request.endpoint in rotas_livres:
        return

    autenticado = session.get("autenticado", False)
    if autenticado:
        return

    if (
        request.path.startswith("/mensagem")
        or request.path.startswith("/feedback")
        or request.path.startswith("/status")
        or request.path.startswith("/treinar-arquivo")
        or request.path.startswith("/progresso-treinamento")
    ):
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


def processar_comando_aprender(conteudo: str) -> Tuple[str, float]:
    """Processa comando !aprender [conteúdo]."""
    if not conteudo:
        return "Use o formato !aprender [conteúdo]", 0.0
    
    with LOCK_MODELO:
        loss = APRENDIZADO.aprender_conteudo(conteudo)
        salvar_tudo(TOKENIZADOR, REDE, MEMORIA, APRENDIZADO)
    
    return f"Aprendizado registrado. Loss final: {loss:.6f}", 1.0


def processar_comando_treinar(conteudo: str) -> Tuple[str, float]:
    """Processa comando !treinar [texto longo] diretamente pela interface web."""
    if not conteudo:
        return "Use o formato !treinar [texto longo].", 0.0

    with LOCK_MODELO:
        total_chunks = treinar_texto_longo(conteudo, APRENDIZADO)
        salvar_tudo(TOKENIZADOR, REDE, MEMORIA, APRENDIZADO)

    return f"Treinamento concluído. {total_chunks} chunks absorvidos pela ATHENA.", 1.0


def processar_comando_status() -> Tuple[str, float]:
    """Processa comando !status."""
    with LOCK_MODELO:
        total_memorias = MEMORIA.total_memorias()
        total_tokens = TOKENIZADOR.tamanho_vocab
        total_pares = len(APRENDIZADO.exemplos)
        total_params = REDE.contar_parametros()
    
    status_texto = (
        f"ATHENA Status Completo\n"
        f"• Versão: {VERSAO}\n"
        f"• Fundação: {FUNDACAO}\n"
        f"• Total de Memórias: {total_memorias}\n"
        f"• Total de Tokens: {total_tokens}\n"
        f"• Parâmetros do Transformer: {total_params:,}\n"
        f"• Total de Pares Aprendidos: {total_pares}"
    )
    
    return status_texto, 1.0


@app.post("/treinar-arquivo")
def treinar_arquivo():
    """Recebe um arquivo .txt ou .pdf e inicia treino assíncrono com acompanhamento."""
    arquivo = request.files.get("arquivo")
    if arquivo is None or not (arquivo.filename or "").strip():
        return jsonify({"erro": "nenhum arquivo enviado"}), 400

    if not arquivo_suportado(arquivo.filename or ""):
        return jsonify({"erro": "formato inválido; envie .txt ou .pdf"}), 400

    id_treino = secrets.token_hex(8)
    caminho_temporario = salvar_upload_temporario(arquivo)

    with LOCK_TREINOS:
        TREINOS_ARQUIVO[id_treino] = {
            "id_treino": id_treino,
            "status": "recebido",
            "mensagem": "Arquivo recebido para treinamento.",
            "percentual": 1,
            "nome_arquivo": arquivo.filename,
            "total_chunks": 0,
            "chunks_concluidos": 0,
        }

    thread_treino = threading.Thread(
        target=executar_treino_arquivo,
        args=(id_treino, caminho_temporario),
        daemon=True,
    )
    thread_treino.start()

    return jsonify({
        "id_treino": id_treino,
        "nome_arquivo": arquivo.filename,
        "mensagem": "Arquivo enviado. Treinamento iniciado.",
    })


@app.get("/progresso-treinamento/<id_treino>")
def progresso_treinamento(id_treino: str):
    """Retorna o estado atual de um treino iniciado por upload."""
    with LOCK_TREINOS:
        estado = TREINOS_ARQUIVO.get(id_treino)

    if estado is None:
        return jsonify({"erro": "treino não encontrado"}), 404

    return jsonify(estado)


@app.post("/mensagem")
def mensagem():
    """Recebe mensagem do usuário e devolve resposta e confiança normalizada."""
    payload: Dict[str, str] = request.get_json(silent=True) or {}
    mensagem_usuario = (payload.get("mensagem") or "").strip()

    if not mensagem_usuario:
        return jsonify({"erro": "mensagem vazia"}), 400

    # Detecta comando !aprender
    if mensagem_usuario.startswith("!aprender"):
        resto = mensagem_usuario[len("!aprender"):].strip()
        resposta_texto, confianca = processar_comando_aprender(resto)
        return jsonify({
            "resposta": resposta_texto,
            "confianca": round(confianca, 2),
            "eh_comando": True
        })

    # Detecta comando !treinar
    if mensagem_usuario.startswith("!treinar"):
        resto = mensagem_usuario[len("!treinar"):].strip()
        resposta_texto, confianca = processar_comando_treinar(resto)
        return jsonify({
            "resposta": resposta_texto,
            "confianca": round(confianca, 2),
            "eh_comando": True
        })
    
    # Detecta comando !status
    if mensagem_usuario.startswith("!status"):
        resposta_texto, confianca = processar_comando_status()
        return jsonify({
            "resposta": resposta_texto,
            "confianca": round(confianca, 2),
            "eh_comando": True
        })

    # Mensagem normal
    with LOCK_MODELO:
        resposta_bruta = APRENDIZADO.gerar_resposta(mensagem_usuario)
        resposta_texto, confianca = extrair_confianca_e_texto(resposta_bruta)
        MEMORIA.registrar_conversa(mensagem_usuario, resposta_bruta, feedback="")
        salvar_tudo(TOKENIZADOR, REDE, MEMORIA, APRENDIZADO)

    return jsonify({
        "resposta": resposta_texto,
        "confianca": round(confianca, 2),
        "eh_comando": False
    })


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
