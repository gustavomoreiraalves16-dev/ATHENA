import os
import secrets
import tempfile
import threading
from typing import Any, Dict, Tuple

from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, session, url_for

from aprendizado import AprendizadoOnline
from memoria import MemoriaAthena
from motor_linguagem import MODELO
from processador_texto import estudar_texto_longo, extrair_texto_pdf, extrair_texto_txt, quebrar_em_chunks

VERSAO = "4.4"
LEMA = "Scientia et Ratio"
FUNDACAO = "10 de abril de 2026"

ARQ_MEMORIA = "data/memoria.json"
PASTA_UPLOADS_TEMP = os.path.join("data", "uploads_temp")
EXTENSOES_SUPORTADAS = {".pdf", ".txt"}

# Comandos que salvam o texto como estudo (!aprender e !treinar ficam como sinônimos de !estudar)
COMANDOS_ESTUDO = ("!estudar", "!aprender", "!treinar")

load_dotenv()
USUARIO_ACESSO = os.getenv("ATHENA_USUARIO")
SENHA_ACESSO = os.getenv("ATHENA_SENHA")


def iniciar_componentes() -> Tuple[MemoriaAthena, AprendizadoOnline]:
    """Carrega a memória (data/memoria.json) e conecta o motor de linguagem."""
    os.makedirs("data", exist_ok=True)

    memoria = MemoriaAthena(ARQ_MEMORIA)
    memoria.carregar()
    aprendizado = AprendizadoOnline(memoria)
    return memoria, aprendizado


def descrever_trechos(total: int) -> str:
    """Texto com singular/plural correto: "1 trecho salvo" ou "N trechos salvos"."""
    return "1 trecho salvo" if total == 1 else f"{total} trechos salvos"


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

MEMORIA, APRENDIZADO = iniciar_componentes()
LOCK_MODELO = threading.Lock()
LOCK_TREINOS = threading.Lock()
TREINOS_ARQUIVO: Dict[str, Dict[str, Any]] = {}


def arquivo_suportado(nome_arquivo: str) -> bool:
    """Valida extensões aceitas para estudo por upload."""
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
    """Atualiza estado do estudo de arquivo para consulta pela interface web."""
    with LOCK_TREINOS:
        if id_treino not in TREINOS_ARQUIVO:
            return
        TREINOS_ARQUIVO[id_treino].update(campos)


def executar_estudo_arquivo(id_treino: str, caminho_temporario: str) -> None:
    """Extrai o texto do arquivo enviado e salva os trechos como estudos, em segundo plano."""
    try:
        atualizar_status_treino(
            id_treino,
            status="processando",
            mensagem="Lendo arquivo...",
            percentual=3,
        )
        texto = extrair_texto_arquivo(caminho_temporario)
        chunks_previstos = quebrar_em_chunks(texto)
        if not chunks_previstos:
            raise ValueError("O arquivo não contém texto legível para estudo.")

        atualizar_status_treino(
            id_treino,
            status="processando",
            mensagem="Salvando trechos nos estudos...",
            percentual=4,
            total_chunks=len(chunks_previstos),
            chunks_concluidos=0,
        )

        def callback_progresso(indice_atual: int, total_chunks: int, _chunk: str) -> None:
            percentual = 5 + int(((indice_atual - 1) / max(1, total_chunks)) * 90)
            atualizar_status_treino(
                id_treino,
                status="estudando",
                mensagem=f"Salvando trecho {indice_atual}/{total_chunks}...",
                percentual=min(percentual, 95),
                total_chunks=total_chunks,
                chunks_concluidos=indice_atual - 1,
            )

        with LOCK_MODELO:
            total_chunks = estudar_texto_longo(texto, MEMORIA, callback_progresso)
            MEMORIA.salvar()

        atualizar_status_treino(
            id_treino,
            status="concluido",
            mensagem=f"Estudo concluído. {descrever_trechos(total_chunks)} na memória da ATHENA.",
            percentual=100,
            total_chunks=total_chunks,
            chunks_concluidos=total_chunks,
        )
    except Exception as erro:
        atualizar_status_treino(
            id_treino,
            status="erro",
            mensagem=f"Falha ao estudar o arquivo: {erro}",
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


def processar_comando_estudar(conteudo: str) -> str:
    """Processa !estudar [texto] (e os sinônimos !aprender e !treinar): salva o texto como estudo."""
    if not conteudo:
        return "Use o formato !estudar [texto]."

    with LOCK_MODELO:
        total_chunks = estudar_texto_longo(conteudo, MEMORIA)
        MEMORIA.salvar()

    return f"Estudo registrado: {descrever_trechos(total_chunks)} na memória."


def processar_comando_memorias() -> str:
    """Processa !memorias: lista numerada dos fatos guardados (id, data e fato)."""
    fatos = MEMORIA.fatos_recentes(MEMORIA.total_fatos())
    if not fatos:
        return "Ainda não guardei nenhum fato sobre você."

    linhas = [f"**Fatos guardados ({len(fatos)})**", ""]
    for numero, fato in enumerate(fatos, start=1):
        data = str(fato.get("data_hora", "")).split(" ")[0]
        linhas.append(f"{numero}. `{fato.get('id', '?')}` · {data} — {fato.get('conteudo', '')}")
    linhas.append("")
    linhas.append("Use `!esquecer <id>` para apagar um fato.")
    return "\n".join(linhas)


def processar_comando_esquecer(id_fato: str) -> str:
    """Processa !esquecer <id>: remove o fato e confirma."""
    id_fato = id_fato.strip()
    if not id_fato:
        return "Use o formato !esquecer <id> (veja os ids com !memorias)."

    with LOCK_MODELO:
        removido = MEMORIA.remover_fato(id_fato)
        if removido:
            MEMORIA.salvar()

    if removido:
        return f"Pronto, esqueci o fato `{id_fato}`."
    return f"Não encontrei nenhum fato com o id `{id_fato}`. Veja os ids com !memorias."


def processar_comando_lembrar(conteudo: str) -> str:
    """Processa !lembrar <texto>: salva um fato informado diretamente pelo Gustavo."""
    conteudo = " ".join(conteudo.split())
    if not conteudo:
        return "Use o formato !lembrar <fato sobre você>."

    with LOCK_MODELO:
        id_fato = MEMORIA.adicionar_fato(conteudo, fonte="usuario")
        MEMORIA.salvar()

    return f"Guardado como `{id_fato}`: {conteudo}"


def processar_comando_status() -> str:
    """Processa comando !status."""
    with LOCK_MODELO:
        dados = MEMORIA.dados
        total_memorias = MEMORIA.total_memorias()
        total_estudos = len(dados.get("estudos", []))
        conversas = dados.get("historico_conversas", [])
        total_conversas = len(conversas)
        feedbacks_bons = sum(1 for c in conversas if c.get("feedback") == "s")
        feedbacks_corrigidos = sum(1 for c in conversas if c.get("feedback") == "n")
        total_fatos = MEMORIA.total_fatos()
        ollama_ok = APRENDIZADO.motor.disponivel

    return (
        f"ATHENA Status\n"
        f"• Versão: {VERSAO}\n"
        f"• Fundação: {FUNDACAO}\n"
        f"• Modelo: {MODELO}\n"
        f"• Ollama conectado: {'sim' if ollama_ok else 'não'}\n"
        f"• Total de memórias: {total_memorias}\n"
        f"• Estudos: {total_estudos}\n"
        f"• Fatos guardados: {total_fatos}\n"
        f"• Conversas registradas: {total_conversas}\n"
        f"• Feedbacks: {feedbacks_bons} bons, {feedbacks_corrigidos} corrigidos"
    )


@app.post("/treinar-arquivo")
def treinar_arquivo():
    """Recebe um arquivo .txt ou .pdf e salva o texto como estudo, em segundo plano."""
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
            "mensagem": "Arquivo recebido para estudo.",
            "percentual": 1,
            "nome_arquivo": arquivo.filename,
            "total_chunks": 0,
            "chunks_concluidos": 0,
        }

    thread_treino = threading.Thread(
        target=executar_estudo_arquivo,
        args=(id_treino, caminho_temporario),
        daemon=True,
    )
    thread_treino.start()

    return jsonify({
        "id_treino": id_treino,
        "nome_arquivo": arquivo.filename,
        "mensagem": "Arquivo enviado. Estudo iniciado.",
    })


@app.get("/progresso-treinamento/<id_treino>")
def progresso_treinamento(id_treino: str):
    """Retorna o estado atual de um estudo de arquivo iniciado por upload."""
    with LOCK_TREINOS:
        estado = TREINOS_ARQUIVO.get(id_treino)

    if estado is None:
        return jsonify({"erro": "estudo não encontrado"}), 404

    return jsonify(estado)


@app.post("/mensagem")
def mensagem():
    """Recebe mensagem do usuário e devolve a resposta da ATHENA."""
    payload: Dict[str, str] = request.get_json(silent=True) or {}
    mensagem_usuario = (payload.get("mensagem") or "").strip()

    if not mensagem_usuario:
        return jsonify({"erro": "mensagem vazia"}), 400

    comando = mensagem_usuario.split(maxsplit=1)[0].lower()

    # !estudar / !aprender / !treinar: salva o texto como estudo
    if comando in COMANDOS_ESTUDO:
        resto = mensagem_usuario[len(comando):].strip()
        return jsonify({
            "resposta": processar_comando_estudar(resto),
            "eh_comando": True,
        })

    resto = mensagem_usuario[len(comando):].strip()
    comandos_simples = {
        "!status": lambda: processar_comando_status(),
        "!memorias": lambda: processar_comando_memorias(),
        "!memórias": lambda: processar_comando_memorias(),
        "!esquecer": lambda: processar_comando_esquecer(resto),
        "!lembrar": lambda: processar_comando_lembrar(resto),
    }
    if comando in comandos_simples:
        return jsonify({
            "resposta": comandos_simples[comando](),
            "eh_comando": True,
        })

    # Mensagem normal
    with LOCK_MODELO:
        resposta_texto = APRENDIZADO.gerar_resposta(mensagem_usuario)
        MEMORIA.registrar_conversa(mensagem_usuario, resposta_texto, feedback="")
        MEMORIA.salvar()

    return jsonify({
        "resposta": resposta_texto,
        "eh_comando": False,
    })


@app.post("/feedback")
def feedback():
    """Registra na memória o feedback do usuário: "Boa resposta" ou correção."""
    payload = request.get_json(silent=True) or {}
    mensagem_usuario = (payload.get("mensagem") or "").strip()
    resposta_exibida = (payload.get("resposta") or "").strip()
    resposta_correta = (payload.get("correta") or "").strip()
    aprovado = normalizar_bool(payload.get("aprovado", False))

    if not mensagem_usuario:
        return jsonify({"erro": "mensagem é obrigatória"}), 400

    if not aprovado and not resposta_correta:
        return jsonify({"erro": "resposta correta é obrigatória quando aprovado=false"}), 400

    # Atualiza a troca que o /mensagem já gravou (sem criar uma segunda entrada).
    with LOCK_MODELO:
        if aprovado:
            MEMORIA.registrar_feedback(mensagem_usuario, resposta_exibida, feedback="s")
            resultado = {"status": "ok", "acao": "feedback_positivo"}
        else:
            MEMORIA.registrar_feedback(
                mensagem_usuario,
                resposta_exibida,
                feedback="n",
                resposta_correta=resposta_correta,
            )
            MEMORIA.adicionar_padrao(f"Correção recebida via web para: {mensagem_usuario}")
            resultado = {"status": "ok", "acao": "correcao_registrada"}

        MEMORIA.salvar()

    return jsonify(resultado)


@app.get("/status")
def status():
    """Exibe versão, lema e modelo de linguagem em uso (rodapé da interface)."""
    return jsonify({
        "versao": VERSAO,
        "lema": LEMA,
        "modelo": MODELO,
    })


if __name__ == "__main__":
    # host 0.0.0.0 permite acesso por outros dispositivos da rede local.
    app.run(host="0.0.0.0", port=5000, debug=False)
