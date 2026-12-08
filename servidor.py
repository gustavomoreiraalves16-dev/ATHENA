import hmac
import math
import os
import secrets
import tempfile
import threading
import time
from datetime import timedelta
from typing import Any, Dict, Tuple

from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash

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

# Limites de segurança
MAX_TENTATIVAS_LOGIN = 5                 # tentativas erradas seguidas antes do bloqueio
TEMPO_BLOQUEIO_LOGIN = 5 * 60            # segundos de bloqueio do login (por IP)
DURACAO_SESSAO = timedelta(days=7)       # sessão permanente: continua logado por 7 dias
MAX_TAMANHO_REQUISICAO = 20 * 1024 * 1024  # 20 MB (uploads de PDF/TXT e qualquer requisição)
MAX_TAMANHO_MENSAGEM = 32000             # caracteres (textarea tem 30000 + prefixo "!estudar ")
MAX_ESTUDOS_ARQUIVO_GUARDADOS = 50       # estados de upload mantidos para consulta de progresso
PORTA = 5000

load_dotenv()
USUARIO_ACESSO = os.getenv("ATHENA_USUARIO")
SENHA_ACESSO = os.getenv("ATHENA_SENHA")
# Se existir ATHENA_SENHA_HASH (gerado por gerar_hash_senha.py), o login usa o hash.
SENHA_HASH = (os.getenv("ATHENA_SENHA_HASH") or "").strip()
# Por padrão só este computador acessa; ATHENA_HOST=0.0.0.0 libera para a rede local.
HOST = (os.getenv("ATHENA_HOST") or "127.0.0.1").strip()


def hash_tem_formato_valido(valor: str) -> bool:
    """Confere se o hash parece um hash do werkzeug ("metodo$salt$hash", scrypt ou pbkdf2)."""
    partes = valor.split("$")
    return len(partes) == 3 and partes[0].split(":")[0] in {"scrypt", "pbkdf2"} and all(partes)


# Hash mal colado no .env não pode trancar o Gustavo fora: avisa e volta para ATHENA_SENHA.
USAR_HASH = bool(SENHA_HASH) and hash_tem_formato_valido(SENHA_HASH)
if SENHA_HASH and not USAR_HASH:
    print("[ATHENA] Aviso: ATHENA_SENHA_HASH no .env está em formato inválido; usando ATHENA_SENHA.")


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
# Chave da sessão: fixa pelo .env (ATHENA_FLASK_SECRET) para a sessão sobreviver a reinícios.
app.secret_key = os.getenv("ATHENA_FLASK_SECRET") or secrets.token_hex(24)
if not os.getenv("ATHENA_FLASK_SECRET"):
    print("[ATHENA] Aviso: ATHENA_FLASK_SECRET ausente no .env; as sessões não sobrevivem a reinícios.")
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    PERMANENT_SESSION_LIFETIME=DURACAO_SESSAO,
    MAX_CONTENT_LENGTH=MAX_TAMANHO_REQUISICAO,
)

MEMORIA, APRENDIZADO = iniciar_componentes()
LOCK_MODELO = threading.Lock()
LOCK_TREINOS = threading.Lock()
TREINOS_ARQUIVO: Dict[str, Dict[str, Any]] = {}

# Controle de tentativas de login em memória, por IP: {ip: {"falhas": n, "bloqueado_ate": t}}
LOCK_LOGIN = threading.Lock()
TENTATIVAS_LOGIN: Dict[str, Dict[str, float]] = {}


def verificar_credenciais(usuario: str, senha: str) -> bool:
    """Confere usuário e senha (hash se configurado; senão ATHENA_SENHA), em tempo constante."""
    if not USUARIO_ACESSO:
        return False
    usuario_ok = hmac.compare_digest(usuario.encode("utf-8"), USUARIO_ACESSO.encode("utf-8"))
    if USAR_HASH:
        senha_ok = check_password_hash(SENHA_HASH, senha)
    elif SENHA_ACESSO:
        senha_ok = hmac.compare_digest(senha.encode("utf-8"), SENHA_ACESSO.encode("utf-8"))
    else:
        senha_ok = False
    return usuario_ok and senha_ok


def segundos_de_bloqueio(ip: str) -> int:
    """Quantos segundos faltam para o IP poder tentar de novo (0 = liberado)."""
    agora = time.monotonic()
    with LOCK_LOGIN:
        estado = TENTATIVAS_LOGIN.get(ip)
        if not estado:
            return 0
        restante = estado.get("bloqueado_ate", 0) - agora
        if restante > 0:
            return math.ceil(restante)
        if estado.get("bloqueado_ate"):
            # Bloqueio venceu: recomeça a contagem do zero.
            TENTATIVAS_LOGIN.pop(ip, None)
        return 0


def registrar_falha_login(ip: str) -> int:
    """Conta uma tentativa errada. Retorna quantas tentativas restam antes do bloqueio (0 = bloqueou)."""
    agora = time.monotonic()
    with LOCK_LOGIN:
        # Limpa IPs com bloqueio vencido para o dicionário não crescer sem limite.
        for chave in [k for k, v in TENTATIVAS_LOGIN.items() if 0 < v.get("bloqueado_ate", 0) <= agora]:
            del TENTATIVAS_LOGIN[chave]
        estado = TENTATIVAS_LOGIN.setdefault(ip, {"falhas": 0, "bloqueado_ate": 0})
        estado["falhas"] += 1
        if estado["falhas"] >= MAX_TENTATIVAS_LOGIN:
            estado["bloqueado_ate"] = agora + TEMPO_BLOQUEIO_LOGIN
            print(f"[ATHENA] Login bloqueado por {TEMPO_BLOQUEIO_LOGIN // 60} min para {ip} "
                  f"após {MAX_TENTATIVAS_LOGIN} tentativas erradas.")
            return 0
        return MAX_TENTATIVAS_LOGIN - int(estado["falhas"])


def limpar_falhas_login(ip: str) -> None:
    with LOCK_LOGIN:
        TENTATIVAS_LOGIN.pop(ip, None)


def mensagem_bloqueio(segundos: int) -> str:
    minutos = max(1, -(-segundos // 60))
    return (f"Muitas tentativas erradas. O login está bloqueado por segurança. "
            f"Tente novamente em {minutos} minuto{'s' if minutos > 1 else ''}.")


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


@app.after_request
def cabecalhos_seguranca(resposta):
    """Cabeçalhos simples: sem sniffing de tipo, sem abrir em iframe de outro site, sem referrer."""
    resposta.headers.setdefault("X-Content-Type-Options", "nosniff")
    resposta.headers.setdefault("X-Frame-Options", "DENY")
    resposta.headers.setdefault("Referrer-Policy", "no-referrer")
    return resposta


@app.errorhandler(413)
def requisicao_grande_demais(_erro):
    """Upload ou requisição acima de MAX_TAMANHO_REQUISICAO."""
    limite_mb = MAX_TAMANHO_REQUISICAO // (1024 * 1024)
    return jsonify({"erro": f"arquivo grande demais; o limite é {limite_mb} MB"}), 413


@app.get("/login")
def login() -> str:
    """Renderiza formulário simples de autenticação."""
    return render_template("index.html", modo_login=True, lema=LEMA)


@app.post("/login")
def login_post():
    """Valida usuário/senha e cria sessão autenticada."""
    ip = request.remote_addr or "desconhecido"

    bloqueio = segundos_de_bloqueio(ip)
    if bloqueio:
        return render_template(
            "index.html", modo_login=True, lema=LEMA, erro_login=mensagem_bloqueio(bloqueio)
        ), 429

    usuario = (request.form.get("usuario") or "").strip()
    senha = (request.form.get("senha") or "").strip()

    if verificar_credenciais(usuario, senha):
        limpar_falhas_login(ip)
        # Sessão nova (evita reaproveitar um cookie antigo) e permanente por DURACAO_SESSAO.
        session.clear()
        session.permanent = True
        session["autenticado"] = True
        return redirect(url_for("home"))

    restantes = registrar_falha_login(ip)
    if restantes == 0:
        return render_template(
            "index.html", modo_login=True, lema=LEMA, erro_login=mensagem_bloqueio(TEMPO_BLOQUEIO_LOGIN)
        ), 429

    return render_template(
        "index.html",
        modo_login=True,
        lema=LEMA,
        erro_login=(f"Credenciais inválidas. Restam {restantes} tentativa{'s' if restantes > 1 else ''} "
                    f"antes do bloqueio de {TEMPO_BLOQUEIO_LOGIN // 60} minutos."),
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
        # Mantém só os estados mais recentes já encerrados, para o dicionário não crescer sem limite.
        encerrados = [k for k, v in TREINOS_ARQUIVO.items() if v.get("status") in {"concluido", "erro"}]
        for chave in encerrados[: max(0, len(encerrados) - MAX_ESTUDOS_ARQUIVO_GUARDADOS + 1)]:
            del TREINOS_ARQUIVO[chave]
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

    if len(mensagem_usuario) > MAX_TAMANHO_MENSAGEM:
        return jsonify({"erro": f"mensagem muito longa (máximo {MAX_TAMANHO_MENSAGEM} caracteres)"}), 413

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


def descrever_inicio() -> str:
    """Texto mostrado no terminal ao subir o servidor: onde escuta e como é o login."""
    linhas = [f"[ATHENA] Servidor escutando em http://{HOST}:{PORTA}"]
    if HOST in {"0.0.0.0", "::"}:
        linhas.append("[ATHENA] Atenção: aceitando conexões de outros dispositivos da rede (ATHENA_HOST).")
    elif HOST in {"127.0.0.1", "localhost", "::1"}:
        linhas.append("[ATHENA] Só este computador acessa. Para liberar na rede de casa: ATHENA_HOST=0.0.0.0 no .env.")
    linhas.append(f"[ATHENA] Login: {'senha com hash (ATHENA_SENHA_HASH)' if USAR_HASH else 'ATHENA_SENHA do .env'}; "
                  f"bloqueio de {TEMPO_BLOQUEIO_LOGIN // 60} min após {MAX_TENTATIVAS_LOGIN} erros; "
                  f"sessão de {DURACAO_SESSAO.days} dias.")
    return "\n".join(linhas)


if __name__ == "__main__":
    print(descrever_inicio())
    app.run(host=HOST, port=PORTA, debug=False)
