import re
from typing import TYPE_CHECKING, Callable, List, Optional

from pypdf import PdfReader

if TYPE_CHECKING:
    from aprendizado import AprendizadoOnline


def _normalizar_espacos(texto: str) -> str:
    """Remove quebras excessivas e preserva um fluxo linear de leitura."""
    return re.sub(r"\s+", " ", (texto or "")).strip()


def _quebrar_trecho_longo(trecho: str, tamanho_chunk: int) -> List[str]:
    """Divide um trecho muito longo em blocos menores por quantidade aproximada de palavras."""
    palavras = trecho.split()
    if not palavras:
        return []

    chunks: List[str] = []
    for inicio in range(0, len(palavras), max(1, tamanho_chunk)):
        bloco = " ".join(palavras[inicio:inicio + max(1, tamanho_chunk)]).strip()
        if bloco:
            chunks.append(bloco)

    return chunks


def quebrar_em_chunks(texto: str, tamanho_chunk: int = 100) -> List[str]:
    """
    Divide texto longo em pedaços de aproximadamente 100 palavras.

    Sempre que possível, respeita finais de frase. Se uma frase isolada for maior que o
    limite, ela é quebrada por quantidade de palavras para evitar chunks gigantes.
    """
    texto_normalizado = _normalizar_espacos(texto)
    if not texto_normalizado:
        return []

    sentencas = re.split(r"(?<=[.!?])\s+", texto_normalizado)
    chunks: List[str] = []
    sentencas_atuais: List[str] = []
    total_palavras_atual = 0

    for sentenca in sentencas:
        sentenca = sentenca.strip()
        if not sentenca:
            continue

        palavras_sentenca = sentenca.split()
        quantidade_palavras = len(palavras_sentenca)

        if quantidade_palavras > tamanho_chunk:
            if sentencas_atuais:
                chunks.append(" ".join(sentencas_atuais).strip())
                sentencas_atuais = []
                total_palavras_atual = 0

            chunks.extend(_quebrar_trecho_longo(sentenca, tamanho_chunk))
            continue

        if sentencas_atuais and total_palavras_atual + quantidade_palavras > tamanho_chunk:
            chunks.append(" ".join(sentencas_atuais).strip())
            sentencas_atuais = [sentenca]
            total_palavras_atual = quantidade_palavras
            continue

        sentencas_atuais.append(sentenca)
        total_palavras_atual += quantidade_palavras

    if sentencas_atuais:
        chunks.append(" ".join(sentencas_atuais).strip())

    return [chunk for chunk in chunks if chunk]


def extrair_texto_pdf(caminho_arquivo: str) -> str:
    """Extrai todo o texto legível de um arquivo PDF usando pypdf."""
    leitor = PdfReader(caminho_arquivo)
    paginas: List[str] = []

    for pagina in leitor.pages:
        paginas.append((pagina.extract_text() or "").strip())

    return "\n".join(parte for parte in paginas if parte).strip()


def extrair_texto_txt(caminho_arquivo: str) -> str:
    """Lê arquivos .txt com tentativas simples de codificação compatíveis com Windows."""
    codificacoes = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]

    for codificacao in codificacoes:
        try:
            with open(caminho_arquivo, "r", encoding=codificacao) as arquivo:
                return arquivo.read().strip()
        except UnicodeDecodeError:
            continue

    with open(caminho_arquivo, "r", encoding="utf-8", errors="ignore") as arquivo:
        return arquivo.read().strip()


def treinar_texto_longo(
    texto: str,
    aprendizado: "AprendizadoOnline",
    callback_progresso: Optional[Callable[[int, int, str], None]] = None,
    origem: str = "texto",
) -> int:
    """
    Quebra o texto em chunks e treina sequencialmente cada parte.

    O callback recebe: índice atual, total de chunks e o texto do chunk atual.
    """
    chunks = quebrar_em_chunks(texto)
    if not chunks:
        raise ValueError("Nenhum texto válido foi encontrado para treinamento.")

    total_chunks = len(chunks)
    for indice, chunk in enumerate(chunks, start=1):
        if callback_progresso is not None:
            callback_progresso(indice, total_chunks, chunk)
        aprendizado.aprender_conteudo(chunk, origem=origem)

    return total_chunks