"""gerar_hash_senha.py: gera a linha ATHENA_SENHA_HASH=... do .env.

Uso (na pasta do projeto):
    .venv\\Scripts\\python.exe gerar_hash_senha.py            só mostra a linha para colar no .env
    .venv\\Scripts\\python.exe gerar_hash_senha.py --gravar   grava (ou substitui) a linha no .env

A senha é pedida duas vezes, sem aparecer na tela (getpass), e nunca é mostrada nem gravada.
Com --gravar, o script copia o .env para .env.bak antes de mexer e só troca a linha do hash:
as outras linhas (ATHENA_USUARIO, ATHENA_SENHA...) ficam como estão.
Enquanto ATHENA_SENHA_HASH existir e for válido, o login usa o hash. Para voltar a usar
ATHENA_SENHA, basta apagar (ou comentar) a linha do hash.
"""

import getpass
import os
import re
import shutil
import sys
from typing import List, Optional

from werkzeug.security import check_password_hash, generate_password_hash

PASTA_PROJETO = os.path.dirname(os.path.abspath(__file__))
CAMINHO_ENV = os.path.join(PASTA_PROJETO, ".env")
# Linha ativa do hash (comentários "# ATHENA_SENHA_HASH=..." não contam).
PADRAO_LINHA_HASH = re.compile(r"^\s*(export\s+)?ATHENA_SENHA_HASH\s*=")


def gerar_linha(senha: str) -> str:
    """Linha pronta para o .env. Aspas simples: o python-dotenv não interpreta o "$" do hash."""
    return f"ATHENA_SENHA_HASH='{generate_password_hash(senha)}'"


def gravar_no_env(linha: str, caminho_env: str = CAMINHO_ENV) -> str:
    """
    Grava a linha do hash no .env: substitui a linha ATHENA_SENHA_HASH existente (e remove
    repetições) ou acrescenta no fim. Faz backup em .env.bak antes. Retorna o caminho do backup.
    """
    if not os.path.isfile(caminho_env):
        raise FileNotFoundError(f"Não encontrei o arquivo {caminho_env}.")

    # newline="" preserva as quebras de linha originais (CRLF no Windows).
    with open(caminho_env, "r", encoding="utf-8", newline="") as arquivo:
        linhas: List[str] = arquivo.read().splitlines(keepends=True)
    quebra = "\r\n" if any(l.endswith("\r\n") for l in linhas) or not linhas else "\n"

    novas: List[str] = []
    gravou = False
    for atual in linhas:
        if PADRAO_LINHA_HASH.match(atual):
            if not gravou:
                novas.append(linha + quebra)
                gravou = True
            continue                     # hash repetido: fica só um
        novas.append(atual)
    if not gravou:
        if novas and not novas[-1].endswith(("\n", "\r")):
            novas[-1] += quebra
        novas.append(linha + quebra)

    caminho_backup = caminho_env + ".bak"
    shutil.copy2(caminho_env, caminho_backup)
    temporario = caminho_env + ".tmp"
    with open(temporario, "w", encoding="utf-8", newline="") as arquivo:
        arquivo.writelines(novas)
    os.replace(temporario, caminho_env)
    return caminho_backup


def main(argv: Optional[List[str]] = None, caminho_env: str = CAMINHO_ENV) -> int:
    argumentos = sys.argv[1:] if argv is None else argv
    desconhecidos = [a for a in argumentos if a != "--gravar"]
    if desconhecidos:
        print(f"Opção desconhecida: {' '.join(desconhecidos)}. Use sem opções ou com --gravar.")
        return 2
    gravar = "--gravar" in argumentos

    # O login remove espaços das pontas da senha digitada; o hash segue a mesma regra.
    senha = getpass.getpass("Senha da ATHENA (não aparece ao digitar): ").strip()
    if not senha:
        print("Senha vazia. Nada foi gerado.")
        return 1
    if getpass.getpass("Digite de novo para confirmar: ").strip() != senha:
        print("As senhas não conferem. Nada foi gerado.")
        return 1

    linha = gerar_linha(senha)
    # Confere o hash antes de usar: um hash que não confere trancaria o login.
    if not check_password_hash(linha.split("'")[1], senha):
        print("Falha ao conferir o hash gerado. Nada foi gravado.")
        return 1

    if gravar:
        try:
            backup = gravar_no_env(linha, caminho_env)
        except OSError as erro:
            print(f"Não consegui gravar no .env: {erro}")
            return 1
        print(f"\nPronto. ATHENA_SENHA_HASH gravado em: {caminho_env}")
        print(f"Cópia do .env anterior: {backup}")
        print("As outras linhas do .env não foram alteradas (ATHENA_SENHA continua como reserva).")
    else:
        print("\nCole esta linha no seu .env (pode manter ATHENA_SENHA como reserva até testar):\n")
        print(linha)
        print("\n(Ou rode de novo com --gravar para o script gravar a linha sozinho.)")
    print("\nDepois reinicie o servidor. O terminal deve mostrar: Login: senha com hash (ATHENA_SENHA_HASH).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
