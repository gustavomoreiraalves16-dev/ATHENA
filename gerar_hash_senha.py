"""gerar_hash_senha.py — gera a linha ATHENA_SENHA_HASH=... para colar no .env.

Uso (na pasta do projeto):
    .venv\\Scripts\\python.exe gerar_hash_senha.py

A senha é pedida sem aparecer na tela (getpass) e NADA é gravado: o script só mostra a linha.
Cole a linha no .env. Enquanto ATHENA_SENHA_HASH existir e for válido, o login usa o hash;
para voltar a usar ATHENA_SENHA, basta apagar (ou comentar) a linha do hash.
"""

import getpass
import sys

from werkzeug.security import generate_password_hash


def gerar_linha(senha: str) -> str:
    """Linha pronta para o .env. Aspas simples: o python-dotenv não interpreta o "$" do hash."""
    return f"ATHENA_SENHA_HASH='{generate_password_hash(senha)}'"


def main() -> int:
    # O login remove espaços das pontas da senha digitada; o hash segue a mesma regra.
    senha = getpass.getpass("Senha da ATHENA (não aparece ao digitar): ").strip()
    if not senha:
        print("Senha vazia. Nada foi gerado.")
        return 1
    if getpass.getpass("Digite de novo para confirmar: ").strip() != senha:
        print("As senhas não conferem. Nada foi gerado.")
        return 1

    print("\nCole esta linha no seu .env (pode manter ATHENA_SENHA como reserva até testar):\n")
    print(gerar_linha(senha))
    print("\nDepois reinicie o servidor. O terminal deve mostrar: Login: senha com hash (ATHENA_SENHA_HASH).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
