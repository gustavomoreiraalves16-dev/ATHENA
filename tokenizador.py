import json
import os
import re
from typing import Callable, Dict, List


class Tokenizador:
    """
    Tokenizador simples para português brasileiro com vocabulário persistente em JSON.

    A estratégia é baseada em separação por padrão regex, preservando letras acentuadas,
    números e apóstrofos. O vocabulário cresce conforme novos textos são vistos.
    """

    PAD = "<PAD>"
    UNK = "<UNK>"

    def __init__(self) -> None:
        self.token_para_id: Dict[str, int] = {}
        self.id_para_token: Dict[int, str] = {}
        self._callbacks_vocab_cresceu: List[Callable[[int, int], None]] = []
        self._inicializar_tokens_especiais()

    def registrar_callback_vocab_cresceu(self, callback: Callable[[int, int], None]) -> None:
        """Registra callback chamado sempre que o vocabulário aumenta de tamanho."""
        self._callbacks_vocab_cresceu.append(callback)

    def _inicializar_tokens_especiais(self) -> None:
        """Garante a presença de tokens especiais para padding e desconhecidos."""
        self.token_para_id = {self.PAD: 0, self.UNK: 1}
        self.id_para_token = {0: self.PAD, 1: self.UNK}

    @property
    def tamanho_vocab(self) -> int:
        return len(self.token_para_id)

    def tokenizar(self, texto: str) -> List[str]:
        """
        Converte texto em lista de tokens.

        O padrão abaixo captura palavras com caracteres latinos acentuados, números
        e apóstrofos para manter boa compatibilidade com português brasileiro.
        """
        if not texto:
            return []
        return re.findall(r"[a-zA-ZÀ-ÖØ-öø-ÿ0-9']+", texto.lower())

    def adicionar_token(self, token: str) -> int:
        """Adiciona token ao vocabulário e retorna seu id."""
        if token not in self.token_para_id:
            tamanho_anterior = len(self.token_para_id)
            novo_id = len(self.token_para_id)
            self.token_para_id[token] = novo_id
            self.id_para_token[novo_id] = token

            tamanho_atual = len(self.token_para_id)
            for callback in self._callbacks_vocab_cresceu:
                callback(tamanho_anterior, tamanho_atual)
        return self.token_para_id[token]

    def construir_vocab(self, textos: List[str]) -> None:
        """Expande o vocabulário a partir de uma lista de textos."""
        for texto in textos:
            for token in self.tokenizar(texto):
                self.adicionar_token(token)

    def codificar(self, texto: str, expandir_vocab: bool = True) -> List[int]:
        """Transforma texto em ids de tokens."""
        ids: List[int] = []
        for token in self.tokenizar(texto):
            if expandir_vocab:
                ids.append(self.adicionar_token(token))
            else:
                ids.append(self.token_para_id.get(token, self.token_para_id[self.UNK]))
        return ids

    def decodificar(self, ids: List[int]) -> str:
        """Transforma ids em texto, ignorando tokens especiais."""
        tokens = []
        for idx in ids:
            token = self.id_para_token.get(idx, self.UNK)
            if token not in (self.PAD, self.UNK):
                tokens.append(token)
        return " ".join(tokens)

    def salvar_vocab(self, caminho_arquivo: str) -> None:
        """Salva vocabulário em JSON sem perder acentos."""
        os.makedirs(os.path.dirname(caminho_arquivo), exist_ok=True)
        payload = {
            "token_para_id": self.token_para_id,
            "id_para_token": {str(k): v for k, v in self.id_para_token.items()},
        }
        with open(caminho_arquivo, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def carregar_vocab(self, caminho_arquivo: str) -> bool:
        """Carrega vocabulário de JSON. Retorna True se arquivo existir."""
        if not os.path.exists(caminho_arquivo):
            return False

        with open(caminho_arquivo, "r", encoding="utf-8") as f:
            payload = json.load(f)

        self.token_para_id = {k: int(v) for k, v in payload.get("token_para_id", {}).items()}
        self.id_para_token = {int(k): v for k, v in payload.get("id_para_token", {}).items()}

        # Garantia de robustez: se arquivo antigo não tiver especiais, reintroduzimos.
        if self.PAD not in self.token_para_id or self.UNK not in self.token_para_id:
            itens = sorted(self.token_para_id.items(), key=lambda x: x[1])
            self._inicializar_tokens_especiais()
            for token, _ in itens:
                if token not in (self.PAD, self.UNK):
                    self.adicionar_token(token)

        return True
