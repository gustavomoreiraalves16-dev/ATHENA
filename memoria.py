import json
import os
from datetime import datetime
from typing import Any, Dict, List


class MemoriaAthena:
    """
    Camada de persistência em JSON para memória da ATHENA.

    Estrutura armazenada:
    - historico_conversas
    - fatos
    - preferencias
    - padroes
    - estudos
    """

    def __init__(self, caminho_arquivo: str = "data/memoria.json") -> None:
        self.caminho_arquivo = caminho_arquivo
        self.dados: Dict[str, List[Dict[str, Any]]] = {
            "historico_conversas": [],
            "fatos": [],
            "preferencias": [],
            "padroes": [],
            "estudos": [],
        }

    def _agora(self) -> str:
        return datetime.now().strftime("%d/%m/%Y %H:%M:%S")

    def carregar(self) -> bool:
        if not os.path.exists(self.caminho_arquivo):
            return False

        with open(self.caminho_arquivo, "r", encoding="utf-8") as f:
            payload = json.load(f)

        # Mantemos compatibilidade com versões antigas, preenchendo campos faltantes.
        base = {
            "historico_conversas": [],
            "fatos": [],
            "preferencias": [],
            "padroes": [],
            "estudos": [],
        }
        base.update(payload)
        self.dados = base
        return True

    def salvar(self) -> None:
        os.makedirs(os.path.dirname(self.caminho_arquivo), exist_ok=True)
        with open(self.caminho_arquivo, "w", encoding="utf-8") as f:
            json.dump(self.dados, f, ensure_ascii=False, indent=2)

    def registrar_conversa(
        self,
        usuario: str,
        athena: str,
        feedback: str = "",
        resposta_correta: str = "",
    ) -> None:
        self.dados["historico_conversas"].append(
            {
                "data_hora": self._agora(),
                "usuario": usuario,
                "athena": athena,
                "feedback": feedback,
                "resposta_correta": resposta_correta,
            }
        )

    def adicionar_fato(self, conteudo: str, fonte: str = "usuario") -> None:
        self.dados["fatos"].append(
            {
                "data_hora": self._agora(),
                "conteudo": conteudo,
                "fonte": fonte,
            }
        )

    def adicionar_preferencia(self, conteudo: str) -> None:
        self.dados["preferencias"].append(
            {
                "data_hora": self._agora(),
                "conteudo": conteudo,
            }
        )

    def adicionar_padrao(self, conteudo: str) -> None:
        self.dados["padroes"].append(
            {
                "data_hora": self._agora(),
                "conteudo": conteudo,
            }
        )

    def adicionar_estudo(self, conteudo: str) -> None:
        self.dados["estudos"].append(
            {
                "data_hora": self._agora(),
                "conteudo": conteudo,
            }
        )

    def buscar(self, palavra_chave: str) -> Dict[str, List[Dict[str, Any]]]:
        """Busca textual simples por palavra-chave em todos os blocos de memória."""
        chave = (palavra_chave or "").strip().lower()
        resultado: Dict[str, List[Dict[str, Any]]] = {
            "historico_conversas": [],
            "fatos": [],
            "preferencias": [],
            "padroes": [],
            "estudos": [],
        }

        if not chave:
            return resultado

        for secao, itens in self.dados.items():
            for item in itens:
                texto_item = json.dumps(item, ensure_ascii=False).lower()
                if chave in texto_item:
                    resultado[secao].append(item)

        return resultado

    def total_memorias(self) -> int:
        return sum(len(v) for v in self.dados.values())
