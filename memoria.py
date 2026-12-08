import json
import os
import re
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple


def normalizar_fato(texto: str) -> str:
    """Minúsculas e espaços simples, sem ponto final: para comparar fatos repetidos."""
    return " ".join(str(texto or "").lower().split()).rstrip(".")


class MemoriaAthena:
    """
    Camada de persistência em JSON para memória da ATHENA.

    Estrutura armazenada:
    - historico_conversas
    - fatos (id, conteudo, data_hora, fonte: "conversa" ou "usuario")
    - proximo_id_fato (número inteiro: contador do próximo id de fato, nunca reaproveitado)
    - preferencias
    - padroes
    - estudos

    Thread-safe: o chat e a extração de fatos em segundo plano podem alterar e
    gravar a memória ao mesmo tempo; tudo passa pelo mesmo lock.
    """

    def __init__(self, caminho_arquivo: str = "data/memoria.json") -> None:
        self.caminho_arquivo = caminho_arquivo
        self.lock = threading.RLock()
        # Remoções de fatos nesta execução: (geração, conteúdo normalizado). Permite à extração
        # em andamento saber que um fato foi esquecido enquanto ela esperava o modelo.
        self.geracao_remocoes = 0
        self._remocoes: List[Tuple[int, str]] = []
        # Seções são listas; "proximo_id_fato" é o único valor que não é lista.
        self.dados: Dict[str, Any] = {
            "historico_conversas": [],
            "fatos": [],
            "preferencias": [],
            "padroes": [],
            "estudos": [],
            "proximo_id_fato": 1,
        }

    def _agora(self) -> str:
        return datetime.now().strftime("%d/%m/%Y %H:%M:%S")

    def carregar(self) -> bool:
        if not os.path.exists(self.caminho_arquivo):
            return False

        try:
            with open(self.caminho_arquivo, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError) as erro:
            # Não sobe com memória vazia por cima do arquivo do Gustavo: para com instrução clara.
            raise RuntimeError(
                f"{self.caminho_arquivo} está corrompido ({erro}). Nada foi alterado. "
                "Restaure uma cópia de data/arquivo/ (ou o .tmp ao lado, se existir) e suba de novo."
            ) from erro
        if not isinstance(payload, dict):
            raise RuntimeError(f"{self.caminho_arquivo} não tem o formato esperado (objeto JSON). Nada foi alterado.")

        # Mantemos compatibilidade com versões antigas, preenchendo campos faltantes.
        base = {
            "historico_conversas": [],
            "fatos": [],
            "preferencias": [],
            "padroes": [],
            "estudos": [],
        }
        base.update(payload)
        with self.lock:
            self.dados = base
            # Arquivos antigos não têm o contador: começa logo acima do maior id existente.
            # Um contador inválido ou abaixo do maior id existente também é corrigido.
            contador = self.dados.get("proximo_id_fato")
            minimo = self._maior_numero_fato() + 1
            if not isinstance(contador, int) or isinstance(contador, bool) or contador < minimo:
                self.dados["proximo_id_fato"] = minimo
            # Fatos de versões antigas sem id recebem um id (persistido no próximo salvar()).
            for fato in self.dados["fatos"]:
                if isinstance(fato, dict) and not fato.get("id"):
                    fato["id"] = self._proximo_id_fato()
        return True

    def salvar(self) -> None:
        """Grava de forma atômica: escreve num .tmp e troca, para não corromper o JSON."""
        pasta = os.path.dirname(self.caminho_arquivo)
        if pasta:
            os.makedirs(pasta, exist_ok=True)
        temporario = f"{self.caminho_arquivo}.tmp"
        with self.lock:
            with open(temporario, "w", encoding="utf-8") as f:
                json.dump(self.dados, f, ensure_ascii=False, indent=2)
            os.replace(temporario, self.caminho_arquivo)

    def registrar_conversa(
        self,
        usuario: str,
        athena: str,
        feedback: str = "",
        resposta_correta: str = "",
    ) -> None:
        with self.lock:
            self.dados["historico_conversas"].append(
                {
                    "data_hora": self._agora(),
                    "usuario": usuario,
                    "athena": athena,
                    "feedback": feedback,
                    "resposta_correta": resposta_correta,
                }
            )

    def registrar_feedback(
        self,
        usuario: str,
        athena: str,
        feedback: str,
        resposta_correta: str = "",
    ) -> bool:
        """
        Atualiza a troca já gravada pelo /mensagem com o feedback (e a correção, se houver).

        Procura do fim para o começo a última entrada com a mesma pergunta e resposta.
        Se não encontrar, cria uma entrada nova para o feedback não se perder.
        Retorna True se atualizou uma entrada existente.
        """
        usuario_norm = (usuario or "").strip()
        athena_norm = (athena or "").strip()
        with self.lock:
            for item in reversed(self.dados["historico_conversas"]):
                if (
                    str(item.get("usuario", "")).strip() == usuario_norm
                    and str(item.get("athena", "")).strip() == athena_norm
                ):
                    item["feedback"] = feedback
                    item["resposta_correta"] = resposta_correta
                    return True

            self.registrar_conversa(usuario, athena, feedback=feedback, resposta_correta=resposta_correta)
            return False

    def _maior_numero_fato(self) -> int:
        """Maior número entre os ids "fNNN" dos fatos existentes (0 se não houver)."""
        maior = 0
        for fato in self.dados.get("fatos", []):
            if not isinstance(fato, dict):
                continue
            encontrado = re.fullmatch(r"f(\d+)", str(fato.get("id", "")))
            if encontrado:
                maior = max(maior, int(encontrado.group(1)))
        return maior

    def _proximo_id_fato(self) -> str:
        """
        Próximo id de fato ("f001", "f002"...) a partir do contador gravado no memoria.json.

        O contador só cresce, então um id removido (esquecido ou substituído) nunca volta,
        nem depois de reiniciar. Por segurança, também fica acima do maior id existente.
        """
        contador = self.dados.get("proximo_id_fato")
        if not isinstance(contador, int) or isinstance(contador, bool):
            contador = 1
        numero = max(contador, self._maior_numero_fato() + 1)
        self.dados["proximo_id_fato"] = numero + 1
        return f"f{numero:03d}"

    def adicionar_fato(self, conteudo: str, fonte: str = "usuario") -> str:
        """Salva um fato sobre o Gustavo e devolve o id gerado. fonte: "conversa" ou "usuario"."""
        with self.lock:
            id_fato = self._proximo_id_fato()
            self.dados["fatos"].append(
                {
                    "id": id_fato,
                    "conteudo": conteudo,
                    "data_hora": self._agora(),
                    "fonte": fonte,
                }
            )
            return id_fato

    def remover_fato(self, id_fato: str) -> bool:
        """Remove o fato com esse id. Retorna True se removeu."""
        alvo = (id_fato or "").strip().lower()
        with self.lock:
            fatos = self.dados["fatos"]
            for indice, fato in enumerate(fatos):
                if isinstance(fato, dict) and str(fato.get("id", "")).lower() == alvo:
                    del fatos[indice]
                    self.geracao_remocoes += 1
                    self._remocoes.append((self.geracao_remocoes, normalizar_fato(fato.get("conteudo", ""))))
                    del self._remocoes[:-500]
                    return True
            return False

    def removidos_desde(self, geracao: int) -> Set[str]:
        """Conteúdos (normalizados) de fatos removidos depois da geração informada."""
        with self.lock:
            return {conteudo for g, conteudo in self._remocoes if g > geracao}

    def fatos_recentes(self, limite: int) -> List[Dict[str, Any]]:
        """Cópia dos `limite` fatos mais recentes (do mais antigo ao mais novo)."""
        with self.lock:
            fatos = self.dados["fatos"][-limite:] if limite > 0 else []
            return [dict(fato) for fato in fatos if isinstance(fato, dict)]

    def total_fatos(self) -> int:
        with self.lock:
            return len(self.dados["fatos"])

    def adicionar_padrao(self, conteudo: str) -> None:
        with self.lock:
            self.dados["padroes"].append(
                {
                    "data_hora": self._agora(),
                    "conteudo": conteudo,
                }
            )

    def adicionar_estudo(self, conteudo: str) -> None:
        with self.lock:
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

        with self.lock:
            for secao, itens in self.dados.items():
                if not isinstance(itens, list):
                    continue
                for item in itens:
                    texto_item = json.dumps(item, ensure_ascii=False).lower()
                    if chave in texto_item:
                        resultado.setdefault(secao, []).append(item)

        return resultado

    def total_memorias(self) -> int:
        with self.lock:
            return sum(len(v) for v in self.dados.values() if isinstance(v, list))
