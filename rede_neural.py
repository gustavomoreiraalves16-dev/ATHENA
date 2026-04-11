import json
import os
from typing import List, Tuple

import numpy as np


class RedeNeural:
    """
    Rede neural densa (MLP) implementada do zero com NumPy.

    Arquitetura:
    - Camadas configuráveis
    - Ativações ReLU e sigmoid
    - Backpropagation manual com regra da cadeia
    - Persistência de pesos em JSON
    """

    def __init__(
        self,
        tamanhos_camadas: List[int],
        ativacoes: List[str],
        taxa_aprendizado: float = 0.05,
        seed: int = 42,
    ) -> None:
        if len(tamanhos_camadas) < 2:
            raise ValueError("A rede precisa de ao menos camada de entrada e saída.")
        if len(ativacoes) != len(tamanhos_camadas) - 1:
            raise ValueError("Número de ativações deve ser igual ao número de camadas transformadoras.")

        self.tamanhos_camadas = list(tamanhos_camadas)
        self.ativacoes = list(ativacoes)
        self.taxa_aprendizado = taxa_aprendizado

        rng = np.random.default_rng(seed)
        self.pesos: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []

        for i in range(len(self.tamanhos_camadas) - 1):
            entrada = self.tamanhos_camadas[i]
            saida = self.tamanhos_camadas[i + 1]

            # Inicialização de He para camadas ReLU e escala moderada para sigmoid.
            escala = np.sqrt(2.0 / max(1, entrada)) if self.ativacoes[i] == "relu" else np.sqrt(1.0 / max(1, entrada))
            w = rng.normal(0.0, escala, size=(entrada, saida))
            b = np.zeros((1, saida), dtype=np.float64)

            self.pesos.append(w.astype(np.float64))
            self.biases.append(b)

    @property
    def dimensao_entrada(self) -> int:
        return self.tamanhos_camadas[0]

    @property
    def dimensao_saida(self) -> int:
        return self.tamanhos_camadas[-1]

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))

    def _sigmoid_derivada(self, z: np.ndarray) -> np.ndarray:
        s = self._sigmoid(z)
        return s * (1.0 - s)

    def _relu(self, z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    def _relu_derivada(self, z: np.ndarray) -> np.ndarray:
        return (z > 0.0).astype(np.float64)

    def _aplicar_ativacao(self, z: np.ndarray, nome: str) -> np.ndarray:
        if nome == "sigmoid":
            return self._sigmoid(z)
        if nome == "relu":
            return self._relu(z)
        raise ValueError(f"Ativação desconhecida: {nome}")

    def _derivada_ativacao(self, z: np.ndarray, nome: str) -> np.ndarray:
        if nome == "sigmoid":
            return self._sigmoid_derivada(z)
        if nome == "relu":
            return self._relu_derivada(z)
        raise ValueError(f"Ativação desconhecida: {nome}")

    def forward(self, x: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Propagação direta.

        Retorna listas de ativações e pré-ativações (z) para uso no backprop.
        a[0] = entrada.
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)

        ativacoes = [x.astype(np.float64)]
        zs: List[np.ndarray] = []

        a = ativacoes[0]
        for i, (w, b) in enumerate(zip(self.pesos, self.biases)):
            z = a @ w + b
            a = self._aplicar_ativacao(z, self.ativacoes[i])
            zs.append(z)
            ativacoes.append(a)

        return ativacoes, zs

    def prever(self, x: np.ndarray) -> np.ndarray:
        ativacoes, _ = self.forward(x)
        return ativacoes[-1]

    def _bce_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        Entropia cruzada binária média:
        L = -(1/m) * sum( y*log(p) + (1-y)*log(1-p) )
        """
        eps = 1e-9
        y_pred = np.clip(y_pred, eps, 1.0 - eps)
        loss = -np.mean(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))
        return float(loss)

    def train_step(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Um passo de treino por gradiente descendente.

        Backpropagation (regra da cadeia):
        1) Calcula erro na saída
        2) Propaga gradiente para camadas anteriores
        3) Atualiza pesos e biases
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if y.ndim == 1:
            y = y.reshape(1, -1)

        m = x.shape[0]
        ativacoes, zs = self.forward(x)
        y_pred = ativacoes[-1]
        loss = self._bce_loss(y_pred, y)

        grad_w: List[np.ndarray] = [np.zeros_like(w) for w in self.pesos]
        grad_b: List[np.ndarray] = [np.zeros_like(b) for b in self.biases]

        # Para BCE + sigmoid na saída: dL/dz = (a - y).
        delta = (y_pred - y)

        # Se a camada de saída não for sigmoid, aplicamos derivada explicitamente.
        if self.ativacoes[-1] != "sigmoid":
            delta = delta * self._derivada_ativacao(zs[-1], self.ativacoes[-1])

        delta = delta / max(1, m)

        for l in range(len(self.pesos) - 1, -1, -1):
            a_prev = ativacoes[l]

            grad_w[l] = a_prev.T @ delta
            grad_b[l] = np.sum(delta, axis=0, keepdims=True)

            if l > 0:
                delta = (delta @ self.pesos[l].T) * self._derivada_ativacao(zs[l - 1], self.ativacoes[l - 1])

        for l in range(len(self.pesos)):
            self.pesos[l] -= self.taxa_aprendizado * grad_w[l]
            self.biases[l] -= self.taxa_aprendizado * grad_b[l]

        return loss

    def ajustar_dimensao_io(
        self,
        nova_entrada: int,
        nova_saida: int,
        seed: int = 123,
        escala_novos_pesos: float = 0.01,
    ) -> None:
        """
        Expande dimensão de entrada/saída sem perder pesos já aprendidos.

        Isso permite crescimento de vocabulário online mantendo conhecimento anterior.
        """
        rng = np.random.default_rng(seed)

        if nova_entrada > self.dimensao_entrada:
            faltantes = nova_entrada - self.dimensao_entrada
            primeira = self.pesos[0]
            novas_linhas = rng.normal(0.0, escala_novos_pesos, size=(faltantes, primeira.shape[1]))
            self.pesos[0] = np.vstack([primeira, novas_linhas])
            self.tamanhos_camadas[0] = nova_entrada

        if nova_saida > self.dimensao_saida:
            faltantes = nova_saida - self.dimensao_saida
            ultima = self.pesos[-1]
            novas_colunas = rng.normal(0.0, escala_novos_pesos, size=(ultima.shape[0], faltantes))
            self.pesos[-1] = np.hstack([ultima, novas_colunas])

            novos_biases = np.zeros((1, faltantes), dtype=np.float64)
            self.biases[-1] = np.hstack([self.biases[-1], novos_biases])
            self.tamanhos_camadas[-1] = nova_saida

    def contar_parametros(self) -> int:
        total = 0
        for w, b in zip(self.pesos, self.biases):
            total += int(np.prod(w.shape))
            total += int(np.prod(b.shape))
        return total

    def salvar_pesos(self, caminho_arquivo: str) -> None:
        os.makedirs(os.path.dirname(caminho_arquivo), exist_ok=True)
        payload = {
            "tamanhos_camadas": self.tamanhos_camadas,
            "ativacoes": self.ativacoes,
            "taxa_aprendizado": self.taxa_aprendizado,
            "pesos": [w.tolist() for w in self.pesos],
            "biases": [b.tolist() for b in self.biases],
        }
        with open(caminho_arquivo, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def carregar_pesos(self, caminho_arquivo: str) -> bool:
        if not os.path.exists(caminho_arquivo):
            return False

        with open(caminho_arquivo, "r", encoding="utf-8") as f:
            payload = json.load(f)

        self.tamanhos_camadas = [int(v) for v in payload["tamanhos_camadas"]]
        self.ativacoes = list(payload["ativacoes"])
        self.taxa_aprendizado = float(payload.get("taxa_aprendizado", self.taxa_aprendizado))
        self.pesos = [np.array(w, dtype=np.float64) for w in payload["pesos"]]
        self.biases = [np.array(b, dtype=np.float64) for b in payload["biases"]]
        return True
