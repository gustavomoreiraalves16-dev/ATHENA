"""transformer.py — Motor Transformer decoder-only estilo GPT para o sistema ATHENA.

Versão   : 2.0.0-transformer
Arquitetura:
  • 4 blocos Transformer decoder-only empilhados
  • Dimensão do modelo (d_model): 128
  • Número de cabeças de atenção: 4 (d_k = 32 por cabeça)
  • Dimensão da camada oculta feed-forward: 512
  • Sequência máxima: 128 tokens
  • Geração autorregressiva via amostragem com temperatura
"""

import math
import os
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ---------------------------------------------------------------------------
# MultiHeadAttention
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """
    Atenção multi-cabeça (Multi-Head Attention).

    Divide o espaço de representação em h subgrupos (cabeças), aplica
    atenção escalonada em cada um separadamente e concatena os resultados:

        MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_O

    onde cada cabeça é:

        head_i = Atenção(Q·W_Q_i, K·W_K_i, V·W_V_i)
        Atenção(Q, K, V) = softmax(Q·K^T / √d_k) · V

    O fator √d_k evita que, em alta dimensão, os produtos internos cresçam
    muito e empurrem o softmax para regiões de gradiente muito pequeno.
    """

    def __init__(self, dim_modelo: int, num_cabecas: int) -> None:
        super().__init__()

        if dim_modelo % num_cabecas != 0:
            raise ValueError(
                f"dim_modelo ({dim_modelo}) deve ser divisível por "
                f"num_cabecas ({num_cabecas})."
            )

        self.num_cabecas = num_cabecas
        # d_k: dimensão de cada cabeça — quanto menor, mais cabeças paralelas
        self.dim_cabeca = dim_modelo // num_cabecas

        # Projeções lineares para Query, Key e Value (sem bias por simplicidade)
        self.proj_q = nn.Linear(dim_modelo, dim_modelo, bias=False)  # W_Q
        self.proj_k = nn.Linear(dim_modelo, dim_modelo, bias=False)  # W_K
        self.proj_v = nn.Linear(dim_modelo, dim_modelo, bias=False)  # W_V

        # Projeção de saída que funde as h cabeças de volta à dim_modelo
        self.proj_saida = nn.Linear(dim_modelo, dim_modelo, bias=False)  # W_O

    def forward(
        self,
        x: torch.Tensor,
        mascara: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Propagação direta da atenção multi-cabeça.

        Args:
            x      : tensor de entrada (batch, seq_len, dim_modelo)
            mascara: máscara causal booleana (seq_len, seq_len);
                     True indica posições a mascarar (futuras)

        Returns:
            Saída com mesma shape que x: (batch, seq_len, dim_modelo)
        """
        B, T, D = x.shape          # batch, comprimento da sequência, dim_modelo
        h = self.num_cabecas
        dk = self.dim_cabeca

        # Projeta x para Q, K, V e divide em h cabeças:
        # (B, T, D) → (B, T, h, dk) → (B, h, T, dk)
        Q = self.proj_q(x).view(B, T, h, dk).transpose(1, 2)
        K = self.proj_k(x).view(B, T, h, dk).transpose(1, 2)
        V = self.proj_v(x).view(B, T, h, dk).transpose(1, 2)

        # Pontuações de atenção: (B, h, T, T) = Q · K^T / √d_k
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(dk)

        # Máscara causal: posições futuras recebem -∞ antes do softmax,
        # tornando-se zero após a exponenciação — o modelo não "vê" o futuro
        if mascara is not None:
            scores = scores.masked_fill(
                mascara.unsqueeze(0).unsqueeze(0), float("-inf")
            )

        # Softmax converte pontuações em pesos de atenção (distribuição)
        pesos_atencao = F.softmax(scores, dim=-1)

        # Média ponderada dos valores: (B, h, T, dk)
        saida_cabecas = pesos_atencao @ V

        # Reagrupa cabeças: (B, h, T, dk) → (B, T, h·dk) = (B, T, D)
        saida = saida_cabecas.transpose(1, 2).contiguous().view(B, T, D)

        return self.proj_saida(saida)


# ---------------------------------------------------------------------------
# FeedForward
# ---------------------------------------------------------------------------

class FeedForward(nn.Module):
    """
    Rede feed-forward posicional (Position-wise FFN).

    Aplica duas transformações lineares com ativação ReLU entre elas:

        FFN(x) = max(0, x·W_1 + b_1) · W_2 + b_2

    A camada oculta (dim_ff = 512) é maior que d_model (128), criando um
    gargalo de expansão-contração que captura relações complexas entre tokens.
    """

    def __init__(self, dim_modelo: int, dim_ff: int) -> None:
        super().__init__()
        # Expansão: projeta dim_modelo → dim_ff (aumenta capacidade)
        self.linear1 = nn.Linear(dim_modelo, dim_ff)
        # Contração: projeta dim_ff → dim_modelo (retorna à dimensão original)
        self.linear2 = nn.Linear(dim_ff, dim_modelo)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ReLU = max(0, z): introduz não-linearidade zerando ativações negativas
        return self.linear2(F.relu(self.linear1(x)))


# ---------------------------------------------------------------------------
# TransformerBlock
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """
    Bloco Transformer decoder-only.

    Combina atenção causal, feed-forward e conexões residuais com Layer Norm.

    Ordem Pre-LN (mais estável numericamente que a Post-LN original):
      1. x = x + Atenção( LayerNorm(x) )
      2. x = x + FFN( LayerNorm(x) )

    Conexões residuais (x + f(x)) permitem que o gradiente flua diretamente
    pelas camadas sem ser multiplicado repetidamente — solução do problema do
    gradiente que desaparece em redes profundas.

    Layer Normalization:
        LN(x) = (x − μ) / σ · γ + β
    onde γ e β são parâmetros aprendíveis e a normalização ocorre ao longo
    da dimensão do modelo (não do batch).
    """

    def __init__(self, dim_modelo: int, num_cabecas: int, dim_ff: int) -> None:
        super().__init__()

        self.atencao = MultiHeadAttention(dim_modelo, num_cabecas)
        self.ff = FeedForward(dim_modelo, dim_ff)

        # Layer Norm aplicada ANTES de cada sub-camada (Pre-LN)
        self.norm1 = nn.LayerNorm(dim_modelo)  # norma antes da atenção
        self.norm2 = nn.LayerNorm(dim_modelo)  # norma antes do FFN

    def forward(
        self,
        x: torch.Tensor,
        mascara: torch.Tensor = None,
    ) -> torch.Tensor:
        # Sub-camada 1: atenção com conexão residual
        x = x + self.atencao(self.norm1(x), mascara)
        # Sub-camada 2: feed-forward com conexão residual
        x = x + self.ff(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# AthenaTransformer
# ---------------------------------------------------------------------------

class AthenaTransformer(nn.Module):
    """
    Transformer decoder-only estilo GPT para o sistema ATHENA.

    Arquitetura completa:
      • 4 blocos Transformer decoder empilhados
      • d_model = 128  (dimensão de todas as representações intermediárias)
      • h = 4 cabeças  (d_k = d_model / h = 32 por cabeça)
      • d_ff = 512      (dimensão oculta da camada feed-forward)
      • max_seq = 128   (comprimento máximo da janela de contexto)
      • Embedding de tokens aprendível  (vocab × d_model)
      • Embedding posicional aprendível (max_seq × d_model)
      • Projeção linear de saída         (d_model → vocab)

    Geração autorregressiva:
        Dado um contexto de tokens [t_1, ..., t_n], o modelo prevê t_{n+1}
        usando atenção causal (cada posição só enxerga posições anteriores).
        O próximo token é amostrado da distribuição de probabilidades obtida
        via softmax(logits / temperatura), e o processo se repete até
        max_tokens tokens gerados.
    """

    DIM_MODELO: int = 128
    NUM_CABECAS: int = 4
    NUM_BLOCOS: int = 4
    DIM_FF: int = 512
    MAX_SEQ: int = 128

    def __init__(self, tamanho_vocab: int) -> None:
        super().__init__()

        self.tamanho_vocab = tamanho_vocab

        # Tabela de embeddings de tokens: cada linha é a representação densa
        # de um token — E_token ∈ ℝ^{vocab × d_model}
        self.embedding_tokens = nn.Embedding(tamanho_vocab, self.DIM_MODELO)

        # Embedding posicional aprendível: fornece ao modelo a noção de ordem
        # E_pos ∈ ℝ^{max_seq × d_model}; sem isso, atenção trataria todas as
        # posições como equivalentes (a operação é invariante por permutação)
        self.embedding_pos = nn.Embedding(self.MAX_SEQ, self.DIM_MODELO)

        # Pilha de NUM_BLOCOS blocos Transformer (atenção + FFN por bloco)
        self.blocos = nn.ModuleList([
            TransformerBlock(self.DIM_MODELO, self.NUM_CABECAS, self.DIM_FF)
            for _ in range(self.NUM_BLOCOS)
        ])

        # Normalização final antes da projeção de vocabulário
        self.norm_final = nn.LayerNorm(self.DIM_MODELO)

        # Projeção linear para logits do vocabulário:
        # h_t ∈ ℝ^{d_model} → logits ∈ ℝ^{vocab}
        # Sem bias para manter simetria com o embedding de tokens
        self.proj_saida = nn.Linear(self.DIM_MODELO, tamanho_vocab, bias=False)

        # Otimizador Adam: adaptativo, robusto à escala dos gradientes
        # lr = 0.001 é o padrão recomendado para transformers pequenos
        self._criar_otimizador()

    # ------------------------------------------------------------------
    # Infraestrutura interna
    # ------------------------------------------------------------------

    def _criar_otimizador(self) -> None:
        """Inicializa (ou reinicializa) o otimizador Adam com lr=0.001."""
        self.otimizador = optim.Adam(self.parameters(), lr=0.001)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """
        Propagação direta do Transformer.

        Fluxo:
          ids → embedding_tokens + embedding_pos
              → blocos Transformer (com máscara causal)
              → norm_final
              → proj_saida
              → logits

        Args:
            ids: tensor de IDs de tokens (batch, seq_len)
                 seq_len é truncado a MAX_SEQ automaticamente

        Returns:
            Logits (batch, seq_len, tamanho_vocab) — pontuações não-normalizadas
            de cada token do vocabulário em cada posição da sequência.
        """
        # Trunca a sequência ao tamanho máximo suportado pelo embedding posicional
        ids = ids[:, : self.MAX_SEQ]
        B, T = ids.shape

        # Índices de posição [0, 1, ..., T-1]
        posicoes = torch.arange(T, device=ids.device)

        # Representação inicial: soma do embedding de token com o posicional
        # h_i = E_token[token_i] + E_pos[i]
        x = self.embedding_tokens(ids) + self.embedding_pos(posicoes)

        # Máscara causal triangular superior:
        # mascara[i, j] = True se j > i  (token i não pode ver token j futuro)
        # Isso garante que a previsão de t_{i+1} só use t_1, ..., t_i
        mascara = torch.triu(
            torch.ones(T, T, device=ids.device, dtype=torch.bool),
            diagonal=1,
        )

        # Propaga pelos blocos Transformer
        for bloco in self.blocos:
            x = bloco(x, mascara)

        # Normalização final e projeção para o vocabulário
        x = self.norm_final(x)
        return self.proj_saida(x)

    # ------------------------------------------------------------------
    # Treinamento
    # ------------------------------------------------------------------

    def treinar_sequencia(self, ids: List[int], epocas: int = 20) -> float:
        """
        Treina o modelo em uma sequência de IDs usando previsão do próximo token.

        Estratégia Language Model (LM):
          Dado N tokens [t_1, t_2, ..., t_N]:
            • Entrada (x): [t_1, ..., t_{N-1}]  — todos menos o último
            • Alvo   (y): [t_2, ..., t_N]        — todos menos o primeiro
          Objetivo: minimizar a entropia cruzada média sobre todas as posições:
            L = -(1/N) · Σ_i log P(t_{i+1} | t_1, ..., t_i)

        O gradiente é calculado por backpropagation e o otimizador Adam
        atualiza os parâmetros. Gradient clipping (norma ≤ 1.0) evita
        explosão de gradientes em sequências longas.

        Args:
            ids   : lista de IDs de tokens da sequência completa (entrada + saída
                    concatenados)
            epocas: número de passos de gradient descent

        Returns:
            Valor escalar da loss na última época (cross-entropy em nats)
        """
        if len(ids) < 2:
            return 0.0

        # Trunca para MAX_SEQ+1 tokens (precisamos de 1 extra para o alvo)
        ids_trunc = ids[: self.MAX_SEQ + 1]

        self.train()
        ultima_loss = 0.0

        # Formato esperado por F.cross_entropy:
        #   logits : (N, C) onde N = comprimento da sequência, C = vocab
        #   alvos  : (N,)   índices inteiros das classes corretas
        x = torch.tensor([ids_trunc[:-1]], dtype=torch.long)  # (1, seq_len)
        y = torch.tensor(ids_trunc[1:], dtype=torch.long)     # (seq_len,)

        for _ in range(max(1, epocas)):
            self.otimizador.zero_grad()

            logits = self(x)                             # (1, seq_len, vocab)
            loss = F.cross_entropy(logits.squeeze(0), y)  # escalar

            loss.backward()

            # Gradient clipping: limita a norma L2 dos gradientes a 1.0
            # Evita "explosão" que desestabilizaria o treino em passos grandes
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)

            self.otimizador.step()
            ultima_loss = loss.item()

        self.eval()
        return ultima_loss

    # ------------------------------------------------------------------
    # Geração
    # ------------------------------------------------------------------

    def gerar(
        self,
        contexto: List[int],
        max_tokens: int = 50,
        temperatura: float = 0.8,
    ) -> List[int]:
        """
        Gera tokens novos dado um contexto inicial, por amostragem com temperatura.

        Amostragem com temperatura:
          A temperatura T reescala os logits antes da distribuição softmax:
            P(t_i) = softmax(logits_i / T)

          • T < 1.0 → distribuição mais concentrada (mais determinístico)
          • T = 1.0 → distribuição original do modelo
          • T > 1.0 → distribuição mais uniforme (mais criativo/aleatório)
          Padrão T = 0.8: respostas coerentes com leve criatividade.

        O algoritmo é autorregressivo:
          Para cada passo i:
            1. Passa os últimos MAX_SEQ tokens pelo modelo → logits
            2. Extrai logits da última posição
            3. Aplica temperatura e softmax → distribuição de probabilidade
            4. Amostra um token  usando torch.multinomial
            5. Acrescenta o token ao contexto e repete

        Args:
            contexto   : lista de IDs de tokens do contexto inicial (pergunta)
            max_tokens : número máximo de tokens novos a gerar
            temperatura: controla criatividade vs. coerência

        Returns:
            Lista de IDs de tokens gerados (não inclui o contexto original)
        """
        self.eval()

        # Janela de contexto inicial (truncada ao máximo suportado)
        janela: List[int] = list(contexto[: self.MAX_SEQ])
        tokens_gerados: List[int] = []

        with torch.no_grad():
            for _ in range(max_tokens):
                # Usa os últimos MAX_SEQ tokens como janela deslizante
                contexto_atual = janela[-self.MAX_SEQ:]
                x = torch.tensor([contexto_atual], dtype=torch.long)

                logits = self(x)                   # (1, seq_len, vocab)
                logits_ultimo = logits[0, -1, :]   # (vocab,) — última posição

                # Divisão pela temperatura reescala os logits:
                # temperatura alta → aplana a distribuição (mais aleatoriedade)
                # temperatura baixa→ aguça o pico do token mais provável
                logits_temp = logits_ultimo / max(float(temperatura), 1e-7)

                # Softmax: P_i = exp(l_i / T) / Σ_j exp(l_j / T)
                probs = F.softmax(logits_temp, dim=-1)

                # Amostra um token da distribuição categórica
                proximo = int(torch.multinomial(probs, num_samples=1).item())

                tokens_gerados.append(proximo)
                janela.append(proximo)

                # Token de padding (ID=0) funciona como marcador de fim de sequência
                if proximo == 0:
                    break

        return tokens_gerados

    # ------------------------------------------------------------------
    # Utilitários
    # ------------------------------------------------------------------

    def contar_parametros(self) -> int:
        """
        Conta o total de parâmetros treináveis do modelo.

        Returns:
            Número total de escalares (pesos + biases) com requires_grad=True
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def ajustar_dimensao_io(
        self,
        novo_tamanho_vocab: int,
        _ignorado: int = 0,
    ) -> None:
        """
        Expande o vocabulário do Transformer quando novos tokens são adicionados.

        Mantém compatibilidade com a interface RedeNeural.ajustar_dimensao_io().

        Operação matemática:
          • E_token : ℝ^{vocab × d_model} → ℝ^{novo_vocab × d_model}
          • W_saida : ℝ^{d_model × vocab} → ℝ^{d_model × novo_vocab}
          Os pesos dos tokens existentes são preservados intactos;
          os novos tokens são inicializados com N(0, 0.01) para aprendizado suave.
          O otimizador é recriado para incorporar os novos parâmetros.

        Args:
            novo_tamanho_vocab: novo tamanho total do vocabulário
            _ignorado         : parâmetro ignorado (compat. com assinatura anterior)
        """
        if novo_tamanho_vocab <= self.tamanho_vocab:
            return

        with torch.no_grad():
            # --- Expande embedding de tokens ---
            peso_emb = self.embedding_tokens.weight.data  # (vocab, DIM)
            novo_emb = nn.Embedding(novo_tamanho_vocab, self.DIM_MODELO)
            nn.init.normal_(novo_emb.weight, mean=0.0, std=0.01)
            # Copia pesos dos tokens já conhecidos
            novo_emb.weight.data[: self.tamanho_vocab] = peso_emb
            self.embedding_tokens = novo_emb

            # --- Expande projeção de saída ---
            peso_proj = self.proj_saida.weight.data  # (vocab, DIM)
            nova_proj = nn.Linear(self.DIM_MODELO, novo_tamanho_vocab, bias=False)
            nn.init.normal_(nova_proj.weight, std=0.01)
            nova_proj.weight.data[: self.tamanho_vocab] = peso_proj
            self.proj_saida = nova_proj

        self.tamanho_vocab = novo_tamanho_vocab

        # Recria otimizador: necessário pois existem agora novos parâmetros
        # que não faziam parte do grupo de parâmetros anterior
        self._criar_otimizador()

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------

    def salvar(self, caminho: str) -> None:
        """
        Salva o estado completo do modelo usando torch.save.

        O checkpoint inclui:
          • tamanho_vocab  : para reconstruir o modelo com a dimensão correta
          • state_dict     : todos os pesos e biases dos parâmetros
          • otimizador_state: estado interno do Adam (momentos, variâncias)

        Args:
            caminho: caminho do arquivo .pt onde salvar
        """
        pasta = os.path.dirname(caminho)
        if pasta:
            os.makedirs(pasta, exist_ok=True)

        torch.save(
            {
                "tamanho_vocab": self.tamanho_vocab,
                "state_dict": self.state_dict(),
                "otimizador_state": self.otimizador.state_dict(),
            },
            caminho,
        )

    def salvar_pesos(self, caminho: str) -> None:
        """
        Compatibilidade com a interface RedeNeural.salvar_pesos().

        Salva data/transformer.pt no mesmo diretório do caminho fornecido,
        independentemente do nome do arquivo referência.

        Args:
            caminho: caminho de referência (apenas o diretório é utilizado)
        """
        pasta = os.path.dirname(caminho) or "data"
        self.salvar(os.path.join(pasta, "transformer.pt"))

    def carregar_pesos(self, caminho: str) -> bool:
        """
        Compatibilidade com a interface RedeNeural.carregar_pesos().

        Tenta carregar data/transformer.pt no diretório do caminho fornecido.
        Trata automaticamente diferenças de tamanho de vocabulário entre o
        checkpoint e a instância atual:

          • vocab_salvo == vocab_atual → carrega diretamente
          • vocab_salvo >  vocab_atual → expande instância, depois carrega
          • vocab_salvo <  vocab_atual → carregamento parcial:
              copia pesos dimensão-compatíveis, preserva novos tokens intactos

        Args:
            caminho: caminho de referência (apenas o diretório é utilizado)

        Returns:
            True se o carregamento foi bem-sucedido, False caso contrário
        """
        pasta = os.path.dirname(caminho) or "data"
        caminho_pt = os.path.join(pasta, "transformer.pt")

        if not os.path.exists(caminho_pt):
            return False

        try:
            dados = torch.load(
                caminho_pt, map_location="cpu", weights_only=False
            )
            vocab_salvo = int(dados["tamanho_vocab"])
            state_dict_salvo = dados["state_dict"]

            if vocab_salvo == self.tamanho_vocab:
                # Caso normal: vocabulários idênticos — carregamento direto
                self.load_state_dict(state_dict_salvo)

            elif vocab_salvo > self.tamanho_vocab:
                # O checkpoint foi salvo com vocab maior (crescimento anterior):
                # expande a instância atual para o tamanho certo, depois carrega
                self.ajustar_dimensao_io(vocab_salvo)
                self.load_state_dict(state_dict_salvo)

            else:
                # vocab_salvo < self.tamanho_vocab:
                # O vocab atual cresceu fora do ciclo de save (p.ex. crash).
                # Faz carregamento parcial: cria modelo temp com o vocab do
                # checkpoint, extrai pesos e copia as fatias compatíveis.
                modelo_temp = AthenaTransformer(vocab_salvo)
                modelo_temp.load_state_dict(state_dict_salvo)
                v = vocab_salvo
                with torch.no_grad():
                    self.embedding_tokens.weight[:v] = (
                        modelo_temp.embedding_tokens.weight
                    )
                    self.proj_saida.weight[:v] = modelo_temp.proj_saida.weight
                    for bloco_s, bloco_t in zip(self.blocos, modelo_temp.blocos):
                        bloco_s.load_state_dict(bloco_t.state_dict())
                    self.norm_final.load_state_dict(
                        modelo_temp.norm_final.state_dict()
                    )
                    self.embedding_pos.load_state_dict(
                        modelo_temp.embedding_pos.state_dict()
                    )
                return True

            # Tenta restaurar o estado do otimizador (pode falhar se estrutura
            # mudou — neste caso simplesmente recomeça com estado fresco)
            try:
                self.otimizador.load_state_dict(dados["otimizador_state"])
            except Exception:
                pass

            return True

        except Exception:
            return False
