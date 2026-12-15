"""
Base Predictor Class - Classe base abstrata para os preditores espaciais

Autor: Carlos Bandeira
Código desenvolvido com apoio de IA (Claude) e revisto pelo autor.

Tem tudo o que é comum a todos os preditores (vizinhos, bordas, codificar e
descodificar). Cada preditor concreto só tem de implementar o método prever().

Interface:
    p = Average()                         # ou MED(), GAP()
    residuos = p.codificar(canal)         # compressão
    canal    = p.descodificar(residuos)   # descompressão

    canal    : array 2D (altura x largura) de inteiros — um canal R, G, B ou Y/Cb/Cr
    residuos : array 2D do mesmo tamanho, int32, com e = X - previsão
    Para canais com outra gama (ex.: Cb, Cr da RCT, de -255 a 255):
        p = Average(minimo=-255, maximo=255)

Garantia: p.descodificar(p.codificar(canal)) == canal   (sem perdas)
"""

from abc import ABC, abstractmethod
import numpy as np


class Preditor(ABC):
    """Classe base abstrata para os preditores espaciais."""

    nome = "base"

    def __init__(self, minimo=0, maximo=255):
        self.minimo = minimo
        self.maximo = maximo
        self.meio = (minimo + maximo) // 2          # previsão do 1.º píxel (sem vizinhos)

    # -----------------------------------------------------------------
    # Vizinhos causais
    # -----------------------------------------------------------------
    #           NN   NNE
    #      NW   N    NE
    #  WW  W    X              W = A (esquerda)   N = B (cima)   NW = C (diagonal)
    #
    # Só se usam píxeis JÁ codificados, para que o descodificador consiga calcular
    # exatamente os mesmos vizinhos. Fora da imagem usa-se o vizinho disponível
    # mais próximo; no píxel (0,0) usa-se o meio da gama.
    def vizinhos(self, x, i, j, largura):
        """x é uma lista de listas (mais rápido do que indexar arrays numpy num ciclo)."""
        if j > 0:
            W = x[i][j - 1]
        elif i > 0:
            W = x[i - 1][j]
        else:
            W = self.meio
        N = x[i - 1][j] if i > 0 else W
        NW = x[i - 1][j - 1] if (i > 0 and j > 0) else N
        NE = x[i - 1][j + 1] if (i > 0 and j < largura - 1) else N
        WW = x[i][j - 2] if j > 1 else W
        NN = x[i - 2][j] if i > 1 else N
        NNE = x[i - 2][j + 1] if (i > 1 and j < largura - 1) else NE
        return {"W": W, "N": N, "NW": NW, "NE": NE, "WW": WW, "NN": NN, "NNE": NNE}

    # -----------------------------------------------------------------
    # O que muda de preditor para preditor
    # -----------------------------------------------------------------
    @abstractmethod
    def prever(self, v):
        """Recebe o dicionário de vizinhos e devolve a previsão (inteiro)."""

    # -----------------------------------------------------------------
    # Comum a todos os preditores
    # -----------------------------------------------------------------
    def _previsao(self, x, i, j, largura, outro=None):
        # Previsão de UM píxel. É a mesma no codificador e no descodificador,
        # o que garante que ambos calculam exatamente o mesmo valor.
        v = self.vizinhos(x, i, j, largura)
        v["outro"] = outro[i][j] if outro is not None else self.meio  # outro canal, mesma posição
        p = self.prever(v)
        return min(max(int(p), self.minimo), self.maximo)   # limitar à gama do canal

    def codificar(self, canal, outro=None):
        """Imagem -> resíduos. Os vizinhos são os valores originais, que são iguais
        aos que o descodificador vai ter (não há perdas).

        outro: canal já (re)construído, com o valor de cada posição usado por
        preditores entre canais (ex.: predizer G a partir de R). Sem outro, usa-se
        o meio da gama para essa posição.
        """
        altura, largura = canal.shape
        x = canal.astype(np.int64).tolist()
        e = [[0] * largura for _ in range(altura)]
        for i in range(altura):
            for j in range(largura):
                e[i][j] = x[i][j] - self._previsao(x, i, j, largura, outro)
        return np.array(e, dtype=np.int32)

    def descodificar(self, residuos, outro=None):
        """Resíduos -> imagem. Reconstrói píxel a píxel pela mesma ordem do codificador,
        porque cada previsão precisa dos vizinhos já reconstruídos.

        outro: mesmo canal passado no codificar (valor reconstruído da mesma posição).
        """
        altura, largura = residuos.shape
        e = residuos.astype(np.int64).tolist()
        x = [[0] * largura for _ in range(altura)]
        for i in range(altura):
            for j in range(largura):
                x[i][j] = e[i][j] + self._previsao(x, i, j, largura, outro)
        return np.array(x, dtype=np.int64)
