"""
GAP - Gradient Adjusted Predictor (CALIC, Wu & Memon, 1997)

Gradientes:
    dh = |W - WW| + |N - NW| + |N - NE|
    dv = |W - NW| + |N - NN| + |NE - NNE|
    d  = dv - dh
Previsão base:
    t = (W + N)/2 + (NE - NW)/4
Previsão final, conforme d:
    d > 80: W      |  32 < d <= 80: (t + W)/2   |  8 < d <= 32: (3t + W)/4
    d < -80: N     | -80 <= d < -32: (t + N)/2  | -32 <= d < -8: (3t + N)/4
    -8 <= d <= 8: t
"""

from .base import Preditor


class GAP(Preditor):
    """GAP (Gradient Adjusted Predictor, CALIC): estima os gradientes horizontal
    e vertical e ajusta a previsão conforme a força da aresta."""

    nome = "gap"

    # Limiares do CALIC (Wu & Memon, 1997), pensados para imagens de 8 bits
    ARESTA_FORTE = 80
    ARESTA = 32
    ARESTA_FRACA = 8

    def prever(self, v):
        W, N, NW, NE = v["W"], v["N"], v["NW"], v["NE"]
        WW, NN, NNE = v["WW"], v["NN"], v["NNE"]

        # 1. Gradientes locais: quanto a imagem varia na horizontal e na vertical
        dh = abs(W - WW) + abs(N - NW) + abs(N - NE)      # variação horizontal
        dv = abs(W - NW) + abs(N - NN) + abs(NE - NNE)    # variação vertical
        d = dv - dh

        # 2. Arestas fortes: usa-se só o vizinho ao longo da aresta
        if d > self.ARESTA_FORTE:        # muita variação vertical -> aresta horizontal
            return W
        if d < -self.ARESTA_FORTE:       # muita variação horizontal -> aresta vertical
            return N

        # 3. Caso geral: média de W e N, corrigida pela inclinação (NE - NW).
        #    Trabalha-se com 4*t para usar só inteiros (o resultado é igual no
        #    codificador e no descodificador).
        t4 = 2 * (W + N) + (NE - NW)                     # = 4 * [(W+N)/2 + (NE-NW)/4]

        # 4. Ajuste conforme a força da aresta: puxa a previsão para W ou para N
        if d > self.ARESTA:              # aresta horizontal: (t + W) / 2
            return self._arred(t4 + 4 * W, 8)
        if d > self.ARESTA_FRACA:        # aresta horizontal fraca: (3t + W) / 4
            return self._arred(3 * t4 + 4 * W, 16)
        if d < -self.ARESTA:             # aresta vertical: (t + N) / 2
            return self._arred(t4 + 4 * N, 8)
        if d < -self.ARESTA_FRACA:       # aresta vertical fraca: (3t + N) / 4
            return self._arred(3 * t4 + 4 * N, 16)
        return self._arred(t4, 4)        # zona suave: t

    @staticmethod
    def _arred(numerador, denominador):
        # Divisão inteira com arredondamento ao mais próximo
        return (numerador + denominador // 2) // denominador
