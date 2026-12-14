"""
MED - Median Edge Detector (JPEG-LS / LOCO-I)

Previsão:
    min(W, N)    se NW >= max(W, N)
    max(W, N)    se NW <= min(W, N)
    W + N - NW   caso contrário
(equivale à mediana de W, N e W + N - NW)
"""

from .base import Preditor


class MED(Preditor):
    """MED (Median Edge Detector, JPEG-LS / LOCO-I): escolhe entre W, N e W+N-NW
    conforme deteta uma aresta."""

    nome = "med"

    def prever(self, v):
        W, N, NW = v["W"], v["N"], v["NW"]
        if NW >= max(W, N):
            # NW é o maior: há uma aresta (zona mais escura a chegar ao píxel),
            # por isso escolhe-se o vizinho mais pequeno
            return min(W, N)
        if NW <= min(W, N):
            # NW é o menor: aresta no sentido contrário, escolhe-se o maior
            return max(W, N)
        # NW está entre W e N: zona suave, assume-se um plano inclinado
        return W + N - NW
