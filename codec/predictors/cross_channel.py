"""
CrossChannel - Predição entre canais de cor

Usa o valor já (re)construído do píxel na mesma posição noutro canal como
previsão. Em canais correlacionados (ex.: RGB), o resíduo (diferença entre
canais) tem entropia bem menor que o próprio canal.

Interface:
    p = CrossChannel()                       # usa_outro = True
    residuos = p.codificar(canal, outro=outro)   # outro: canal já reconstruído
    canal    = p.descodificar(residuos, outro=outro)
Sem outro canal (primeiro canal da imagem), recorre ao meio da gama.
"""

from .base import Preditor


class CrossChannel(Preditor):
    """Prediz o píxel com o valor do mesmo píxel noutro canal já codificado."""

    nome = "cross_channel"
    usa_outro = True  # o pipeline passa o canal anterior reconstruído como outro

    def prever(self, v):
        return v["outro"]


if __name__ == "__main__":
    import numpy as np

    def entropia(valores):
        _, c = np.unique(valores, return_counts=True)
        p = c / c.sum()
        return float(-np.sum(p * np.log2(p)))

    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, (64, 64))                 # canal 0: sem outro
    b = np.clip(a + rng.integers(-10, 11, a.shape), 0, 255)  # canal 1 correlacionado com a

    p = CrossChannel()
    ea = p.codificar(a)
    assert np.array_equal(p.descodificar(ea), a), "canal 0 não é reversível"
    ra = p.descodificar(ea)                            # igual ao que o descodificador terá

    eb = p.codificar(b, outro=ra)                      # canal 1 usa o canal 0 como outro
    assert np.array_equal(p.descodificar(eb, outro=ra), b), "canal 1 não é reversível"

    print(f"H(b)={entropia(b):.3f}  H(b | a)={entropia(eb):.3f}  (cross-channel round-trip OK)")
