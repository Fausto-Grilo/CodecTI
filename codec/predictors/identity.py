"""
Identity - "preditor" nulo: o resíduo é o próprio canal (sem predição).

Serve de linha de base em estudos de ablação: quanto comprimento o preditor
efetivamente tira do canal? (resposta: normalmente muita coisa).
"""

from .base import Preditor


class Identity(Preditor):
    """Sem predição: previsão = 0, pelo que o resíduo é o valor do próprio píxel."""

    nome = "Identity"
    usa_outro = False

    def prever(self, v):
        return 0  # resíduo = x - 0 = x ; descodificação: x = e + 0 = e (reversível)
