"""
Average - Preditor do modo 7 do JPEG lossless

Previsão: X^ = floor((W + N) / 2)
"""

from .base import Preditor


class Average(Preditor):
    """Average (JPEG lossless, modo 7): média do vizinho da esquerda e do de cima."""

    nome = "average"

    def prever(self, v):
        # Previsão = média de W (esquerda) e N (cima), arredondada para baixo.
        # O // é divisão inteira: o resultado tem de ser inteiro, e o arredondamento
        # é igual no codificador e no descodificador, por isso não se perde nada.
        return (v["W"] + v["N"]) // 2
