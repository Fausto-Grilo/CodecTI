"""
Predictors Module - Preditores espaciais sem perdas

Available predictors:
    - Preditor: Classe base abstrata
    - Average:  JPEG lossless, modo 7 — (W + N) // 2
    - Identity: sem predição (resíduo = píxel), linha de base de ablação
    - MED:      Median Edge Detector (JPEG-LS / LOCO-I)
    - GAP:      Gradient Adjusted Predictor (CALIC)
    - CrossChannel: predição entre canais — usa o valor do outro canal na mesma posição

Uso:
    from codec.predictors import Average, criar_preditor
    p = Average()                    # ou: p = criar_preditor("average")
    residuos = p.codificar(canal)
    canal    = p.descodificar(residuos)
"""

from .base import Preditor
from .average import Average
from .identity import Identity
from .med import MED
from .gap import GAP
from .cross_channel import CrossChannel

# Registo: permite escolher o preditor pelo nome (útil nos pipelines e na linha de comandos)
PREDITORES = {cls.nome: cls for cls in (Average, Identity, MED, GAP, CrossChannel)}


def criar_preditor(nome, minimo=0, maximo=255):
    """Cria um preditor pelo nome ("average", "med" ou "gap")."""
    return PREDITORES[nome](minimo, maximo)


__all__ = [
    "Preditor",
    "Average",
    "Identity",
    "MED",
    "GAP",
    "CrossChannel",
    "PREDITORES",
    "criar_preditor",
]
