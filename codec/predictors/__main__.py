"""
Teste dos preditores: verifica que descodificar(codificar(x)) == x
e mostra a entropia antes e depois da predição.

Correr a partir da pasta do projeto (CodecTI):
    python -m codec.predictors                 # imagens de teste sintéticas
    python -m codec.predictors imagem.tiff     # + um pedaço de uma imagem real
"""

import sys
import numpy as np
from . import PREDITORES


def entropia(valores):
    _, c = np.unique(valores, return_counts=True)
    p = c / c.sum()
    return float(-np.sum(p * np.log2(p)))


def main():
    # Imagens de teste: aleatória (pior caso) e um gradiente suave (caso fácil)
    rng = np.random.default_rng(0)
    testes = {
        "aleatória 64x64": rng.integers(0, 256, (64, 64)),
        "gradiente 64x64": np.add.outer(np.arange(64), np.arange(64)) * 2,
    }
    if len(sys.argv) > 1:                            # opcional: um canal de uma imagem real
        from PIL import Image
        img = np.array(Image.open(sys.argv[1]))
        canal = img[..., 1] if img.ndim == 3 else img
        testes["imagem real (verde, 128x128)"] = canal[:128, :128]

    for nome, Classe in PREDITORES.items():
        p = Classe()
        for desc, canal in testes.items():
            e = p.codificar(canal)
            ok = np.array_equal(p.descodificar(e), canal)
            print(f"{nome:<8} {desc:<30} reversível: {'OK' if ok else 'ERRO!'}   "
                  f"H(canal)={entropia(canal):.3f}  H(resíduos)={entropia(e):.3f}")


if __name__ == "__main__":
    main()
