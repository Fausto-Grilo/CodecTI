# preditores.py — Módulo de predição (caixa "Preditores" do pipeline)
# Autor: Carlos Bandeira
# Código desenvolvido com apoio de IA (Claude) e revisto pelo autor.
#
# INTERFACE PARA O RESTO DO GRUPO:
#
#   p = MED()                          # ou Average(), GAP(); ou criar_preditor("med")
#   residuos = p.codificar(canal)      # na compressão
#   canal    = p.descodificar(residuos)  # na descompressão
#
#   canal    : array 2D (altura x largura) de inteiros — um canal R, G, B, ou Y/U/V
#   residuos : array 2D do mesmo tamanho, int32, com e = X - previsão
#   Para canais com outra gama (ex.: U, V da RCT, de -255 a 255):
#       p = MED(minimo=-255, maximo=255)
#
#   Garantia: p.descodificar(p.codificar(canal)) == canal   (sem perdas)
from abc import ABC, abstractmethod
import numpy as np


class Preditor(ABC):
    """Classe base: tem tudo o que é comum a todos os preditores
    (vizinhos, bordas, codificar e descodificar). Cada preditor concreto
    só tem de implementar o método prever()."""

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
    def _previsao(self, x, i, j, largura):
        # Previsão de UM píxel. É a mesma no codificador e no descodificador,
        # o que garante que ambos calculam exatamente o mesmo valor.
        p = self.prever(self.vizinhos(x, i, j, largura))
        return min(max(int(p), self.minimo), self.maximo)   # limitar à gama do canal

    def codificar(self, canal):
        """Imagem -> resíduos. Os vizinhos são os valores originais, que são iguais
        aos que o descodificador vai ter (não há perdas)."""
        altura, largura = canal.shape
        x = canal.astype(np.int64).tolist()
        e = [[0] * largura for _ in range(altura)]
        for i in range(altura):
            for j in range(largura):
                e[i][j] = x[i][j] - self._previsao(x, i, j, largura)
        return np.array(e, dtype=np.int32)

    def descodificar(self, residuos):
        """Resíduos -> imagem. Reconstrói píxel a píxel pela mesma ordem do codificador,
        porque cada previsão precisa dos vizinhos já reconstruídos."""
        altura, largura = residuos.shape
        e = residuos.astype(np.int64).tolist()
        x = [[0] * largura for _ in range(altura)]
        for i in range(altura):
            for j in range(largura):
                x[i][j] = e[i][j] + self._previsao(x, i, j, largura)asa
        return np.array(x, dtype=np.int64)


# =====================================================================
# Preditores concretos: cada um só implementa prever()
# =====================================================================

class Average(Preditor):
    """Average (JPEG lossless, modo 7): média do vizinho da esquerda e do de cima."""
    nome = "average"

    def prever(self, v):
        # Previsão = média de W (esquerda) e N (cima), arredondada para baixo.
        # O // é divisão inteira: o resultado tem de ser inteiro, e o arredondamento
        # é igual no codificador e no descodificador, por isso não se perde nada.
        return (v["W"] + v["N"]) // 2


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


# Registo: permite escolher o preditor pelo nome (útil nos pipelines e na linha de comandos)
PREDITORES = {cls.nome: cls for cls in (Average, MED, GAP)}


def criar_preditor(nome, minimo=0, maximo=255):
    return PREDITORES[nome](minimo, maximo)


# =====================================================================
# Teste (corre com: python preditores.py  [imagem.tiff opcional])
# =====================================================================

def entropia(valores):
    _, c = np.unique(valores, return_counts=True)
    p = c / c.sum()
    return float(-np.sum(p * np.log2(p)))


if __name__ == "__main__":
    import sys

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
        testes[f"{sys.argv[1]} (verde, 128x128)"] = canal[:128, :128]

    for nome, Classe in PREDITORES.items():
        p = Classe()
        for desc, canal in testes.items():
            try:
                e = p.codificar(canal)
            except NotImplementedError:
                print(f"{nome:<8} ainda não implementado")
                break
            ok = np.array_equal(p.descodificar(e), canal)
            print(f"{nome:<8} {desc:<28} reversível: {'OK' if ok else 'ERRO!'}   "
                  f"H(canal)={entropia(canal):.3f}  H(resíduos)={entropia(e):.3f}")