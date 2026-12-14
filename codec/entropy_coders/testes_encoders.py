import sys
import time
import numpy as np
from huffman import Huffman
from golomb_rice import GolombRice
from aritmeticos import Aritmetico


def calcular_tamanho_original_bits(array, bits_por_simbolo=8):
    """Calcula o tamanho original assumindo que cada número ocupa N bits."""
    return len(array) * bits_por_simbolo


def calcular_entropia(dados):
    """
    Calcula a Entropia de Shannon H(X) em bits/símbolo.
    Este valor é o limite teórico mínimo que qualquer codificador entrópico
    sem memória consegue atingir para estes dados.
    """
    _, contagens = np.unique(dados, return_counts=True)
    probabilidades = contagens / len(dados)
    entropia = -np.sum(probabilidades * np.log2(probabilidades))
    return float(entropia)


def calcular_cabecalho_tabela_bytes(num_simbolos):
    """
    Tamanho em bytes do cabeçalho binário para Huffman e Aritmético:
    - num_elementos (uint32): 4 bytes
    - num_simbolos  (uint16): 2 bytes
    - Por cada símbolo presente: simbolo (int16 = 2 bytes) + contagem (uint32 = 4 bytes)
    """
    return 4 + 2 + (num_simbolos * 6)


def calcular_cabecalho_golomb_bytes():
    """
    Tamanho em bytes do cabeçalho binário para Golomb-Rice:
    - num_elementos (uint32): 4 bytes
    - parametro k   (uint8) : 1 byte
    """
    return 4 + 1


def formatar_armazenamento(num_bits):
    """Converte um número de bits para uma representação legível (B, KB ou MB)."""
    num_bytes = num_bits / 8

    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    elif num_bytes >= 1024:
        return f"{num_bytes / 1024:.2f} KB"
    else:
        return f"{num_bytes:.0f} B"


def imprimir_resultados(original_bits, dados_bits, cabecalho_bytes,
                        limite_teorico_bits, num_simbolos,
                        memoria_ram_bytes, tempo_s, passou):
    cabecalho_bits = cabecalho_bytes * 8
    total_bits = dados_bits + cabecalho_bits

    taxa_so_dados = original_bits / dados_bits if dados_bits > 0 else 0
    taxa_real = original_bits / total_bits if total_bits > 0 else 0

    bits_por_simbolo = total_bits / num_simbolos if num_simbolos > 0 else 0
    entropia = limite_teorico_bits / num_simbolos if num_simbolos > 0 else 0
    desvio_bits = bits_por_simbolo - entropia

    if limite_teorico_bits > 0:
        desvio_pct = ((total_bits - limite_teorico_bits) / limite_teorico_bits) * 100
        str_desvio = f"+{desvio_bits:.4f} bits/símb (+{desvio_pct:.2f}% acima do limite)"
    else:
        str_desvio = f"+{desvio_bits:.4f} bits/símb (entropia zero)"

    print(f"  Resultado         : {'✅ SUCESSO' if passou else '❌ FALHA (Corrupção de Dados)'}")
    print(f"  Tamanho Original  : {original_bits} bits ({formatar_armazenamento(original_bits)})")
    print(f"  Dados Comprimidos : {dados_bits} bits ({formatar_armazenamento(dados_bits)})")
    print(f"  Cabeçalho (Header): {cabecalho_bits} bits ({formatar_armazenamento(cabecalho_bits)})")
    print(f"  TOTAL EM FICHEIRO : {total_bits} bits ({formatar_armazenamento(total_bits)})")
    print(f"  Bits/Símb (Real)  : {bits_por_simbolo:.4f} bits/símb | {str_desvio}")
    print(f"  Memória RAM usada : {formatar_armazenamento(memoria_ram_bytes * 8)} (objeto em Python)")
    print(f"  Taxa de Compressão: {taxa_real:.2f}x real ({taxa_so_dados:.2f}x só dados) | Tempo: {tempo_s:.2f}s")
    if taxa_real < 1:
        print("  (Aviso: O ficheiro expandiu em vez de comprimir. Normal em ruído.)")
    print("-" * 68)


def executar_teste(nome, dados, bits_originais, huffman, aritmetico):
    num_simbolos = len(dados)
    entropia = calcular_entropia(dados)
    limite_teorico_bits = entropia * num_simbolos

    print(f"\n>>> INICIANDO {nome}")
    print(f"    [LIMITE TEÓRICO DE SHANNON]: {entropia:.4f} bits/símb "
          f"| Mínimo teórico: {limite_teorico_bits:.0f} bits "
          f"({formatar_armazenamento(limite_teorico_bits)})")
    print("-" * 68)

    # 1. Testar Huffman (em bytes)
    print("[TESTE HUFFMAN]")
    try:
        t0 = time.perf_counter()
        bytes_huff, dic_huff, num_elem = huffman.encode(dados)
        descomprimido_huff = huffman.decode(bytes_huff, num_elem)
        tempo_huff = time.perf_counter() - t0

        passou_huff = np.array_equal(descomprimido_huff, dados)
        bits_huff = len(bytes_huff) * 8
        cabecalho_huff = calcular_cabecalho_tabela_bytes(len(dic_huff))
        ram_huff = sys.getsizeof(bytes_huff)

        imprimir_resultados(
            bits_originais, bits_huff, cabecalho_huff,
            limite_teorico_bits, num_simbolos, ram_huff, tempo_huff, passou_huff
        )
    except Exception as e:
        print(f"  ❌ FALHA CRÍTICA (Crash): {e}")
        print("-" * 68)

    # 2. Testar Golomb-Rice (k ótimo automático + bytes)
    # Instanciamos um novo GolombRice() em cada teste para recalcular o k ótimo
    gr = GolombRice()
    try:
        t0 = time.perf_counter()
        bytes_gr, k_usado, num_elem = gr.encode_residuo(dados)
        descomprimido_gr = gr.decode_residuo(bytes_gr, num_elem, k_usado)
        tempo_gr = time.perf_counter() - t0

        print(f"[TESTE GOLOMB-RICE (k ótimo = {k_usado})]")
        passou_gr = np.array_equal(descomprimido_gr, dados)
        bits_gr = len(bytes_gr) * 8
        cabecalho_gr = calcular_cabecalho_golomb_bytes()
        ram_gr = sys.getsizeof(bytes_gr)

        imprimir_resultados(
            bits_originais, bits_gr, cabecalho_gr,
            limite_teorico_bits, num_simbolos, ram_gr, tempo_gr, passou_gr
        )
    except Exception as e:
        print(f"[TESTE GOLOMB-RICE]")
        print(f"  ❌ FALHA CRÍTICA (Crash): {e}")
        print("-" * 68)

    # 3. Testar Aritmético (em bytes)
    print("[TESTE ARITMÉTICO]")
    try:
        t0 = time.perf_counter()
        bytes_arit, freqs_arit, num_elem = aritmetico.encode(dados)
        descomprimido_arit = aritmetico.decode(bytes_arit, num_elem, freqs_arit)
        tempo_arit = time.perf_counter() - t0

        passou_arit = np.array_equal(descomprimido_arit, dados)
        bits_arit = len(bytes_arit) * 8
        cabecalho_arit = calcular_cabecalho_tabela_bytes(len(freqs_arit))
        ram_arit = sys.getsizeof(bytes_arit)

        imprimir_resultados(
            bits_originais, bits_arit, cabecalho_arit,
            limite_teorico_bits, num_simbolos, ram_arit, tempo_arit, passou_arit
        )
    except Exception as e:
        print(f"  ❌ FALHA CRÍTICA (Crash): {e}")
        print("-" * 68)


def main():
    print("=" * 68)
    print(" BATERIA DE TESTES - CODIFICADORES ENTRÓPICOS (BYTES + CABEÇALHO)")
    print("=" * 68)

    huffman = Huffman()
    aritmetico = Aritmetico(n_bits=32)

    rng = np.random.default_rng(42)

    # TESTE 1: SINAL TÍPICO (10.000 amostras)
    sinal_tipico = np.round(rng.laplace(loc=0.0, scale=1.5, size=10000)).astype(np.int32)
    sinal_tipico = np.clip(sinal_tipico, -128, 127)
    executar_teste(
        "TESTE 1: SINAL TÍPICO (10.000 resíduos)",
        sinal_tipico, calcular_tamanho_original_bits(sinal_tipico, 8),
        huffman, aritmetico
    )

    # TESTE 2: RUÍDO BRANCO (10.000 amostras)
    sinal_ruido = rng.integers(low=-128, high=127, size=10000, dtype=np.int32)
    executar_teste(
        "TESTE 2: RUÍDO BRANCO (10.000 números aleatórios)",
        sinal_ruido, calcular_tamanho_original_bits(sinal_ruido, 8),
        huffman, aritmetico
    )

    # TESTE 3: ENTROPIA ZERO (10.000 zeros)
    sinal_constante = np.zeros(10000, dtype=np.int32)
    executar_teste(
        "TESTE 3: ENTROPIA ZERO (10.000 zeros)",
        sinal_constante, calcular_tamanho_original_bits(sinal_constante, 8),
        huffman, aritmetico
    )

    # TESTE 4: SIMULAÇÃO DE IMAGEM 512x512 (262.144 píxeis, 1 canal)
    img_512 = np.round(rng.laplace(loc=0.0, scale=1.5, size=512 * 512)).astype(np.int32)
    img_512 = np.clip(img_512, -128, 127)
    executar_teste(
        "TESTE 4: IMAGEM 512x512 (262.144 resíduos)",
        img_512, calcular_tamanho_original_bits(img_512, 8),
        huffman, aritmetico
    )

    # TESTE 5: SIMULAÇÃO DE IMAGEM 1024x1024 (1.048.576 píxeis, 1 canal)
    img_1024 = np.round(rng.laplace(loc=0.0, scale=1.5, size=1024 * 1024)).astype(np.int32)
    img_1024 = np.clip(img_1024, -128, 127)
    executar_teste(
        "TESTE 5: IMAGEM 1024x1024 (1.048.576 resíduos)",
        img_1024, calcular_tamanho_original_bits(img_1024, 8),
        huffman, aritmetico
    )


if __name__ == "__main__":
    main()