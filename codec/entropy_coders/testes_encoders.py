import numpy as np
from huffman import Huffman
from golomb_rice import GolombRice

def calcular_tamanho_original_bits(array, bits_por_simbolo=8):
    """Calcula o tamanho original assumindo que cada número ocupa N bits."""
    return len(array) * bits_por_simbolo

def imprimir_resultados(nome_teste, original_bits, bitstring, passou):
    tamanho_comprimido = len(bitstring)
    taxa_compressao = original_bits / tamanho_comprimido if tamanho_comprimido > 0 else 0
    
    print(f"  Resultado: {'✅ SUCESSO' if passou else '❌ FALHA (Corrupção de Dados)'}")
    print(f"  Tamanho Original  : {original_bits} bits")
    print(f"  Tamanho Comprimido: {tamanho_comprimido} bits")
    print(f"  Taxa de Compressão: {taxa_compressao:.2f}x")
    if taxa_compressao < 1:
        print("  (Aviso: O ficheiro expandiu em vez de comprimir. Normal em ruído/entropia zero.)")
    print("-" * 50)

def executar_teste(nome, dados, bits_originais, huffman, gr):
    print(f"\n>>> INICIANDO {nome}")
    
    # 1. Testar Huffman
    print("[TESTE HUFFMAN]")
    try:
        bitstring_huff, dic_huff = huffman.encode(dados)
        descomprimido_huff = huffman.decode(bitstring_huff)
        passou_huff = np.array_equal(descomprimido_huff, dados)
        imprimir_resultados("Huffman", bits_originais, bitstring_huff, passou_huff)
    except Exception as e:
        print(f"  ❌ FALHA CRÍTICA (Crash): {e}")
        print("-" * 50)
        
    # 2. Testar Golomb-Rice
    print("[TESTE GOLOMB-RICE]")
    try:
        bitstring_gr = gr.encode_residuo(dados)
        descomprimido_gr = gr.decode_residuo(bitstring_gr)
        passou_gr = np.array_equal(descomprimido_gr, dados)
        imprimir_resultados("Golomb-Rice", bits_originais, bitstring_gr, passou_gr)
    except Exception as e:
        print(f"  ❌ FALHA CRÍTICA (Crash): {e}")
        print("-" * 50)


def main():
    print("=" * 60)
    print(" BATERIA DE TESTES - CODIFICADORES ENTRÓPICOS")
    print("=" * 60)

    # Instanciar motores
    huffman = Huffman()
    gr = GolombRice(k=2) # Mantemos k=2 para os testes

    # ---------------------------------------------------------
    # TESTE 1: SINAL TÍPICO (Resíduos de Imagem Suave)
    # Distribuição de Laplace: muitos zeros, poucos números grandes.
    # ---------------------------------------------------------
    # Gerar 10.000 amostras centradas no 0 (maioria entre -3 e 3)
    rng = np.random.default_rng(42) # Seed fixa para resultados iguais
    sinal_tipico = np.round(rng.laplace(loc=0.0, scale=1.5, size=10000)).astype(np.int32)
    
    # Limitar entre -128 e 127 para simular resíduos de 8 bits
    sinal_tipico = np.clip(sinal_tipico, -128, 127) 
    
    bits_originais_1 = calcular_tamanho_original_bits(sinal_tipico, 8)
    executar_teste("TESTE 1: SINAL TÍPICO (10.000 resíduos de imagem suave)", sinal_tipico, bits_originais_1, huffman, gr)

    # ---------------------------------------------------------
    # TESTE 2: RUÍDO BRANCO (Pior Cenário para Compressão)
    # Distribuição Uniforme: todos os números entre -128 e 127 têm igual probabilidade.
    # ---------------------------------------------------------
    sinal_ruido = rng.integers(low=-128, high=127, size=10000, dtype=np.int32)
    bits_originais_2 = calcular_tamanho_original_bits(sinal_ruido, 8)
    executar_teste("TESTE 2: RUÍDO BRANCO (10.000 números aleatórios)", sinal_ruido, bits_originais_2, huffman, gr)

    # ---------------------------------------------------------
    # TESTE 3: ENTROPIA ZERO (Edge Case Absoluto)
    # O ficheiro só tem o número zero repetido 10.000 vezes.
    # ---------------------------------------------------------
    sinal_constante = np.zeros(10000, dtype=np.int32)
    bits_originais_3 = calcular_tamanho_original_bits(sinal_constante, 8)
    executar_teste("TESTE 3: ENTROPIA ZERO (10.000 zeros consecutivos)", sinal_constante, bits_originais_3, huffman, gr)

if __name__ == "__main__":
    main()