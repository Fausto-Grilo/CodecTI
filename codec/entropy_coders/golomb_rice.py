import numpy as np


class GolombRice:
    """
    Codificador Entrópico Golomb-Rice.
    O algoritmo clássico apenas funciona para números inteiros não-negativos (>= 0).
    Para comprimir resíduos de imagem (que podem ser negativos), aplicamos
    um mapeamento prévio.
    """

    def __init__(self, k):
        # Verificar se k é um inteiro não negativo
        try:
            k_inteiro = int(k)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("O parâmetro k deve ser um inteiro não negativo.")

        if k_inteiro != k or k_inteiro < 0:
            raise ValueError("O parâmetro k deve ser um inteiro não negativo.")

        # O parâmetro k define quantos bits usamos para guardar o resto.
        # O divisor M será 2^k.
        self.k = k_inteiro

    # GOLOMB-RICE (Só valores não negativos)

    def encode_positivo(self, valor):
        """
        Algoritmo Golomb-Rice. Só aceita valores >= 0.

        Fórmulas matemáticas:
        Quociente = valor // (2^k) -> Guardado em formato Unário
        Resto     = valor % (2^k)  -> Guardado em formato Binário
        """

        # Verificar se o valor é um inteiro não negativo
        try:
            valor_inteiro = int(valor)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("O valor deve ser um inteiro não negativo.")

        if valor_inteiro != valor or valor_inteiro < 0:
            raise ValueError("O valor deve ser um inteiro não negativo.")

        valor = valor_inteiro

        # Calcular quociente e resto usando bitwise para melhor performance
        # O operador >> (shift right) equivale à divisão inteira por uma potência de 2.
        # Por exemplo: 19 >> 3 = 2, que equivale a 19 // 8.
        quociente = valor >> self.k

        # Para calcular o resto de uma divisão por uma potência de 2, usamos uma máscara bitwise.
        # Por exemplo, se k=3, (1<<3) é 8. (8-1) é 7 (em binário: 00000111).
        # Fazer 'valor & 7' dá-nos apenas os últimos 3 bits (o resto da divisão por 8).
        resto = valor & ((1 << self.k) - 1)

        # Codificar o quociente em unário (por exemplo, quociente 3 vira "1110")
        unario_quociente = ("1" * quociente) + "0"

        # Codificar o resto em binário com tamanho fixo 'k'
        # Por exemplo, se resto=2 e k=3, fica "010".
        # A formatação acrescenta zeros à esquerda até atingir k bits.
        # Se k=0, o resto ocupa zero bits, por isso a string fica vazia.
        if self.k == 0:
            binario_resto = ""
        else:
            binario_resto = f"{resto:0{self.k}b}"

        # Juntar a representação unária do quociente com a representação binária do resto
        return unario_quociente + binario_resto

    def decode_positivo(self, bitstring):
        """
        Descodifica a bitstring de volta para uma lista de números inteiros não negativos.
        """

        valores_descomprimidos = []
        i = 0
        tamanho = len(bitstring)

        while i < tamanho:
            # Descobrir o quociente: contar o número de '1's até chegar a '0'
            quociente = 0

            while i < tamanho and bitstring[i] == '1':
                quociente += 1
                i += 1

            # Verificar se existe o separador '0' (stop bit)
            if i >= tamanho:
                raise ValueError("A bitstring terminou antes do separador unário.")

            if bitstring[i] != '0':
                raise ValueError("A bitstring contém um carácter inválido.")

            # Ignorar o '0' que serve de separador
            i += 1

            # Verificar se existem os k bits necessários para representar o resto
            if i + self.k > tamanho:
                raise ValueError("A bitstring terminou antes de completar o resto.")

            # Ler os próximos 'k' bits, que correspondem ao resto
            bits_resto = bitstring[i : i + self.k]

            # Verificar se o resto contém apenas bits válidos
            for bit in bits_resto:
                if bit != '0' and bit != '1':
                    raise ValueError("A bitstring contém um carácter inválido.")

            # Converter o resto binário para inteiro
            if self.k == 0:
                resto = 0
            else:
                resto = int(bits_resto, 2)

            # Avançar o índice depois de ler os k bits do resto
            i += self.k

            # Reconstruir o número original:
            # valor = quociente * (2^k) + resto
            # O operador << (shift left) equivale à multiplicação por uma potência de 2.
            # O operador | (OR bitwise) junta os bits do quociente e do resto.
            valor_original = (quociente << self.k) | resto

            valores_descomprimidos.append(valor_original)

        return valores_descomprimidos

    # INTERFACE PARA O PROJETO (Uso com Resíduos em Arrays)

    def encode_residuo(self, residuos):
        """
        Função para chamar no encode de resíduos.
        Recebe um array de resíduos (com negativos) e devolve a bitstring.
        Usa NumPy para vetorizar o mapeamento ZigZag.
        """

        # Garantir que os dados estão num array NumPy
        residuos_np = np.asarray(residuos)

        # Transformar resíduos (que podem ser negativos) em valores positivos.
        # Lógica do mapeamento ZigZag para substituir if/else:
        # - Se valor >= 0: multiplicamos por 2. (0->0, 1->2, 2->4)
        # - Se valor < 0: abs(valor) * 2 - 1. (-1->1, -2->3)
        #
        # Equivalente a:
        # if res >= 0: res << 1
        # else: (abs(res) << 1) - 1
        positivos_np = np.where(
            residuos_np >= 0,
            residuos_np << 1,
            (np.abs(residuos_np) << 1) - 1
        )

        # Comprimir para bitstring
        codigos = []

        for valor in positivos_np:
            codigos.append(self.encode_positivo(int(valor)))

        # Juntar todos os códigos numa única bitstring
        return "".join(codigos)

    def decode_residuo(self, bitstring):
        """
        Função a chamar no decode.
        Recebe a bitstring e devolve o array de resíduos originais (com negativos).
        """

        # Extrair a lista de valores não negativos
        valores_positivos = self.decode_positivo(bitstring)

        # Caso a bitstring esteja vazia
        if not valores_positivos:
            return []

        # Converter os valores para NumPy
        positivos_np = np.asarray(valores_positivos)

        # Reverter o mapeamento ZigZag
        # Equivalente a:
        # Se valor mapeado for par: valor original = valor_mapeado // 2
        # Se valor mapeado for ímpar: valor original = -((valor_mapeado + 1) // 2)
        #
        # O operador & 1 verifica se o último bit é 0 ou 1:
        # - Resultado 0: número par.
        # - Resultado 1: número ímpar.
        #
        # O operador >> 1 equivale à divisão inteira por 2.
        residuos_originais = np.where(
            (positivos_np & 1) == 0,
            positivos_np >> 1,
            -((positivos_np + 1) >> 1)
        )

        return residuos_originais.tolist()
