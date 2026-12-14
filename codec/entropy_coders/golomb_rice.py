import numpy as np


class GolombRice:
    """
    Codificador Entrópico Golomb-Rice.
    O algoritmo clássico apenas funciona para números inteiros não-negativos (>= 0).
    Para comprimir resíduos de imagem (que podem ser negativos), aplicamos
    um mapeamento prévio.
    """

    def __init__(self, k=None):
        # Se k for fornecido, verificar se é um inteiro não negativo.
        # Se k for None, será calculado automaticamente o k ótimo no encode_residuo.
        if k is not None:
            try:
                k_inteiro = int(k)
            except (TypeError, ValueError, OverflowError):
                raise ValueError("O parâmetro k deve ser um inteiro não negativo.")

            if k_inteiro != k or k_inteiro < 0:
                raise ValueError("O parâmetro k deve ser um inteiro não negativo.")

            # O parâmetro k define quantos bits usamos para guardar o resto.
            # O divisor M será 2^k.
            self.k = k_inteiro
        else:
            self.k = None

        # Variáveis auxiliares para guardar e ler bits em bytes (poupa memória RAM)
        self._bytes_saida = bytearray()
        self._byte_atual = 0
        self._bits_no_byte = 0
        self._pos_leitura = 0

    def calcular_k_otimo(self, valores_positivos):
        """
        Calcula o parâmetro k ótimo para Golomb-Rice a partir da média
        dos valores não negativos (distribuição geométrica).

        Fórmula: M_otimo = media * ln(2), e como M = 2^k -> k = round(log2(media * ln(2)))
        """
        if len(valores_positivos) == 0:
            return 0

        media = float(np.mean(valores_positivos))

        # Se todos os valores forem 0 (entropia zero), o k ótimo é 0
        if media <= 0:
            return 0

        valor = media * np.log(2)

        # Garantir que log2 não dá número negativo quando valor < 1
        if valor < 1:
            return 0

        k_otimo = int(np.round(np.log2(valor)))
        return max(0, k_otimo)

    # Métodos auxiliares de bits (para poupar memória RAM e espaço ao gravar)

    def _iniciar_escrita(self):
        # Limpar o buffer de saída antes de começar uma nova codificação
        self._bytes_saida = bytearray()
        self._byte_atual = 0
        self._bits_no_byte = 0

    def _guardar_bit(self, bit):
        """
        Adiciona um bit (0 ou 1) ao byte atual.
        Quando completa 8 bits, guarda o byte na lista de saída.
        """
        self._byte_atual = (self._byte_atual << 1) | bit
        self._bits_no_byte += 1

        # Quando completamos 1 byte (8 bits), guardamos e reiniciamos o acumulador
        if self._bits_no_byte == 8:
            self._bytes_saida.append(self._byte_atual)
            self._byte_atual = 0
            self._bits_no_byte = 0

    def _finalizar_escrita(self):
        """
        Se o último byte ficou incompleto, preenche os bits em falta com 0.
        """
        if self._bits_no_byte > 0:
            bits_em_falta = 8 - self._bits_no_byte
            self._byte_atual = self._byte_atual << bits_em_falta
            self._bytes_saida.append(self._byte_atual)
            self._byte_atual = 0
            self._bits_no_byte = 0

    def _ler_bit(self, dados_comprimidos):
        """
        Lê o próximo bit diretamente do array de bytes comprimidos.
        """
        indice_byte = self._pos_leitura // 8
        indice_bit = self._pos_leitura % 8

        # Extrair o bit da esquerda para a direita (bit 7 até bit 0)
        byte = dados_comprimidos[indice_byte]
        bit = (byte >> (7 - indice_bit)) & 1

        self._pos_leitura += 1
        return bit

    # GOLOMB-RICE (Só valores não negativos)

    def encode_positivo(self, valor):
        """
        Algoritmo Golomb-Rice. Só aceita valores >= 0.
        Escreve diretamente os bits no buffer interno de saída.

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
        for _ in range(quociente):
            self._guardar_bit(1)
        self._guardar_bit(0)

        # Codificar o resto em binário com tamanho fixo 'k'
        # Por exemplo, se resto=2 e k=3, escreve os bits 0, 1, 0 (da esquerda para a direita).
        # Se k=0, o resto ocupa zero bits, por isso o ciclo não executa.
        for i in range(self.k - 1, -1, -1):
            bit = (resto >> i) & 1
            self._guardar_bit(bit)

    def decode_positivo(self, dados_comprimidos, num_elementos):
        """
        Descodifica os bytes comprimidos de volta para uma lista de números inteiros não negativos.
        """

        valores_descomprimidos = []
        self._pos_leitura = 0
        total_bits = len(dados_comprimidos) * 8

        while len(valores_descomprimidos) < num_elementos:
            # Descobrir o quociente: contar o número de '1's até chegar a '0'
            quociente = 0

            while self._pos_leitura < total_bits:
                bit = self._ler_bit(dados_comprimidos)
                if bit == 1:
                    quociente += 1
                else:
                    # Chegámos ao separador '0' (stop bit)
                    break
            else:
                # Se o ciclo terminou sem encontrar o '0' separador
                raise ValueError("Os dados comprimidos terminaram antes do separador unário.")

            # Verificar se existem os k bits necessários para representar o resto
            if self._pos_leitura + self.k > total_bits:
                raise ValueError("Os dados comprimidos terminaram antes de completar o resto.")

            # Ler os próximos 'k' bits, que correspondem ao resto
            resto = 0
            for _ in range(self.k):
                bit = self._ler_bit(dados_comprimidos)
                resto = (resto << 1) | bit

            # Reconstruir o número original:
            # valor = quociente * (2^k) + resto
            # O operador << (shift left) equivale à multiplicação por uma potência de 2.
            # O operador | (OR bitwise) junta os bits do quociente e do resto.
            valor_original = (quociente << self.k) | resto

            valores_descomprimidos.append(valor_original)

        return valores_descomprimidos

    # INTERFACE PARA O PROJETO (Uso com Resíduos em Arrays)

    def encode_residuo(self, residuos, k=None):
        """
        Função para chamar no encode de resíduos.
        Recebe um array de resíduos (com negativos) e devolve:
        (dados_comprimidos_em_bytes, k_usado, num_elementos).
        Usa NumPy para vetorizar o mapeamento ZigZag.
        """

        # Garantir que os dados estão num array NumPy
        residuos_np = np.asarray(residuos)
        num_elementos = len(residuos_np)

        if num_elementos == 0:
            return b"", 0, 0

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

        # Definir o parâmetro k a utilizar:
        # Se foi passado explicitamente, usamos esse; caso contrário, calculamos o ótimo
        if k is not None:
            self.k = int(k)
        elif self.k is None:
            self.k = self.calcular_k_otimo(positivos_np)

        # Inicializar o buffer de saída e comprimir cada valor diretamente em bytes
        self._iniciar_escrita()

        for valor in positivos_np:
            self.encode_positivo(int(valor))

        # Preencher o último byte com zeros caso não tenha ficado completo
        self._finalizar_escrita()

        return bytes(self._bytes_saida), self.k, num_elementos

    def decode_residuo(self, dados_comprimidos, num_elementos, k=None):
        """
        Função a chamar no decode.
        Recebe os bytes comprimidos, o número de elementos e (opcionalmente) o k usado,
        e devolve o array de resíduos originais (com negativos).
        """

        # Caso não existam elementos para descodificar
        if num_elementos == 0:
            return []

        # Atualizar k caso seja fornecido na descodificação
        if k is not None:
            self.k = int(k)

        if self.k is None:
            raise ValueError("Erro: O parâmetro k tem de ser definido para descodificar.")

        # Extrair a lista de valores não negativos
        valores_positivos = self.decode_positivo(dados_comprimidos, num_elementos)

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