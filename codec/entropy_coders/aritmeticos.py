import numpy as np


class Aritmetico:
    """
    Codificador Entrópico Aritmético (Aritmética Inteira).
    Segue o modelo das aulas com limites inteiros (l e u), tabela de
    contagens acumuladas (cum_counts) e transformações E1, E2 e E3.
    """

    def __init__(self, n_bits=32):
        # Número de bits usados para representar os limites l e u.
        # 32 bits permite comprimir imagens grandes sem perder precisão.
        self.n_bits = n_bits

        # Limite máximo representável com n_bits (ex: para 8 bits é 255)
        self.max_val = (1 << n_bits) - 1

        # Marcos do intervalo [0, max_val] correspondentes a 0.25, 0.5 e 0.75
        self.quarto = 1 << (n_bits - 2)
        self.metade = 1 << (n_bits - 1)
        self.tres_quartos = 3 * self.quarto

        # Tabela do modelo probabilístico
        self.simbolos = []
        self.cum_counts = []
        self.total_counts = 0
        self.mapa_indices = {}

        # Variáveis auxiliares para escrever e ler bits sem usar strings 
        self._bytes_saida = bytearray()
        self._byte_atual = 0
        self._bits_no_byte = 0
        self._pos_leitura = 0

    def calcular_frequencias(self, dados):
        """
        Calcula quantas vezes cada símbolo aparece usando NumPy.
        """
        dados_np = np.asarray(dados)
        simbolos, contagens = np.unique(dados_np, return_counts=True)

        frequencias = {}
        for simbolo, contagem in zip(simbolos, contagens):
            frequencias[int(simbolo)] = int(contagem)

        return frequencias

    def construir_tabela(self, frequencias):
        """
        Constrói a tabela de contagens acumuladas (Cum_Counts).
        Exemplo: {1: 40, 2: 1, 3: 9}
        -> simbolos = [1, 2, 3]
        -> cum_counts = [0, 40, 41, 50]
        -> total_counts = 50
        """
        if not frequencias:
            self.simbolos = []
            self.cum_counts = []
            self.total_counts = 0
            self.mapa_indices = {}
            return

        # Ordenar os símbolos para o encode e o decode usarem a mesma ordem
        self.simbolos = sorted(frequencias.keys())
        self.cum_counts = [0]
        self.mapa_indices = {}

        acumulado = 0
        indice = 1

        for simbolo in self.simbolos:
            acumulado = acumulado + int(frequencias[simbolo])
            self.cum_counts.append(acumulado)
            self.mapa_indices[simbolo] = indice
            indice = indice + 1

        self.total_counts = acumulado

    # MÉTODOS AUXILIARES DE BITS (para poupar RAM e espaço em disco)

    def _iniciar_escrita(self):
        self._bytes_saida = bytearray()
        self._byte_atual = 0
        self._bits_no_byte = 0

    def _guardar_bit(self, bit):
        """
        Adiciona um bit (0 ou 1) ao byte atual.
        Quando completa 8 bits, guarda o byte na lista de saída.
        """
        self._byte_atual = (self._byte_atual << 1) | bit
        self._bits_no_byte = self._bits_no_byte + 1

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
        total_bits = len(dados_comprimidos) * 8

        # Se chegarmos ao fim dos dados, devolvemos 0 (padding)
        if self._pos_leitura >= total_bits:
            return 0

        indice_byte = self._pos_leitura // 8
        indice_bit = self._pos_leitura % 8

        # Extrair o bit da esquerda para a direita (bit 7 até bit 0)
        byte = dados_comprimidos[indice_byte]
        bit = (byte >> (7 - indice_bit)) & 1

        self._pos_leitura = self._pos_leitura + 1
        return bit

    def _procurar_simbolo(self, valor_alvo):
        """
        Pesquisa binária para encontrar o índice k na tabela Cum_Counts
        tal que: cum_counts[k - 1] <= valor_alvo < cum_counts[k].
        """
        esquerda = 1
        direita = len(self.cum_counts) - 1

        while esquerda <= direita:
            meio = (esquerda + direita) // 2

            if self.cum_counts[meio] <= valor_alvo:
                esquerda = meio + 1
            elif self.cum_counts[meio - 1] > valor_alvo:
                direita = meio - 1
            else:
                return meio

        return esquerda

    # CODIFICAÇÃO E DESCODIFICAÇÃO

    def encode(self, dados, frequencias=None):
        """
        Comprime uma sequência de inteiros (array 1D).
        Devolve: (dados_comprimidos_em_bytes, frequencias, num_elementos)
        """
        dados_np = np.asarray(dados)
        num_elementos = len(dados_np)

        if num_elementos == 0:
            return b"", {}, 0

        if frequencias is None:
            frequencias = self.calcular_frequencias(dados_np)

        self.construir_tabela(frequencias)
        self._iniciar_escrita()

        # Limites iniciais: l = 0 e u = max_val (ex: 0 e 255 para 8 bits)
        l = 0
        u = self.max_val
        scale3 = 0  # Contador de transformações E3 consecutivas

        for valor in dados_np:
            k = self.mapa_indices[int(valor)]
            intervalo = u - l + 1

            # Atualizar limites l e u segundo as fórmulas das aulas
            novo_l = l + (intervalo * self.cum_counts[k - 1]) // self.total_counts
            novo_u = l + (intervalo * self.cum_counts[k]) // self.total_counts - 1
            l = novo_l
            u = novo_u

            # Verificar transformações de escala E1, E2 e E3
            while True:
                # E1: intervalo dentro de [0, 0.5[ (MSB de l e u é 0)
                if u < self.metade:
                    self._guardar_bit(0)

                    # Enviar '1's pendentes de E3 anteriores
                    for _ in range(scale3):
                        self._guardar_bit(1)
                    scale3 = 0

                    # Shift left: entra 0 em l e entra 1 em u
                    l = l << 1
                    u = (u << 1) | 1

                # E2: intervalo dentro de [0.5, 1[ (MSB de l e u é 1)
                elif l >= self.metade:
                    self._guardar_bit(1)

                    # Enviar '0's pendentes de E3 anteriores
                    for _ in range(scale3):
                        self._guardar_bit(0)
                    scale3 = 0

                    # Subtrair metade e fazer shift left (entra 0 em l, entra 1 em u)
                    l = (l - self.metade) << 1
                    u = ((u - self.metade) << 1) | 1

                # E3: intervalo dentro de [0.25, 0.75[ (a aproximar-se de 0.5)
                elif l >= self.quarto and u < self.tres_quartos:
                    scale3 = scale3 + 1

                    # Subtrair quarto e fazer shift left (equivalente a complementar 2º MSB)
                    l = (l - self.quarto) << 1
                    u = ((u - self.quarto) << 1) | 1

                else:
                    # Nenhuma transformação aplicável, passar ao próximo símbolo
                    break

        # Finalização: garantir que o descodificador consegue recuperar o último símbolo
        scale3 = scale3 + 1
        if l < self.quarto:
            self._guardar_bit(0)
            for _ in range(scale3):
                self._guardar_bit(1)
        else:
            self._guardar_bit(1)
            for _ in range(scale3):
                self._guardar_bit(0)

        self._finalizar_escrita()
        return bytes(self._bytes_saida), frequencias, num_elementos

    def decode(self, dados_comprimidos, num_elementos, frequencias=None):
        """
        Descodifica os bytes comprimidos de volta para a lista de inteiros original.
        """
        if num_elementos == 0:
            return []

        if frequencias is not None:
            self.construir_tabela(frequencias)

        if self.total_counts == 0:
            raise ValueError("Erro: Não existe tabela de frequências para descodificar.")

        self._pos_leitura = 0
        l = 0
        u = self.max_val

        # Ler os primeiros n_bits do ficheiro para formar a TAG inicial
        tag = 0
        for _ in range(self.n_bits):
            bit = self._ler_bit(dados_comprimidos)
            tag = (tag << 1) | bit

        dados_descomprimidos = []

        for _ in range(num_elementos):
            intervalo = u - l + 1

            # Converter a TAG para a escala de Cum_Counts
            valor_alvo = ((tag - l + 1) * self.total_counts - 1) // intervalo

            # Encontrar o símbolo correspondente
            k = self._procurar_simbolo(valor_alvo)
            simbolo = self.simbolos[k - 1]
            dados_descomprimidos.append(simbolo)

            # Atualizar limites l e u exatamente como no encode
            novo_l = l + (intervalo * self.cum_counts[k - 1]) // self.total_counts
            novo_u = l + (intervalo * self.cum_counts[k]) // self.total_counts - 1
            l = novo_l
            u = novo_u

            # Aplicar as mesmas transformações E1, E2 e E3, atualizando também a TAG
            while True:
                # E1
                if u < self.metade:
                    l = l << 1
                    u = (u << 1) | 1
                    tag = (tag << 1) | self._ler_bit(dados_comprimidos)

                # E2
                elif l >= self.metade:
                    l = (l - self.metade) << 1
                    u = ((u - self.metade) << 1) | 1
                    tag = ((tag - self.metade) << 1) | self._ler_bit(dados_comprimidos)

                # E3
                elif l >= self.quarto and u < self.tres_quartos:
                    l = (l - self.quarto) << 1
                    u = ((u - self.quarto) << 1) | 1
                    tag = ((tag - self.quarto) << 1) | self._ler_bit(dados_comprimidos)

                else:
                    break

        return dados_descomprimidos