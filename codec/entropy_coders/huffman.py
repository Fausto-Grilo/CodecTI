import numpy as np
import heapq


class Huffman:
    """
    Compressão Huffman.
    Esta classe gere a codificação e descodificação em memória, guardando a árvore 
    gerada no atributo self.arvore. 
    É da responsabilidade do sistema de ficheiros guardar e carregar 
    esta árvore antes de invocar o método `decode`.
    A classe recebe os dados da imagem já convertidos num array unidimensional (flattened), 
    sendo da responsabilidade do sistema que a utiliza realizar essa transformação antes da codificação.
    """

    def __init__(self):
        # Guardar a árvore de Huffman para ser utilizada na descodificação
        self.arvore = None

        # Variáveis auxiliares para guardar e ler bits em bytes (poupa memória RAM)
        self._bytes_saida = bytearray()
        self._byte_atual = 0
        self._bits_no_byte = 0
        self._pos_leitura = 0

    def calcular_frequencias(self, dados):
            """
            Calcular as frequências usando o NumPy
            """
            # Garantir que array está com o formato do numpy
            dados_np = np.asarray(dados)
            
            # np.unique com return_counts=True devolve dois arrays:
            # um com os símbolos únicos e outro com as respetivas contagens
            simbolos, contagens = np.unique(dados_np, return_counts=True)
            
            # zip junta os dois arrays em pares (símbolo: contagem)
            pares = zip(simbolos, contagens)
            
            # dict converte esses pares no dicionário final {símbolo: contagem}
            frequencias = dict(pares)
                    
            return frequencias

    def _gerar_codigos(self, no, codigo, dicionario):
        """
        Método auxiliar recursivo. O '_' indica que é privado.
        """
        if no["folha"]:
            dicionario[no["simbolo"]] = codigo
        else:
            self._gerar_codigos(no["esquerda"], codigo + "0", dicionario)
            self._gerar_codigos(no["direita"], codigo + "1", dicionario)

    def construir_arvore(self, frequencias):
        """
        Constrói a árvore de Huffman utilizando uma min-heap.
        """

        # Caso não existam símbolos
        if not frequencias:
            self.arvore = None
            return {}

        # Inicializar a heap
        heap = []

        # Contador utilizado para desempatar frequências iguais
        contador = 0

        # Criar um nó folha para cada símbolo
        for simbolo, frequencia in frequencias.items():

            no = {
                "simbolo": simbolo,
                "esquerda": None,
                "direita": None,
                "folha": True
            }

            heap.append((int(frequencia), contador, no))

            contador += 1

        # Transformar a lista numa min-heap
        heapq.heapify(heap)

        # Caso exista apenas um símbolo
        if len(heap) == 1:
            self.arvore = heap[0][2] 
            return {heap[0][2]["simbolo"]: "0"} 

        # Juntar os dois nós com menor frequência
        # até existir apenas a raiz da árvore
        while len(heap) > 1:
            # heap -> (frequencia, contador, no)
            freq_esquerda, _, esquerda = heapq.heappop(heap)
            freq_direita, _, direita = heapq.heappop(heap)

            # Criar um novo nó interno com os dois nós anteriores
            novo_no = {
                "simbolo": None,
                "esquerda": esquerda,
                "direita": direita,
                "folha": False
            }

            # Somar as frequências dos dois nós
            nova_frequencia = freq_esquerda + freq_direita

            # Inserir o novo nó na heap
            heapq.heappush(heap,(nova_frequencia, contador, novo_no))

            contador += 1

        # O único elemento restante corresponde à raiz da árvore
        self.arvore = heap[0][2]

        # Dicionário para guardar os códigos binários
        dicionario = {}

        # Começar a percorrer a árvore a partir da raiz
        self._gerar_codigos(self.arvore, "", dicionario)

        return dicionario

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

    def encode(self, dados):
        """
        Recebe os dados originais e devolve os bytes comprimidos,
        o dicionário de Huffman e o número total de símbolos.
        """

        # Garantir que os dados estão no formato NumPy
        dados_np = np.asarray(dados)
        num_elementos = len(dados_np)

        # Caso o array esteja vazio
        if num_elementos == 0:
            self.arvore = None
            return b"", {}, 0

        # Calcular as frequências dos símbolos
        frequencias = self.calcular_frequencias(dados_np)

        # Construir a árvore e obter o dicionário de códigos
        arvore_dict = self.construir_arvore(frequencias)

        # Inicializar o buffer de bytes
        self._iniciar_escrita()

        # Obter os códigos de Huffman de cada símbolo e guardar bit a bit em bytes
        for simbolo in dados_np:
            codigo = arvore_dict[simbolo]
            for bit in codigo:
                if bit == "1":
                    self._guardar_bit(1)
                else:
                    self._guardar_bit(0)

        # Preencher o último byte com zeros caso não tenha ficado completo
        self._finalizar_escrita()

        return bytes(self._bytes_saida), arvore_dict, num_elementos

    def decode(self, dados_comprimidos, num_elementos):
        """
        Recebe os bytes comprimidos e o número total de símbolos, e reconstrói
        os dados originais percorrendo diretamente a árvore de Huffman.
        """

        # Caso não existam elementos para descodificar
        if num_elementos == 0:
            return []

        # Verificar se existe uma árvore construída
        if self.arvore is None:
            # Imprime o erro e 
            raise ValueError("Erro: Não existe uma árvore de Huffman para descodificar.")

        # Caso a árvore tenha apenas um símbolo (0 entropia)
        if self.arvore["folha"]:
            return [self.arvore["simbolo"]] * num_elementos

        # Lista para guardar os símbolos descodificados
        dados_descomprimidos = []

        # Começar a percorrer a árvore a partir da raiz
        no_atual = self.arvore

        # Reiniciar o ponteiro de leitura de bits
        self._pos_leitura = 0
        total_bits = len(dados_comprimidos) * 8

        # Percorrer os bytes bit a bit até recuperar todos os símbolos originais
        while len(dados_descomprimidos) < num_elementos:

            # Verificar se os dados terminaram antes de recuperar todos os símbolos
            if self._pos_leitura >= total_bits:
                raise ValueError("Erro: Os dados comprimidos terminaram antes de completar a descodificação.")

            bit = self._ler_bit(dados_comprimidos)

            # O bit 0 indica que devemos ir para a esquerda
            if bit == 0:
                no_atual = no_atual["esquerda"]
            # O bit 1 indica que devemos ir para a direita
            else:
                no_atual = no_atual["direita"]

            # Verificar se chegámos a uma folha
            if no_atual["folha"]:
                # Guardar o símbolo encontrado
                dados_descomprimidos.append(no_atual["simbolo"])
                # Regressar à raiz para descodificar o próximo símbolo
                no_atual = self.arvore

        return dados_descomprimidos