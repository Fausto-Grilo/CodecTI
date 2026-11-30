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

    def encode(self, dados):
        """
        Recebe os dados originais e devolve a bitstring comprimida
        e o dicionário de Huffman.
        """

        # Garantir que os dados estão no formato NumPy
        dados_np = np.asarray(dados)

        # Calcular as frequências dos símbolos
        frequencias = self.calcular_frequencias(dados_np)

        # Construir a árvore e obter o dicionário de códigos
        arvore_dict = self.construir_arvore(frequencias)

        # Obter os códigos de Huffman de cada símbolo
        codigos = []

        for simbolo in dados_np:
            codigos.append(arvore_dict[simbolo])

        # Juntar todos os códigos numa única bitstring
        bitstring = "".join(codigos)

        return bitstring, arvore_dict

    def decode(self, bitstring):
        """
        Recebe a bitstring comprimida e reconstrói os dados originais
        percorrendo diretamente a árvore de Huffman.
        """

        # Verificar se existe uma árvore construída
        if self.arvore is None:
            if bitstring == "":
                return []
            
            # Imprime o erro e 
            raise ValueError("Erro: Não existe uma árvore de Huffman para descodificar.")

        # Caso a árvore tenha apenas um símbolo (0 entropia)
        if self.arvore["folha"]:
            for bit in bitstring:
                if bit != "0":
                    raise ValueError("Erro: A bitstring contém bits inválidos para um símbolo único.")
            
            return [self.arvore["simbolo"]] * len(bitstring)

        # Lista para guardar os símbolos descodificados
        dados_descomprimidos = []

        # Começar a percorrer a árvore a partir da raiz
        no_atual = self.arvore

        # Percorrer a bitstring bit a bit
        for bit in bitstring:

            # O bit 0 indica que devemos ir para a esquerda
            if bit == "0":
                no_atual = no_atual["esquerda"]
            # O bit 1 indica que devemos ir para a direita
            elif bit == "1":
                no_atual = no_atual["direita"]
            else:
                raise ValueError(f"Erro: A bitstring contém um carácter inválido ('{bit}').")

            # Verificar se chegámos a uma folha
            if no_atual["folha"]:
                # Guardar o símbolo encontrado
                dados_descomprimidos.append(no_atual["simbolo"])
                # Regressar à raiz para descodificar o próximo símbolo
                no_atual = self.arvore

        # Verificar se a descodificação terminou na raiz
        if no_atual is not self.arvore:
            raise ValueError("Erro: A bitstring terminou a meio de um código Huffman.")

        return dados_descomprimidos