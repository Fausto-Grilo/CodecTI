# Resultados dos Testes — Fase 2 (TP2, Teoria da Informação 2026-2027)

Resultados dos testes pedidos na parte 2 do `TP2 (4).pdf` (itens 7 a 10: quatro pipelines,
implementação com análise de desempenho e significância estatística, estudo de ablação e API
encode/decode), formatados para cópia direta no relatório IEEE.

## 1. O que foi testado

| Item do PDF | O que foi feito | Onde |
|---|---|---|
| 7 | Quatro pipelines de codificação/descodificação propostas com justificação teórica | Secção 3 |
| 8 | Implementação das pipelines, desempenho e teste de significância estatística (Wilcoxon) | Secções 4 e 5 |
| 9 | Estudo de ablação da melhor pipeline (ganho por etapa + significância, overhead incluído) | Secção 6 |
| 10 | API `encode`/`decode` via linha de comandos | Secção 7 |

Todas as codificações são **sem perdas (lossless)**: `decode(encode(x)) == x` em todas as imagens e pipelines.

## 2. Dataset utilizado

A divisão segue o PDF: 50% desenvolvimento / 50% teste, aleatória e por ficheiro (ficheiro pertence a um só conjunto).

| Conjunto | Ficheiros | Dimensões |
|---|---|---|
| `data_split/dev` | 19 TIFF | 512×512 (6) e 1024×1024 RGB (13) |
| `data_split/test` | 19 TIFF | 512×512 (6), 1024×1024 (12) e 2250×2250 RGB (1: wash-ir) |

Resultados brutos: `test_results/phase2_results_dev.json`, `test_results/phase2_results_test.json`,
`test_results/ablation_pipeline1.json`.

**Convenção de tamanhos:** a comparação de pipelines (secção 4) mede o *payload* do fluxo de bits
(sem cabeçalho); o estudo de ablação (secção 6) mede o **ficheiro completo** (cabeçalho + bits),
logo inclui o overhead de metadados (árvore de Huffman, parâmetros k do Golomb-Rice, informação
do RCT, etc.), como pede o item 9.

## 3. As quatro pipelines (item 7)

| Pipeline | Componentes | Justificação teórica |
|---|---|---|
| **P1** | Average (JPEG-LS modo 7) + Huffman + RCT | Baseline: melhor preditor fixo (~5.25 bits/canal) + Huffman rápido e quase ótimo + RCT remove redundância inter-canal (~4.99 bits/canal). Melhor custo-benefício. |
| **P2** | CrossChannel + Golomb-Rice + RCT | R e B previstos a partir de G reconstruído (corr. G–B 0.911, R–G 0.778) + Golomb-Rice (quase ótimo para resíduos laplacianos) + RCT (~5.06 bits/canal). |
| **P3** | GAP + Aritmético + RCT | Estilo CALIC: preditor contexto-adaptativo + codificação aritmética (atinge o limite da entropia) + RCT. Compressão máxima, mais lento. |
| **P4** | Average + BWT → MTF → RLE + RCT | Transformação de sequência (estilo bzip2) sobre resíduos + RCT. Incluída como alternativa; BWT ignora vizinhança vertical, menos adequado a fotografias aéreas. |

## 4. Desempenho de compressão (item 8)

### 4.1 Conjunto de desenvolvimento (19 imagens)

| Pipeline | Ratio médio | Ratio mediano | Melhor ratio | Lossless | Tempo médio |
|---|---:|---:|---:|---:|---:|
| P1: Average + Huffman + RCT | **1.60x** | 1.59x | 1.94x | 19/19 | 6.4s |
| P2: CrossChannel + Golomb-Rice + RCT | 0.96x | 0.94x | 1.05x | 19/19 | 8.6s |
| P3: GAP + Aritmético + RCT | **1.61x** | 1.60x | 1.93x | 19/19 | 14.3s |
| P4: Average + BWT + MTF + RLE + RCT | 0.99x | 1.00x | 1.00x | 19/19 | 8.0s |

### 4.2 Conjunto de teste (19 imagens, dados não vistos no desenvolvimento)

| Pipeline | Ratio médio | Ratio mediano | Melhor ratio | Lossless | Tempo médio |
|---|---:|---:|---:|---:|---:|
| P1: Average + Huffman + RCT | **1.68x** | 1.64x | 2.99x | 19/19 | 8.2s |
| P2: CrossChannel + Golomb-Rice + RCT | 0.94x | 0.92x | 1.03x | 19/19 | 10.8s |
| P3: GAP + Aritmético + RCT | **1.69x** | 1.64x | 3.12x | 19/19 | 18.1s |
| P4: Average + BWT + MTF + RLE + RCT | 1.10x | 0.99x | 2.99x | 19/19 | 10.3s |

Interpretação: P1 e P3 empatam em compressão; P2 e P4 **expande** os dados (ratio < 1x) neste
dataset (aéreo), logo comprimem pior que o ficheiro cru.

## 5. Significância estatística (teste de Wilcoxon, pareado imagem a imagem)

### 5.1 Desenvolvimento

| Comparação | p | Signif. | Melhor |
|---|---:|---|---|
| P1 vs P2 | 3.8e-06 | *** | P1 |
| P1 vs P3 | 0.651 | ns | empate |
| P1 vs P4 | 3.8e-06 | *** | P1 |
| P2 vs P3 | 3.8e-06 | *** | P3 |
| P2 vs P4 | 1.4e-03 | ** | P4 |
| P3 vs P4 | 3.8e-06 | *** | P3 |

### 5.2 Teste

| Comparação | p | Signif. | Melhor |
|---|---:|---|---|
| P1 vs P2 | <0.001 | *** | P1 |
| P1 vs P3 | 0.679 | ns | empate |
| P1 vs P4 | <0.001 | *** | P1 |
| P2 vs P3 | <0.001 | *** | P3 |
| P2 vs P4 | <0.001 | *** | P4 |
| P3 vs P4 | <0.001 | *** | P3 |

Legenda: \*\*\* p < 0.001, \*\* p < 0.01, \* p < 0.05, ns não significativo.

## 6. Estudo de ablação (item 9) — melhor pipeline: **P1 (Average + Huffman + RCT)**

Escolha: P1 e P3 empatam estatisticamente em compressão (dev p=0.651, teste p=0.679), mas P1 é
~2.2× mais rápido. Cada etapa foi removida/alterada uma de cada vez; tamanhos medem o ficheiro
completo (cabeçalho incluído = overhead de metadados). Wilcoxon pareado imagem a imagem.

### 6.1 Desenvolvimento

| Etapa ablatada | Ratio médio | Δ tamanho vs base | p vs base | Signif. |
|---|---:|---:|---:|---|
| Base: Average + Huffman + RCT | 1.572 | 0.0% | — | — |
| Sem preditor (identidade) | 1.043 | +50.7% | 3.8e-06 | *** |
| Sem RCT (canais RGB independentes) | 1.490 | +5.7% | 3.8e-06 | *** |
| Preditor MED | 1.526 | +3.0% | 7.6e-06 | *** |
| Preditor GAP | 1.565 | +0.4% | 2.6e-02 | \* |
| Entropia Golomb-Rice (k automático) | 1.586 | −0.9% | 1.6e-02 | \* |
| Entropia Aritmética | 1.608 | −2.3% | 3.8e-06 | *** |

### 6.2 Teste

| Etapa ablatada | Ratio médio | Δ tamanho vs base | p vs base | Signif. |
|---|---:|---:|---:|---|
| Base: Average + Huffman + RCT | 1.652 | 0.0% | — | — |
| Sem preditor (identidade) | 1.122 | +49.0% | 3.8e-06 | *** |
| Sem RCT (canais RGB independentes) | 1.530 | +8.4% | 1.3e-04 | *** |
| Preditor MED | 1.600 | +3.3% | 3.8e-06 | *** |
| Preditor GAP | 1.644 | +0.6% | 9.7e-04 | \*\* |
| Entropia Golomb-Rice (k automático) | 1.613 | +1.8% | 1.96e-01 | ns |
| Entropia Aritmética | 1.696 | −2.4% | 3.8e-06 | *** |

Todas as variantes: **lossless 19/19**.

**Leitura do ablação:** o preditor contribui com a maior parte da compressão (~+50% de tamanho
sem ele); o RCT traz um ganho moderado e significativo (~6–8%); trocar Huffman por aritmético
ganha ~2% de compressão a custo de ~1.8× mais tempo; Golomb-Rice é equivalente ao Huffman
(não significativo no teste). Sobrecarga do cabeçalho: cerca de 2–4% do tamanho (ex.: P1 em
2.1.04.tiff — payload 532 298 B vs ficheiro completo 551 227 B, ~3.5%).

## 7. API encode / decode (item 10)

Sintaxe pedida no PDF:

```
encode <ficheiro_entrada> <ficheiro_saida> [pipeline]
decode <ficheiro_entrada> <ficheiro_saida>
```

Os scripts `./encode` e `./decode` estão na raiz do repositório. O pipeline é gravado no
cabeçalho do ficheiro comprimido, pelo que `./decode` o deteta automaticamente.

Exemplos:

```bash
# Comprimir (pipeline padrão: pipeline2)
./encode imagem.tiff imagem.codec pipeline1

# Descomprimir (pipeline auto-detetado do cabeçalho)
./decode imagem.codec imagem_restaurada.tiff

# Listar pipelines disponíveis
python3 -m codec.pipeline list
```

Verificação feita: round-trip `encode → decode` sem perdas em todas as 4 pipelines sobre uma
imagem de desenvolvimento (2.1.04.tiff), e lossless 100% em todos os 38 pares dev+teste nas
execuções acima.

## 8. Conclusão para o relatório

Recomenda-se a **Pipeline 1 (Average + Huffman + RCT)** como melhor trade-off: compressão
estatisticamente igual à melhor (P3, diferenças não significativas), com cerca de metade do
tempo de execução. P2 e P4 não se justificam neste dataset (expandem os dados). O preditor
espacial é o componente mais relevante do pipeline, seguido do RCT; a escolha do codificador de
entropia tem efeito marginal (Huffman já é suficiente; aritmético ganha ~2% a custo de mais
tempo).

## Ficheiros de dados brutos

- `test_results/phase2_results_dev.json` — 76 resultados (4 pipelines × 19 imagens, dev)
- `test_results/phase2_results_test.json` — 76 resultados (4 pipelines × 19 imagens, teste)
- `test_results/ablation_pipeline1.json` — ablação completa por imagem (dev + teste)
- `test_results/phase2_stats_dev.json` — testes Wilcoxon do conjunto de dev
