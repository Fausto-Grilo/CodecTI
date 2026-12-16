# Relatório de Avaliação — Pipelines p1, p2, p3, p4

**Data:** 2026-12-16  
**Conjunto:** `data_split/dev` — 19 imagens TIFF  
**Métrica:** taxa de compressão = tamanho original / tamanho comprimido (quanto maior, melhor)  
**Critério de perda:** lossless (reconstrução bit-a-bit idêntica à original)

---

## 1. Pipelines avaliadas

| ID | Composição | Transformação de cor | Preditor | Codificador entrópico |
|----|------------|----------------------|----------|-----------------------|
| **p1** | Average + Aritmético | Não | Average (JPEG lossless modo 7) | Aritmético |
| **p2** | MED + Golomb-Rice | Não | MED (JPEG-LS / LOCO-I) | Golomb-Rice (k ótimo automático) |
| **p3** | RCT + MED + Aritmético | Sim (RCT) | MED | Aritmético |
| **p4** | RCT + Average + BWT → MTF + Huffman | Sim (RCT) | Average | BWT → MTF → Huffman |

---

## 2. Taxa de compressão — resultados agregados

Todas as 4 pipelines são **lossless em 100 % das 19 imagens** (reconstrução idêntica à original).

| Pipeline | Média | Mediana | Desvio padrão | Melhor que |
|----------|-------|---------|---------------|------------|
| **p3** | **1,5646** | 1,5531 | 0,1091 | todas as outras |
| **p1** | **1,5317** | 1,5066 | 0,1369 | p2 e p4 |
| **p2** | **1,4712** | 1,4598 | 0,1164 | p4 |
| **p4** | **0,8786** | 0,8755 | 0,0402 | nenhuma |

**Ranking:** p3 > p1 > p2 >> p4.

O p4 **expande** o arquivo (taxa < 1): o comprimido fica maior que o original. O BWT → MTF → Huffman sobre resíduos RCT+Average não consegue criar agrupamentos suficientes para compensar a sobrecuda neste conjunto.

---

## 3. Teste estatístico (conforme referência)

> Referência: https://di.aerzteblatt.de/int/archive/article/74893  
> Para mais de dois grupos relacionados (mesmas imagens avaliadas por várias pipelines), o artigo recomenda o **teste de Friedman** como omnibus não-paramétrico, seguido de comparações pareadas post-hoc (Wilcoxon signed-rank) com correção para múltiplas comparações.

### 3.1 Omnibus — Friedman

| Estatística | Valor |
|-------------|-------|
| qui-quadrado | 50,5579 |
| p-valor | < 0,000001 |
| Significativo (α = 0,05) | **Sim** |

O teste de Friedman rejeita a hipótese nula de que as quatro pipelines têm desempenho equivalente. Há diferença estatística entre elas.

### 3.2 Post-hoc — Wilcoxon signed-rank com correção Holm-Bonferroni

Todas as 6 comparações pareadas permanecem **significativas após a correção de Holm-Bonferroni** (α família-wise = 0,05). Não há empate estatístico entre nenhuma dupla.

| Comparação | p (Wilcoxon) | p (Holm-ajustado) | Signif. | Melhor |
|------------|-------------|-------------------|---------|--------|
| p3 vs p4 | 4 × 10⁻⁶ | 1,1 × 10⁻⁵ | * | p3 |
| p2 vs p3 | 8 × 10⁻⁶ | 1,5 × 10⁻⁵ | * | p3 |
| p2 vs p4 | 4 × 10⁻⁶ | 1,5 × 10⁻⁵ | * | p2 |
| p1 vs p4 | 4 × 10⁻⁶ | 1,9 × 10⁻⁵ | * | p1 |
| p1 vs p2 | 4 × 10⁻⁶ | 2,3 × 10⁻⁵ | * | p1 |
| p1 vs p3 | 0,0033 | 0,0033 | * | p3 |

---

## 4. Conclusão

1. **p3 (RCT + MED + Aritmético) é a melhor pipeline** — significativamente superior a todas as outras, incluindo p1 (p = 0,0033) e p2/p4 (p < 10⁻⁵).
2. **p1 (Average + Aritmético)** é a segunda melhor, significativamente acima de p2 e p4.
3. **p2 (MED + Golomb-Rice)** fica em terceiro, significativamente acima de p4.
4. **p4 (RCT + Average + BWT → MTF + Huffman) é muito pior** — expande os dados (0,88×) e é significativamente inferior a todas as outras pipelines em todas as comparações (p < 10⁻⁵).

**Recomendação:** usar **p3** quando a prioridade é taxa de compressão. O p4 não é adequado para este conjunto de dados na configuração atual.

---

## 5. Observações metodológicas

- O teste de Friedman é adequado porque as mesmas 19 imagens são avaliadas pelas 4 pipelines (design de medidas repetidas / relacionado).
- O teste é não-paramétrico, portanto não assume normalidade das taxas de compressão, conforme recomenda o artigo de referência.
- A correção de Holm-Bonferroni controla o erro família-wise α = 0,05 across as 6 comparações pareadas, evitando falsos positivos por múltiplos testes.
- Todos os resultados são reproduzíveis com `test_results/eval_p1p4.py` (executa `_encode_image` / `_decode_image` de `codec/pipeline.py` sobre cada imagem do dev set).
