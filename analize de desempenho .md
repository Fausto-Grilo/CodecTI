# Analise de desempenho — Pipelines p1, p2, p3, p4

**Objetivo:** comparar o desempenho de quatro pipelines de compressão de imagem sem perdas (p1–p4) e avaliar a significância estatística das diferenças entre elas.

**Conjunto de dados:** `data_split/dev` — 19 imagens TIFF.  
**Métrica:** taxa de compressão = tamanho original ÷ tamanho comprimido (quanto maior, melhor).  
**Critério de qualidade:** lossless (reconstrução bit-a-bit idêntica à original).  
**Data:** 2026-12-16.

---

## 1. O que foi feito

Foram executadas as quatro pipelines sobre as 19 imagens do conjunto `dev`, medindo para cada imagem:
- taxa de compressão (ratio),
- se a reconstrução é lossless,
- tempo total (encode + decode).

Em seguida foi aplicado o teste estatístico recomendado no artigo de referência (https://di.aerzteblatt.de/int/archive/article/74893):
- Omnibus para mais de dois grupos relacionados: **teste de Friedman**.
- Comparações pareadas post-hoc: **Wilcoxon signed-rank** com correção **Holm-Bonferroni** (α família-wise = 0,05).

---

## 2. Pipelines avaliadas

| ID | Composição | Transformação de cor | Preditor | Codificador entrópico |
|----|------------|----------------------|----------|-----------------------|
| p1 | Average + Aritmético | Não | Average (JPEG lossless modo 7) | Aritmético |
| p2 | MED + Golomb-Rice | Não | MED (JPEG-LS / LOCO-I) | Golomb-Rice (k ótimo automático) |
| p3 | RCT + MED + Aritmético | Sim (RCT) | MED | Aritmético |
| p4 | RCT + Average + BWT → MTF + Huffman | Sim (RCT) | Average | BWT → MTF → Huffman |

---

## 3. Resultados — taxa de compressão

Todas as 4 pipelines são **lossless em 100 % das 19 imagens** (reconstrução idêntica à original).

| Rank | Pipeline | Média | Mediana | Desvio padrão | Veredito |
|:----:|----------|-------|---------|---------------|----------|
| 1.º | p3 — RCT + MED + Aritmético | 1,5646 | 1,5531 | 0,1091 | Melhor de todas |
| 2.º | p1 — Average + Aritmético | 1,5317 | 1,5066 | 0,1369 | Acima de p2 e p4 |
| 3.º | p2 — MED + Golomb-Rice | 1,4712 | 1,4598 | 0,1164 | Acima de p4 |
| 4.º | p4 — RCT + Average + BWT → MTF + Huffman | 0,8786 | 0,8755 | 0,0402 | Expande (ratio < 1) |

**Ranking:** p3 > p1 > p2 >> p4.

---

## 4. Teste estatístico

### 4.1 Omnibus — Teste de Friedman

| Estatística | Valor |
|-------------|-------|
| Qui-quadrado | 50,5579 |
| p-valor | < 0,000001 |
| Significativo (α = 0,05) | **Sim** |

Interpretação: Friedman rejeita a hipótese nula de que as quatro pipelines têm desempenho equivalente. Há diferença estatística entre elas.

### 4.2 Post-hoc — Wilcoxon pareado com correção Holm-Bonferroni

Todas as seis comparações permanecem significativas após a correção de Holm-Bonferroni (erro família-wise α = 0,05).

| Comparação | p (Wilcoxon) | p (Holm-ajustado) | Signif. | Melhor |
|------------|--------------|-------------------|---------|--------|
| p3 vs p4 | 4 × 10⁻⁶ | 1,1 × 10⁻⁵ | * | p3 |
| p2 vs p3 | 8 × 10⁻⁶ | 1,5 × 10⁻⁵ | * | p3 |
| p2 vs p4 | 4 × 10⁻⁶ | 1,5 × 10⁻⁵ | * | p2 |
| p1 vs p4 | 4 × 10⁻⁶ | 1,9 × 10⁻⁵ | * | p1 |
| p1 vs p2 | 4 × 10⁻⁶ | 2,3 × 10⁻⁵ | * | p1 |
| p1 vs p3 | 0,0033 | 0,0033 | * | p3 |

Legenda: * = significativo após correção de Holm-Bonferroni.

---

## 5. Conclusão (pronta para copiar para um relatório)

- **p3 (RCT + MED + Aritmético) é a melhor pipeline.** É significativamente superior a todas as outras, incluindo p1 (p = 0,0033) e p2/p4 (p < 10⁻⁵).
- **p1 (Average + Aritmético) é a segunda melhor**, significativamente acima de p2 e p4.
- **p2 (MED + Golomb-Rice) fica em terceiro**, significativamente acima de p4.
- **p4 (RCT + Average + BWT → MTF + Huffman) é muito pior:** expande os dados (0,88×, ou seja, o comprimido fica maior que o original) e é significativamente inferior a todas as outras pipelines em todas as comparações (p < 10⁻⁵).

**Recomendação:** usar **p3** quando a prioridade é a taxa de compressão. O p4 não é adequado para este conjunto de dados na configuração atual.

---

## 6. Como reproduzir

Os resultados são gerados por `test_results/eval_p1p4.py`, que chama `_encode_image` / `_decode_image` de `codec/pipeline.py` sobre cada imagem do dev set.

```bash
# Da raiz do projeto:
python3 -m test_results.eval_p1p4
```

O script imprime as tabelas de média, mediana, desvio, teste de Friedman e as comparações post-hoc Wilcoxon com correção Holm-Bonferroni.

---

## 7. Ficheiros relacionados

| Ficheiro | Conteúdo |
|----------|----------|
| `codec/pipeline.py` | Registo dos pipelines `p1`–`p4` e implementação do estágio BWT → MTF → Huffman (p4). |
| `test_results/eval_p1p4.py` | Script de execução e análise estatística. |
| `test_results/RELATORIO_P1P4.md` | Versão Markdown do relatório completo. |
| `test_results/relatorio_p1p4.html` | Versão HTML do relatório completo. |
| `https://di.aerzteblatt.de/int/archive/article/74893` | Artigo de referência para o teste de Friedman e comparações post-hoc. |

---

*Notas metodológicas: o teste de Friedman é adequado porque as mesmas 19 imagens são avaliadas pelas 4 pipelines (design de medidas repetidas / relacionado). É não-paramétrico, portanto não assume normalidade das taxas de compressão. A correção de Holm-Bonferroni controla o erro família-wise α = 0,05 nas 6 comparações pareadas, evitando falsos positivos por múltiplos testes.*
