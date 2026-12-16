# Phase 2 Implementation Summary

Este documento resume a implementação da Fase 2 (itens 7–10 do `TP2 (4).pdf`) do projeto Codec,
Teoria da Informação 2026-2027. Os números abaixo são os medidos nos conjuntos `data_split/dev`
(19 imagens) e `data_split/test` (19 imagens), divisão 50/50 por ficheiro conforme o PDF.

## 1. Quatro pipelines de codificação/descodificação ✓

Quatro pipelines lossless implementadas em `codec/pipeline.py`:

| Pipeline | Componentes | Justificação |
|---|---|---|
| **P1** | Average + Huffman + RCT | Baseline: melhor preditor fixo (~5.25 bits/canal) + Huffman rápido + RCT remove redundância inter-canal (~4.99 bits/canal). Melhor custo-benefício. |
| **P2** | CrossChannel + Golomb-Rice + RCT | R, B previstos a partir de G reconstruído (corr. G–B 0.911, R–G 0.778) + Golomb-Rice (quase ótimo para resíduos laplacianos) + RCT (~5.06 bits/canal). |
| **P3** | GAP + Aritmético + RCT | Estilo CALIC: preditor contexto-adaptativo + aritmético (limite da entropia) + RCT. Compressão máxima, mais lento. |
| **P4** | Average + BWT → MTF → RLE + RCT | Transformação de sequência (estilo bzip2) + RCT. Alternativa; BWT ignora vizinhança vertical (menos adequado a aéreas). |

Todas **lossless** (verificado em dev e teste).

## 2. API Encode/Decode ✓

CLI conforme o PDF (`encode <entrada> <saída> [pipeline]`, `decode <entrada> <saída>`):

```bash
./encode imagem.tiff imagem.codec pipeline1
./decode imagem.codec imagem_restaurada.tiff   # pipeline auto-detetado pelo cabeçalho
```

## 3. Desempenho e significância estatística (item 8)

### Desenvolvimento (19 imagens, payload do fluxo de bits)

| Pipeline | Ratio médio | Mediano | Melhor | Lossless | Tempo médio |
|---|---:|---:|---:|---:|---:|
| P1: Average + Huffman + RCT | 1.60x | 1.59x | 1.94x | 19/19 | 6.4s |
| P2: CrossChannel + Golomb-Rice + RCT | 0.96x | 0.94x | 1.05x | 19/19 | 8.6s |
| P3: GAP + Aritmético + RCT | 1.61x | 1.60x | 1.93x | 19/19 | 14.3s |
| P4: Average + BWT + MTF + RLE + RCT | 0.99x | 1.00x | 1.00x | 19/19 | 8.0s |

### Teste (19 imagens, não vistos no desenvolvimento)

| Pipeline | Ratio médio | Mediano | Melhor | Lossless | Tempo médio |
|---|---:|---:|---:|---:|---:|
| P1: Average + Huffman + RCT | 1.68x | 1.64x | 2.99x | 19/19 | 8.2s |
| P3: GAP + Aritmético + RCT | 1.69x | 1.64x | 3.12x | 19/19 | 18.1s |
| P4: Average + BWT + MTF + RLE + RCT | 1.10x | 0.99x | 2.99x | 19/19 | 10.3s |
| P2: CrossChannel + Golomb-Rice + RCT | 0.94x | 0.92x | 1.03x | 19/19 | 10.8s |

### Wilcoxon (pareado imagem a imagem)

| Comparação | Dev (p) | Teste (p) | Interpretação |
|---|---:|---:|---|
| P1 vs P2 | 3.8e-06 *** | <0.001 *** | P1 melhor |
| P1 vs P3 | 0.651 ns | 0.679 ns | empate |
| P1 vs P4 | 3.8e-06 *** | <0.001 *** | P1 melhor |
| P2 vs P3 | 3.8e-06 *** | <0.001 *** | P3 melhor |
| P2 vs P4 | 1.4e-03 ** | <0.001 *** | P4 melhor |
| P3 vs P4 | 3.8e-06 *** | <0.001 *** | P3 melhor |

**Recomendação:** Pipeline 1 — empate estatístico com P3 em compressão, ~2.2× mais rápida.

## 4. Estudo de ablação (item 9) — Pipeline 1 (Average + Huffman + RCT)

Tamanhos medem o **ficheiro completo** (cabeçalho + bits, overhead de metadados incluído).
Wilcoxon pareado imagem a imagem vs base.

### Desenvolvimento

| Etapa ablatada | Ratio médio | Δ tamanho | p vs base |
|---|---:|---:|---:|
| Base: Average + Huffman + RCT | 1.572 | 0.0% | — |
| Sem preditor (identidade) | 1.043 | +50.7% | 3.8e-06 *** |
| Sem RCT (RGB por canal) | 1.490 | +5.7% | 3.8e-06 *** |
| Preditor MED | 1.526 | +3.0% | 7.6e-06 *** |
| Preditor GAP | 1.565 | +0.4% | 2.6e-02 * |
| Entropia Golomb-Rice (k auto) | 1.586 | −0.9% | 1.6e-02 * |
| Entropia Aritmética | 1.608 | −2.3% | 3.8e-06 *** |

### Teste

| Etapa ablatada | Ratio médio | Δ tamanho | p vs base |
|---|---:|---:|---:|
| Base: Average + Huffman + RCT | 1.652 | 0.0% | — |
| Sem preditor (identidade) | 1.122 | +49.0% | 3.8e-06 *** |
| Sem RCT (RGB por canal) | 1.530 | +8.4% | 1.3e-04 *** |
| Preditor MED | 1.600 | +3.3% | 3.8e-06 *** |
| Preditor GAP | 1.644 | +0.6% | 9.7e-04 ** |
| Entropia Golomb-Rice (k auto) | 1.613 | +1.8% | 1.96e-01 ns |
| Entropia Aritmética | 1.696 | −2.4% | 3.8e-06 *** |

Todas as variantes: lossless 19/19. Conclusão: o preditor é o componente mais relevante
(~+50% de tamanho sem ele); o RCT traz ganho moderado e significativo (~6–8%); o codificador
de entropia tem efeito marginal (Huffman suficiente; aritmético ganha ~2% a custo de ~1.8× mais
tempo). Cabeçalho ≈ 2–4% do tamanho (ex.: P1 em 2.1.04.tiff — payload 532 298 B vs ficheiro
551 227 B, ~3.5%).

## 5. Ficheiros relevantes

```
codec/pipeline.py       # 4 pipelines + encode/decode API + CLI
codec/evaluate.py       # avaliação de pipelines (dev)
test_results/run_eval.py    # avaliação em qualquer diretório (dev/teste)
test_results/ablate.py      # estudo de ablação (dev e/ou teste)
test_results/phase2_results_dev.json
test_results/phase2_results_test.json
test_results/ablation_pipeline1.json
test_results/RESULTADOS_TESTES.md   # tabelas prontas para o relatório IEEE
encode / decode         # CLI (item 10 do PDF)
```
