# Estudo de Ablacão — Pipeline p3 (RCT + MED + Aritmético)

**Objetivo:** quantificar a importância de cada componente da pipeline de melhor desempenho (p3) isolando-os um de cada vez, e avaliar a relevância estatística da variação de desempenho, incluindo o overhead de armazenamento das estruturas de dados necessárias à descompressão (tabela de frequências do codificador aritmético, metadados, etc.).

**Método (4 passos):**
1. **Medição de referência (baseline):** sistema completo com todos os componentes ativados.
2. **Remoção (ablação):** retira-se uma única funcionalidade de cada vez.
3. **Reavaliação:** testa-se o sistema modificado exatamente nas mesmas condições.
4. **Comparação:** mede-se a variação de desempenho para perceber a importância do elemento removido.

**Pipeline estudada:** p3 — RCT + MED + Aritmético  
**Conjunto de dados:** `data_split/dev` — 19 imagens TIFF  
**Métrica:** taxa de compressão = tamanho original ÷ tamanho total no disco (quanto maior, melhor)  
**Tamanho total no disco:** header (MAGIC + versão + ID + shape + metadados JSON) + dados comprimidos  
**Critério de qualidade:** lossless (reconstrução bit-a-bit idêntica à original)  
**Data:** 2026-12-16

---

## 1. Configurações testadas (medidas repetidas nas mesmas 19 imagens)

| Passo | Config | Label | O que foi removido |
|:-----:|--------|-------|--------------------|
| Baseline | **BASELINE** | p3 completo: RCT + MED + Aritmético | — (sistema completo) |
| Ablation 1 | **-RCT** | sem RCT: RGB + MED + Aritmético | Transformação de cor reversível |
| Ablation 2 | **-MED** | sem MED: RCT + Identidade + Aritmético | Predição espacial (MED → Identidade) |
| Ablation 3 | **-ARITMETICO** | sem Aritmético: RCT + MED + bytes crus | Codificação entrópica (aritmético → nenhum) |

Para a configuração **-ARITMETICO**, os resíduos são serializados como bytes crus (zig-zag + `tobytes`), sem qualquer codificação entrópica. Isto mostra o custo de armazenar os resíduos sem compressão de entropia.

---

## 2. Medição de referência (baseline) — passo 1

Todas as 4 configurações são **lossless em 100 % das 19 imagens**.

| Config | Ratio médio | Ratio mediana | Total médio (bytes) | Header médio (bytes) | Dados médio (bytes) |
|:-------|------------:|--------------:|--------------------:|---------------------:|--------------------:|
| **BASELINE** | **1,5615** | 1,5515 | 1 538 449 | ~2 360 | 1 536 071 |
| -RCT | 1,4955 | 1,4776 | 1 609 517 | ~2 961 | 1 606 538 |
| -MED | 1,0690 | 1,0701 | 2 236 281 | ~2 360 | 2 232 285 |
| -ARITMETICO | 0,2500 | 0,2500 | 9 603 049 | ~2 360 | 9 602 749 |

**Interpretação do baseline:** o p3 completo comprime cerca de 1,56× o tamanho original, com um overhead de header de apenas ~2,3 KB (dominado pela tabela de frequências do codificador aritmético).

---

## 3. Remoção e reavaliação — passos 2 e 3

Cada componente foi removido um de cada vez, mantendo as restantes partes do pipeline idênticas, e o sistema foi reavaliado nas mesmas 19 imagens.

### 3.1 Sem RCT (transformação de cor)
- **Config:** RGB + MED + Aritmético
- **Ratio médio:** 1,4955 (vs 1,5615 do baseline)
- **Perda de taxa:** ~4,23 %

### 3.2 Sem MED (predição espacial)
- **Config:** RCT + Identidade + Aritmético
- **Ratio médio:** 1,0690 (vs 1,5615 do baseline)
- **Perda de taxa:** ~31,54 %

### 3.3 Sem Aritmético (codificação entrópica)
- **Config:** RCT + MED + bytes crus (sem Huffman/aritmético)
- **Ratio médio:** 0,2500 (vs 1,5615 do baseline)
- **Perda de taxa:** ~83,99 % (o ficheiro fica cerca de 4× maior que o original)

---

## 4. Comparação e importância de cada componente — passo 4

### 4.1 Teste estatístico (Wilcoxon signed-rank pareado)

Como as mesmas 19 imagens são avaliadas em todas as configurações, usou-se o teste Wilcoxon signed-rank pareado para comparar o baseline contra cada ablação.

| Comparação | Estatística W | p-valor | Signif. (α=0,05) | Perda de taxa | Conclusão |
|:-----------|--------------:|--------:|:----------------:|--------------:|:----------|
| BASELINE vs -RCT | 1,0 | 8 × 10⁻⁶ | \* | -4,23 % | RCT é importante |
| BASELINE vs -MED | 0,0 | 4 × 10⁻⁶ | \* | -31,54 % | MED é muito importante |
| BASELINE vs -ARITMETICO | 0,0 | 4 × 10⁻⁶ | \* | -83,99 % | Aritmético é crítico |

Todas as comparações são **altamente significativas** (p < 10⁻⁵). Cada componente tem um efeito estatístico real e mensurável.

### 4.2 Ranking de importância

| Ranking | Componente | Perda de taxa ao removê-lo | p-valor |
|:-------:|------------|---------------------------:|--------:|
| 1 | **Aritmético** | -83,99 % | 4 × 10⁻⁶ |
| 2 | **MED** | -31,54 % | 4 × 10⁻⁶ |
| 3 | **RCT** | -4,23 % | 8 × 10⁻⁶ |

---

## 5. Overhead de armazenamento de estruturas de dados

O codificador aritmético requer guardar a **tabela de frequências** (e demais metadados) para permitir a descompressão. Esse overhead está incluído no header do ficheiro.

| Config | Header médio (bytes) | Meta JSON médio (bytes) | Overhead % sobre o total |
|:-------|---------------------:|------------------------:|-------------------------:|
| BASELINE | ~2 360 | ~2 334 | ~0,15 % |
| -RCT | ~2 961 | ~2 935 | ~0,18 % |
| -MED | ~2 360 | ~2 334 | ~0,11 % |
| -ARITMETICO | ~2 360 | ~2 334 | ~0,02 % |

Observações:
- O overhead é **desprezível**: entre 0,02 % e 0,18 % do tamanho total do ficheiro.
- O header é dominado pela tabela de frequências do codificador aritmético (~2,3–3 KB por ficheiro).
- O p3 (RCT) tem um header ligeiramente mais pequeno que a versão sem RCT, porque os canais Y/Cb/Cr produzem distribuições de símbolo mais compactas.
- Para imagens pequenas, o overhead relativo poderia ser maior, mas neste conjunto é insignificante face ao ganho de compressão do codificador aritmético.

---

## 6. Conclusão (pronta para relatório)

- **O codificador Aritmético é o componente mais crítico:** removê-lo faz a taxa de compressão cair de 1,56× para 0,25× (perda de ~84 %), ou seja, o ficheiro comprimido fica cerca de 4× maior que o original sem codificação de entropia. Diferença estatística altamente significativa (p = 4 × 10⁻⁶).
- **A predição espacial MED é o segundo componente mais importante:** removê-la faz a taxa cair de 1,56× para 1,07× (perda de ~31,5 %). Diferença altamente significativa (p = 4 × 10⁻⁶).
- **A transformação de cor RCT tem um papel importante mas mais modesto:** removê-la faz a taxa cair de 1,56× para 1,50× (perda de ~4,2 %). Diferença estatisticamente significativa (p = 8 × 10⁻⁶).
- Todas as configurações são **lossless**.
- O **overhead de armazenamento** (tabela de frequências + metadados) é de ~2,3 KB por ficheiro (< 0,2 % do total), irrelevante na prática para este conjunto de dados.

**Recomendação:** usar **p3 (RCT + MED + Aritmético)**. Cada etapa é estatisticamente justificada, com o codificador aritmético a ser o mais crítico de todos.

---

## 7. Ficheiros relacionados

| Ficheiro | Conteúdo |
|----------|----------|
| `codec/pipeline.py` | Implementação dos pipelines e da API `encode_p3` / `decode_p3` |
| `test_results/estudio_ablacao_p3.md` | Este relatório de ablação |
| `analize de desempenho .md` | Relatório comparativo geral das 4 pipelines (p1–p4) |
| `test_results/RELATORIO_P1P4.md` | Versão Markdown do relatório geral |

---

*Notas metodológicas: Wilcoxon signed-rank é adequado para medidas repetidas nas mesmas imagens e não assume normalidade. O tamanho total em disco inclui header + dados, refletindo fielmente o custo real de armazenamento, incluindo o overhead obrigatório das estruturas de dados de descompressão.*
