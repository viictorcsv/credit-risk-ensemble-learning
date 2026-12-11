# Previsão de Risco de Crédito com Ensemble Learning: Bagging vs. Stacking

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1_AbZcoiSnaGqRhwlRRCm-nxCsxMzfl9d?usp=sharing)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-German%20Credit%20(OpenML)-2b83ba)

Estudo experimental comparando duas estratégias clássicas de combinação de modelos (*Ensemble Learning*) — **Bagging** e **Stacking** — frente a três classificadores individuais (**Random Forest**, **Regressão Logística** e **KNN**) na tarefa de identificar bons e maus pagadores no conjunto de dados **German Credit**.

---

## Sumário

- [Contexto e Objetivo](#contexto-e-objetivo)
- [Base de Dados e Análise Exploratória (EDA)](#base-de-dados-e-análise-exploratória-eda)
- [Metodologia Experimental](#metodologia-experimental)
- [Resultados e Comparação de Desempenho](#resultados-e-comparação-de-desempenho)
- [Erros de Classificação, Custo Financeiro e Curva ROC](#erros-de-classificação-custo-financeiro-e-curva-roc)
- [Conclusão: Qual Método Escolher na Análise de Crédito?](#conclusão-qual-método-escolher-na-análise-de-crédito)
- [Estrutura do Repositório e Reprodutibilidade](#estrutura-do-repositório-e-reprodutibilidade)
- [Autor](#autor)

---

## Contexto e Objetivo

Na análise de crédito, errar para um lado não tem o mesmo peso de errar para o outro: **aprovar um mau pagador** gera prejuízo direto do capital emprestado, enquanto **recusar um bom pagador** representa perda de receita. Como dados financeiros misturam informações numéricas e categóricas com forte sobreposição entre perfis, modelos isolados costumam apresentar limitações distintas entre acerto, estabilidade e calibração de probabilidades.

Este projeto investiga:
1. Como três algoritmos de famílias diferentes (**Random Forest**, **Regressão Logística** e **KNN**) se comportam isoladamente na base original.
2. Quais ganhos práticos são obtidos ao aplicar **Bagging** (comitê homogêneo de 100 árvores de decisão) e **Stacking** (combinação heterogênea dos três modelos base ponderados por uma Regressão Logística).
3. **Qual estratégia faz mais sentido na prática** para decisões reais de concessão de crédito.

---

## Base de Dados e Análise Exploratória (EDA)

Foi utilizado o conjunto público **German Credit** (`credit-g` no OpenML):
- **Instâncias:** 1.000 clientes (0 valores ausentes e 0 linhas duplicadas).
- **Atributos originais:** 20 colunas (**7 numéricas** e **13 categóricas**, totalizando 54 categorias distintas).
- **Variável alvo:** **Bom Pagador (0)** com 700 clientes (**70,0%**) e **Mau Pagador (1)** com 300 clientes (**30,0%**).

Como a base é moderadamente desbalanceada, a acurácia isolada engana: um modelo trivial que aprovasse todos os clientes já acertaria 70,0% sem barrar nenhum inadimplente. Por isso, a avaliação combina **F1-Macro**, **ROC-AUC** e **custo financeiro assimétrico**.

![Distribuição da Variável Alvo](eda1_distribuicao_alvo.png)

### Estatísticas dos Atributos Numéricos

| Atributo | Média | Desvio Padrão | Mínimo | Mediana | Máximo |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Duração do empréstimo (`duration`, meses) | 20,90 | 12,06 | 4 | 18,00 | 72 |
| Valor do crédito (`credit_amount`, DM) | 3271,26 | 2822,74 | 250 | 2319,50 | 18424 |
| Parcela sobre a renda (`installment_commitment`) | 2,97 | 1,12 | 1 | 3,00 | 4 |
| Tempo de residência (`residence_since`) | 2,84 | 1,10 | 1 | 3,00 | 4 |
| Idade (`age`, anos) | 35,55 | 11,38 | 19 | 33,00 | 75 |
| Créditos existentes (`existing_credits`) | 1,41 | 0,58 | 1 | 1,00 | 4 |
| Dependentes (`num_dependents`) | 1,16 | 0,36 | 1 | 1,00 | 2 |

### Principais Padrões Encontrados na EDA

- **Escalas muito diferentes:** o valor do empréstimo vai de 250 a 18.424 (com forte assimetria à direita), enquanto o número de dependentes varia apenas entre 1 e 2 — tornando a padronização essencial para modelos como Regressão Logística e KNN.
- **Perfil numérico dos inadimplentes:** contratos de maus pagadores tendem a ter **prazos mais longos** (mediana próxima de 24 meses contra 18 meses entre bons pagadores), valores mais altos na cauda superior e solicitantes ligeiramente mais jovens (mediana perto de 31 anos contra 34). Ainda assim, há grande sobreposição entre as faixas.

![Distribuição dos Principais Atributos Numéricos](eda2_atributos_numericos.png)

- **Sinal forte nas variáveis categóricas:** frente à média geral de **30,0%** de inadimplência, clientes com conta corrente negativa (`<0`) atingem **49,3%** de inadimplência (`n = 274`), contra apenas **11,7%** entre quem não tem conta vinculada (`no checking`, `n = 394`). No histórico de crédito (`credit_history`), `no credits/all paid` (**62,5%**, `n = 40`) e `all paid` (**57,1%**, `n = 49`) concentram risco muito acima da média.

![Taxa de Inadimplência por Categoria](eda3_taxa_inadimplencia_categoricas.png)

- **Correlação entre variáveis numéricas:** a única associação expressiva ocorre entre duração e valor do crédito (**r = 0,62**), refletindo empréstimos maiores parcelados em prazos mais longos. Todas as demais correlações ficam abaixo de 0,30 em módulo (`age` vs. `residence_since`: 0,27; `credit_amount` vs. `installment_commitment`: -0,27).

![Matriz de Correlação](eda4_correlacao_numericas.png)

---

## Metodologia Experimental

Todo o código foi implementado em Python com `scikit-learn` e semente aleatória fixa (`random_state=42`).

### Pré-processamento sem Vazamento de Dados (*Pipeline*)
Todas as transformações foram encapsuladas dentro de um `ColumnTransformer` + `Pipeline`, ajustado apenas nos dados de treino de cada rodada:
- **Colunas numéricas (7):** imputação pela mediana + padronização de escala (`StandardScaler`).
- **Colunas categóricas (13):** imputação pela moda + codificação binária (`OneHotEncoder`), expandindo os 20 atributos originais para **61 colunas numéricas**.

### Modelos Avaliados e Protocolo
Os cinco modelos foram avaliados sob **validação cruzada estratificada em 10 partes (*10-fold*)**, preservando a proporção 70%/30% em cada divisão:

- **Modelos Base (no dataset original):**
  - **KNN (*k*-Vizinhos Mais Próximos):** `n_neighbors=5`.
  - **Regressão Logística:** modelo linear probabilístico (`max_iter=1000`).
  - **Random Forest:** 100 árvores com sorteio aleatório de atributos por divisão.
- **Estratégias de Ensemble:**
  - **Bagging:** 100 árvores de decisão sem poda treinadas sobre reamostragens *bootstrap* do conjunto original.
  - **Stacking:** combina no Nível 0 os três modelos base (`Random Forest`, `Regressão Logística` e `KNN`) e usa uma `Regressão Logística` no Nível 1 treinada sobre probabilidades *out-of-fold* (`cv=5`).

### Métricas e Teste Estatístico
Foram avaliados: **Acurácia** (treino e validação), **Precisão**, **Recall** (taxa de detecção), **F1-Macro** (média equilibrada dando o mesmo peso a bons e maus pagadores), **ROC-AUC** (capacidade de ordenar clientes por probabilidade de risco, de 0 a 1), **Gap de Sobreajuste** (`Ac. Treino - Ac. Validação`), **Tempo médio de treino por fold** (`n_jobs=1`) e o **teste estatístico pareado de Wilcoxon** ($\alpha = 0{,}05$) para verificar se as diferenças em F1-Macro são estatisticamente consistentes.

---

## Resultados e Comparação de Desempenho

### Tabela Principal (Validação Cruzada 10-Fold)

| Modelo | Tipo | Ac. Treino | Ac. Validação | F1-Macro | Δ F1 vs. Melhor Base | Precisão | Recall | ROC-AUC | Δ AUC vs. Melhor Base | Gap Sobreajuste | Tempo/Fold (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN** | Base | 0,8184 | 0,7310 ± 0,0524 | 0,6175 ± 0,0819 | -6,34 p.p. | 0,6746 | 0,6136 | 0,7080 ± 0,0498 | -7,65 p.p. | 0,0874 | **0,0746** |
| **Regressão Logística** | Base | 0,7880 | 0,7520 ± 0,0275 | 0,6810 ± 0,0379 | 0,00 p.p. | 0,7038 | 0,6714 | 0,7846 ± 0,0391 | 0,00 p.p. | **0,0360** | 0,1812 |
| **Random Forest** | Base | 1,0000 | **0,7630 ± 0,0168** | 0,6658 ± 0,0281 | -1,52 p.p. | **0,7383** | 0,6526 | 0,7840 ± 0,0418 | -0,06 p.p. | 0,2370 | 0,2499 |
| **Bagging** | Ensemble | 1,0000 | 0,7600 ± 0,0313 | **0,6839 ± 0,0484** | **+0,29 p.p.** | 0,7166 | **0,6733** | 0,7820 ± 0,0362 | -0,25 p.p. | 0,2400 | 1,0104 |
| **Stacking** | Ensemble | 0,9479 | 0,7620 ± 0,0279 | 0,6817 ± 0,0462 | +0,08 p.p. | 0,7208 | 0,6700 | **0,7952 ± 0,0394** | **+1,07 p.p.** | 0,1859 | 1,9186 |

> **Destaques diretos:** ambos os *ensembles* superaram todos os modelos base em **F1-Macro**. O **Bagging** alcançou o maior F1-Macro (**0,6839**) e maior Recall (**0,6733**). O **Stacking** obteve a maior **ROC-AUC de todo o experimento (0,7952)** — superando o melhor modelo base em **+1,07 p.p.** e o Bagging em **+1,32 p.p.** — além de reduzir o sobreajuste em **22,5%** frente ao Bagging (0,1859 contra 0,2400).

### Pesos Aprendidos pelo Meta-Modelo no Stacking

A Regressão Logística do Nível 1 concentrou **84,0%** da decisão na combinação complementar entre árvores não lineares e fronteira linear, atenuando automaticamente o peso do KNN:
- **Random Forest:** coeficiente `2,5200` (**45,5%**)
- **Regressão Logística:** coeficiente `2,1342` (**38,5%**)
- **KNN:** coeficiente `0,8889` (**16,0%**)

### Teste Pareado de Wilcoxon (F1-Macro)

| Comparação | Estatística W | Valor-p | Significativo (p < 0,05) |
| :--- | :---: | :---: | :---: |
| Bagging vs. Stacking (Principal) | 21,00 | 0,9102 | Não |
| Stacking vs. Melhor Base (Regressão Logística) | 17,00 | 0,5703 | Não |
| Bagging vs. Melhor Base (Regressão Logística) | 24,00 | 0,7695 | Não |

No ponto de corte padrão (0,50), os testes apontam **empate técnico estatístico em F1-Macro** entre Bagging, Stacking e a Regressão Logística.

### Estabilidade entre Folds e Curva de Convergência

O boxplot abaixo evidencia a instabilidade do **KNN** (oscilando de ~0,50 a 0,77) e mostra que o **Stacking** alcança a maior mediana entre todos os modelos (~0,694), seguido de perto pela Regressão Logística e pelo Bagging.

![Estabilidade do F1-Macro nos 10 Folds](fig1_estabilidade_folds.png)

Na curva de convergência do Bagging, o ganho ocorre rapidamente entre 5 e 50 árvores — atingindo o pico de **0,6932** com **50 estimadores** — e estabiliza a partir de 100 árvores (0,6839), sem benefícios adicionais ao subir para 150 ou 200 árvores. Ou seja, reduzir o Bagging de 100 para 50 árvores corta o tempo de treino pela metade mantendo o desempenho.

![Curva de Convergência do Bagging](fig2_curva_convergencia.png)

---

## Erros de Classificação, Custo Financeiro e Curva ROC

Para avaliar o impacto prático na concessão de crédito, as matrizes de confusão abaixo reúnem as previsões *out-of-fold* nos 1.000 clientes. Além do total de erros, aplicou-se a métrica clássica de **custo assimétrico da base German Credit (5:1)**: aprovar um mau pagador (**FN**) penaliza **5 vezes mais** do que recusar um bom pagador (**FP**).

![Matrizes de Confusão Out-of-Fold](fig3_matrizes_confusao.png)

| Modelo | VN (Bom→Bom) | FP (Bom→Mau) | FN (Mau→Bom) | VP (Mau→Mau) | Total de Erros | Maus Detectados (%) | Bons Aprovados (%) | Custo 5:1 (`5×FN + FP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN** (Base) | 635 | 65 | 204 | 96 | 269 | 32,00% | 90,71% | 1085 |
| **Regressão Logística** (Base) | 611 | 89 | 159 | 141 | 248 | **47,00%** | 87,29% | **884** |
| **Random Forest** (Base) | 650 | 50 | 187 | 113 | **237** | 37,67% | **92,86%** | 985 |
| **Bagging** (Ensemble) | 623 | 77 | 163 | 137 | 240 | 45,67% | 89,00% | 892 |
| **Stacking** (Ensemble) | 630 | 70 | 168 | 132 | 238 | 44,00% | 90,00% | 910 |

- **Random Forest** errou menos no total (237), mas foi permissivo demais com risco: deixou passar **187 maus pagadores** (custo 985).
- **Regressão Logística** foi a que mais barrou inadimplentes (141 detectados; menor custo 5:1 = **884**), à custa de recusar 89 bons clientes.
- **Bagging** e **Stacking** equilibraram esses extremos: o Bagging atingiu o segundo menor custo (**892**), enquanto o Stacking quase igualou o menor total de erros do Random Forest (**238**), mas detectando **19 inadimplentes a mais** (reduzindo o custo em 75 pontos frente ao Random Forest).

### Curva ROC Comparativa

A curva ROC avalia a capacidade do modelo de separar bons e maus pagadores em **todos os pontos de corte possíveis**, não apenas no corte fixo de 50%. O **Stacking** destaca-se consistentemente acima de todos os competidores (**AUC = 0,7943**), confirmando que combinar famílias heterogêneas melhora o ranqueamento de risco.

![Curva ROC Comparativa](fig4_curva_roc.png)

---

## Conclusão: Qual Método Escolher na Análise de Crédito?

Não existe um único "vencedor absoluto" para qualquer cenário — a escolha ideal para separar bons e maus pagadores depende de como a política de crédito opera na prática:

### 1. Melhor escolha geral para sistemas de *Credit Scoring*: **Stacking**
Em operações reais de crédito (bancos e fintechs), raramente se usa o corte fixo de 50%: calcula-se um *score* de probabilidade de inadimplência e ajusta-se o ponto de corte (*threshold*) conforme o apetite de risco e a taxa de juros da carteira. Nesse cenário, o **Stacking** mostra-se a alternativa mais vantajosa por entregar:
- A **maior ROC-AUC do estudo (0,7952 no CV / 0,7943 OOF)**, ou seja, a melhor capacidade de ordenar quem tem menor e maior risco de dar calote.
- **22,5% menos sobreajuste** do que o Bagging.
- Custo computacional plenamente viável (**1,92 s/fold**, menos do que o dobro do Bagging).

### 2. Melhor *ensemble* pronto para uso no corte padrão (50%) e com menor custo de treino: **Bagging**
Se o objetivo for usar um único comitê de árvores diretamente no ponto de corte padrão, priorizando bloquear inadimplentes sem manter múltiplos algoritmos em produção, o **Bagging** levou leve vantagem sobre o Stacking em **F1-Macro (0,6839)**, detecção de maus pagadores (**45,67%**) e **custo financeiro 5:1 (892 contra 910)** — além de poder rodar com **50 árvores**, dobrando a velocidade sem perda de F1-Macro.

### 3. Quando explicabilidade regulatória e simplicidade são obrigatórias: **Regressão Logística**
A **Regressão Logística** isolada reforça uma lição importante em Ciência de Dados: modelos simples bem pré-processados são concorrentes fortes. Ela teve o **menor custo financeiro 5:1 no corte padrão (884)**, a maior detecção de maus pagadores (**47,00%**), quase nenhum sobreajuste (**0,0360**), tempo de treino mínimo (**0,18 s/fold**) e transparência total para justificar recusas de crédito a clientes e auditorias.

### 4. Por que evitar Random Forest isolado (no corte padrão) e KNN neste problema
- **Random Forest (sem ajuste de limiar):** apesar da maior acurácia (76,30%), foi o segundo pior em custo financeiro (985) por aprovar muitos inadimplentes (187 FN).
- **KNN:** ficou atrás em todas as métricas principais (ROC-AUC de 0,7080 e F1-Macro de 0,6175) e apresentou alta instabilidade entre partições.

### Próximos Passos Recomendados
- Otimizar o ponto de corte (*threshold*) das probabilidades do **Stacking** diretamente para minimizar o custo 5:1.
- Substituir o **KNN** no Nível 0 do Stacking por um algoritmo mais competitivo em dados tabulares (como *Gradient Boosting* ou *LightGBM*).
- Aplicar regularização/poda nas árvores do Bagging e do Random Forest via validação cruzada aninhada para reduzir o sobreajuste.

---

## Estrutura do Repositório e Reprodutibilidade

Para reproduzir todo o experimento e regerar os gráficos e tabelas, basta abrir o notebook completo no Google Colab:
- **Notebook:** [Abrir no Google Colab](https://colab.research.google.com/drive/1_AbZcoiSnaGqRhwlRRCm-nxCsxMzfl9d?usp=sharing)

```text
.
├── README.md
├── eda1_distribuicao_alvo.png
├── eda2_atributos_numericos.png
├── eda3_taxa_inadimplencia_categoricas.png
├── eda4_correlacao_numericas.png
├── fig1_estabilidade_folds.png
├── fig2_curva_convergencia.png
├── fig3_matrizes_confusao.png
└── fig4_curva_roc.png
```

---

## Autor

**Pedro Victor Soares da Silva Araújo**  
Graduando em Ciência da Computação — Instituto Federal do Maranhão (IFMA)  
Contato: `pedrosoares@acad.ifma.edu.br`
