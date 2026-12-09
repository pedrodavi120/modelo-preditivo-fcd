# Predição de Evasão no Ensino Superior — Pipeline Preditivo (UCI ID 697)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pedrodavi120/modelo-preditivo-fcd/blob/main/notebooks/modelo_preditivo_evasao_ufrn.ipynb)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://modelo-preditivo-fcd-fjzlfzehfemjz3atflf9fj.streamlit.app/)

| Identificação Acadêmica | |
| --- | --- |
| **Instituição** | Universidade Federal do Rio Grande do Norte (UFRN) |
| **Curso** | TADS — Tecnólogo em Análise e Desenvolvimento de Sistemas (EAJ) |
| **Disciplina** | FUNDAMENTOS E TÉCNICAS EM CIÊNCIA DE DADOS (FCD) |
| **Professor** | JOSENALDE BARBOSA DE OLIVEIRA |
| **Trabalho** | Seminário — Modelo Preditivo & Data Product Canvas |
| **Integrantes** | Pedro Davi, Natanael Lucas e Cleiton Mizael |
| **Colab Completo** | [`notebooks/modelo_preditivo_evasao_ufrn.ipynb`](./notebooks/modelo_preditivo_evasao_ufrn.ipynb) |

**Cleiton Mizael** monta a apresentação de 10 slides com base no [roteiro do seminário, divisão das falas e roteiro do vídeo curto](./docs/GUIA_SLIDES_APRESENTACAO.md), utilizando os gráficos gerados em [`models/figures/`](./models/figures/).

Projeto completo ponta a ponta de Ciência de Dados — estruturado pelo **Data Product Canvas** ([Leandro Carvalho](https://medium.com/@leandroscarvalho/data-product-canvas-cd91f24776b1)) — para prever precocemente o **risco de evasão no ensino superior** a partir da base pública oficial **UCI Machine Learning Repository (ID 697)**, comparando **5 algoritmos supervisionados** (`Random Forest`, `Regressão Logística`, `SVM`, `MLP` e `KNN`), segmentação exploratória (**K-Means**), notebook executável no **Google Colab** e aplicação interativa **Streamlit (100% PT-BR)**.

---

## 1. Divisão de Contribuições da Equipe

| Integrante | Papel no Projeto | Entregas Executadas |
| --- | --- | --- |
| **Pedro Davi** | Arquitetura, Canvas & Aplicação Streamlit | Caracterização do problema, estruturação dos 10 blocos do *Data Product Canvas* (`docs/DATA_PRODUCT_CANVAS.md`), arquitetura do repositório, desenvolvimento do app Streamlit em PT-BR (`app/streamlit_app.py`) e validação ponta a ponta. |
| **Natanael Lucas** | Engenharia de Dados (ETL), EDA & K-Means | Extração da base oficial UCI (`id=697`), mapeamento dos 17 cursos, limpeza e engenharia de atributos sem *data leakage* (`src/data_prep.py`), análise exploratória e segmentação K-Means (`k=4`). |
| **Cleiton Mizael** | Modelagem Preditiva, Avaliação & Slides | Pipeline comparativo de 5 classificadores (`src/train_pipeline.py`), validação cruzada estratificada (5-fold), avaliação no conjunto de teste (ROC-AUC, Matriz de Confusão, *Permutation Importance*), serialização `.joblib`, roteiro ([`docs/GUIA_SLIDES_APRESENTACAO.md`](./docs/GUIA_SLIDES_APRESENTACAO.md)) e montagem dos slides. |

---

## 2. Arquitetura do Pipeline Ponta a Ponta

```mermaid
flowchart LR
    RAW["Base Oficial UCI (ID 697)\ndata/raw/evasao_ensino_superior_uci.csv\n(4.424 estudantes x 37 cols)"] --> ETL["ETL & Engenharia de Atributos\nsrc/data_prep.py\n(3.630 concluídos | 17 cursos | Zero Leakage)"]
    ETL --> KM["Segmentação Exploratória\nK-Means (k=4, StandardScaler)"]
    ETL --> SPLIT["Split Estratificado\nTreino 80% (2.904) | Teste 20% (726)"]
    SPLIT --> CV["5-Fold Stratified CV\nRandom Forest • Logística • SVM • MLP • KNN"]
    CV --> BEST["Modelo Campeão\nRandom Forest (Teste AUC = 0,9714 | Acc = 93,1%)"]
    BEST --> ART["Artefatos\nmodelo_preditivo_pipeline.joblib\nmodel_metadata.json + 6 gráficos"]
    ART --> APP["Consumo em Produção\napp/streamlit_app.py (PT-BR) & Google Colab"]
```

---

## 3. Conformidade com os Requisitos da Disciplina

| Requisito do Professor | Onde Foi Implementado |
| --- | --- |
| **Itens do Data Product Canvas (problema, dados, solução, KPIs)** | [`docs/DATA_PRODUCT_CANVAS.md`](./docs/DATA_PRODUCT_CANVAS.md) e aba dedicada no Streamlit. |
| **Caracterização do problema e indicadores qualitativos** | Classificação Binária Supervisionada (`evasao`) + K-Means exploratório; indicadores de *Zero Data Leakage*, Explicabilidade (*Permutation Importance*), Reprodutibilidade e Usabilidade. |
| **Comparação de múltiplos algoritmos (inspiração nos notebooks de aula)** | `Random Forest`, `Regressão Logística`, `SVM (RBF)`, `MLP (Rede Neural)` e `KNN` em [`src/train_pipeline.py`](./src/train_pipeline.py) e no notebook Colab. |
| **Link do Google Colab com pipeline completo** | [`notebooks/modelo_preditivo_evasao_ufrn.ipynb`](./notebooks/modelo_preditivo_evasao_ufrn.ipynb) (executado e com fallback direto para o CSV oficial do UCI). |
| **Aplicativo Streamlit consumindo o modelo** | [`app/streamlit_app.py`](./app/streamlit_app.py) em PT-BR carregando `models/modelo_preditivo_pipeline.joblib`. |
| **Roteiro de slides (15 min máx.) + orientação contra demo ao vivo** | [`docs/GUIA_SLIDES_APRESENTACAO.md`](./docs/GUIA_SLIDES_APRESENTACAO.md) com divisão das falas (10 slides montados por Cleiton Mizael) e roteiro do vídeo curto (~2 min). |

---

## 4. Resultados Reais Obtidos

- **Base Curada:** `3.630` estudantes com desfecho concluído (`794` registros ainda cursando `Enrolled` removidos), sendo `1.421` (`39,15%`) de **Evasão (`1`)** e `2.209` (`60,85%`) de **Conclusão (`0`)**, em `17` cursos de graduação e `0` valores ausentes.
- **Comparação dos Modelos (5-Fold CV no Treino e Avaliação no Teste 20%):**

| Algoritmo | CV ROC-AUC | CV F1-Score | Teste ROC-AUC | Teste F1-Score | Teste Acurácia |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Campeão)** | **0,9532** (&plusmn; 0,0090) | **0,8706** | **0,9714** | **0,9107** | **93,11%** |
| Regressão Logística | 0,9474 (&plusmn; 0,0096) | 0,8725 | 0,9770 | 0,9120 | 93,11% |
| SVM (RBF) | 0,9465 (&plusmn; 0,0096) | 0,8681 | 0,9786 | 0,9111 | 93,25% |
| MLP (`64, 32`) | 0,9426 (&plusmn; 0,0123) | 0,8708 | 0,9801 | 0,9120 | 93,11% |
| KNN (`n_neighbors=11`) | 0,9331 (&plusmn; 0,0126) | 0,8503 | 0,9704 | 0,8926 | 92,01% |

- **Matriz de Confusão do Campeão (`Random Forest`, Teste = 726):** `421` Conclusões corretas (VN), `21` Falsos Positivos, `29` Falsos Negativos e `255` Evasões corretas (VP) — Precisão `92,39%` e Recall `89,79%`.
- **Principais Preditores (*Permutation Importance*):** `taxa_aprovacao_2s` (`+0,0266` AUC), `disc_aprovadas_2s` (`+0,0115`), `mensalidade_em_dia` (`+0,0107`), `taxa_aprovacao_1s` (`+0,0106`) e `curso` (`+0,0054`).

---

## 5. Estrutura de Diretórios

```text
modelo-preditivo-fcd/
├── app/
│   └── streamlit_app.py                     # Aplicação Streamlit (PT-BR) consumindo o modelo
├── data/
│   ├── raw/evasao_ensino_superior_uci.csv   # Base oficial UCI ID 697 (4.424 registros)
│   └── processed/evasao_ensino_superior_clean.csv # Base curada + cluster K-Means
├── docs/
│   ├── DATA_PRODUCT_CANVAS.md               # Canvas completo (3 Visões / 10 Blocos)
│   └── GUIA_SLIDES_APRESENTACAO.md          # Roteiro cronometrado (15 min) + roteiro do vídeo
├── models/
│   ├── modelo_preditivo_pipeline.joblib     # Pipeline vencedor serializado
│   ├── model_metadata.json                  # Métricas, curvas ROC, importâncias e clusters
│   └── figures/                             # 6 gráficos em alta resolução para os slides
├── notebooks/
│   └── modelo_preditivo_evasao_ufrn.ipynb   # Notebook completo para Google Colab
├── src/
│   ├── data_prep.py                         # ETL, mapeamento de cursos e atributos sem leakage
│   └── train_pipeline.py                    # Treinamento, 5-fold CV, K-Means e figuras
├── tests/
│   └── test_pipeline.py                     # Testes automatizados (pytest)
├── requirements.txt
└── README.md
```

---

## 6. Como Executar Localmente

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. (Opcional) Reexecutar o pipeline completo de ETL, treino e figuras
python -m src.train_pipeline

# 3. Executar a suíte de testes automatizados
pytest -v

# 4. Iniciar a aplicação Streamlit
streamlit run app/streamlit_app.py
```
