# Guia da Apresentação & Roteiro do Seminário (15 Minutos)

| Identificação Acadêmica | |
| --- | --- |
| **Instituição** | Universidade Federal do Rio Grande do Norte (UFRN) |
| **Curso** | TADS — Tecnólogo em Análise e Desenvolvimento de Sistemas (EAJ) |
| **Disciplina** | Fundamentos e Técnicas em Ciência de Dados (FCD) |
| **Professor** | Josenalde Barbosa de Oliveira |
| **Integrantes** | Pedro Davi, Natanael Lucas e Cleiton Mizael |
| **Horário de Início** | 07h50 (Duração máxima total: **15 minutos**) |

---

## 1. Cronograma Rigoroso (15 Minutos Máximos)

| Bloco | Tempo Alocado | Responsável | Slides / Conteúdo |
| --- | --- | --- | --- |
| **Bloco 1 — Problema e Canvas** | **3 min 30 s** | **Pedro Davi** | Slides 1, 2 e 3: Abertura, caracterização do problema (classificação binária + K-Means), zero leakage e os 10 blocos do Data Product Canvas. |
| **Bloco 2 — Dados, ETL e K-Means** | **3 min 30 s** | **Natanael Lucas** | Slides 4 e 5: Base oficial UCI 697 (4.424 alunos -> 3.630 concluídos), mapeamento dos 17 cursos, taxas de aprovação e 4 perfis do K-Means. |
| **Bloco 3 — Modelagem e Qualidade** | **3 min 30 s** | **Cleiton Mizael** | Slides 6, 7 e 8: Comparação dos 5 algoritmos (5-fold CV), vitória do Random Forest (ROC-AUC 0,9714 e Acurácia 93,1% no teste), Matriz de Confusão, Permutation Importance e Indicadores Qualitativos. |
| **Bloco 4 — Vídeo Curto + Fechamento** | **3 min 00 s** | **Cleiton / Pedro** | Slide 9 (vídeo gravado de ~2 min do Streamlit e Colab) + Slide 10 (divisão da equipe, limitações e conclusão). |
| **Margem para Perguntas e Transições** | **1 min 30 s** | **Todos** | Respostas rápidas às arguições do professor e da turma. |

---

## 2. Roteiro Detalhado das Falas

### Pedro Davi (00:00 – 03:30)
- **Slide 1 (Capa):** Apresentar o grupo (Pedro Davi, Natanael Lucas e Cleiton Mizael), a disciplina e o tema: *Predição de Evasão no Ensino Superior com Machine Learning*.
- **Slide 2 (Problema):** Explicar que o problema principal é **Classificação Binária Supervisionada** (`evasao`: `1 = Evasão`, `0 = Conclusão`), complementada por **K-Means (`k=4`)**. Destacar que o tema dialoga diretamente com a realidade acadêmica da UFRN/TADS e garante *Zero Data Leakage* ao remover estudantes ainda matriculados (`Enrolled`).
- **Slide 3 (Canvas):** Percorrer as 3 dimensões do **Data Product Canvas** de Leandro Carvalho (Visão do Produto, Estratégia e Negócios), frisando o objetivo de apoiar coordenações com intervenções preventivas.

### Natanael Lucas (03:30 – 07:00)
- **Slide 4 (Fontes e ETL):** Explicar a origem oficial (**UCI ML Repository ID 697**, `4.424` alunos reais), a filtragem para `3.630` registros com desfecho (`39,15%` evasão), o mapeamento dos `17` cursos para português e a criação de `taxa_aprovacao_1s`, `taxa_aprovacao_2s` e `evolucao_nota`.
- **Slide 5 (K-Means):** Mostrar os 4 perfis encontrados sem usar o rótulo: destaque para o **Cluster 2** (`90,55%` de evasão com `0%` de aprovação no 2º semestre) e o **Cluster 1** (estudantes mais velhos, idade mediana `38` anos, com `44,12%` de evasão mesmo aprovando `83,3%` das matérias).

### Cleiton Mizael (07:00 – 10:30)
- **Slide 6 (Modelagem):** Explicar o `Pipeline` único com `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`), validação cruzada 5-fold estratificada e comparação dos 5 algoritmos da disciplina (`Random Forest`, `Regressão Logística`, `SVM`, `MLP` e `KNN`).
- **Slide 7 (Avaliação no Teste):** Mostrar o resultado no conjunto de teste inédito (`726` estudantes): **Random Forest** alcançou **CV ROC-AUC 0,9532**, **Teste ROC-AUC 0,9714** e **Acurácia 93,11%** (`421` conclusões corretas e `255` evasões detectadas, com apenas `29` falsos negativos).
- **Slide 8 (Interpretabilidade & Qualidade):** Mostrar pelo *Permutation Importance* que `Taxa de Aprovação (2º Sem.)`, `Disciplinas Aprovadas (2º Sem.)`, `Mensalidade em Dia`, `Taxa de Aprovação (1º Sem.)` e `Curso` lideram a decisão — fechando com os 4 indicadores qualitativos (Zero Leakage, Explicabilidade, Reprodutibilidade e Usabilidade).

### Demonstração em Vídeo + Encerramento (10:30 – 13:30)
- **Slide 9 (Vídeo Curto):** Conforme orientação expressa do professor (*"Evitem demonstrações ao vivo... o ideal é exibir vídeo curto focado na funcionalidade"*), reproduzir o vídeo de ~2 minutos gravado previamente pelo grupo.
- **Slide 10 (Conclusão):** Reforçar a divisão de tarefas, limitações (dados europeus com escala 0–20/0–200; necessidade de recalibração para o SIGAA/UFRN; uso ético apenas para apoio pedagógico) e abrir para perguntas.

---

## 3. Roteiro para Gravação do Vídeo Curto (~2 minutos)

1. **0:00 – 0:25 (Google Colab):** Mostrar `notebooks/modelo_preditivo_evasao_ufrn.ipynb` no Colab com a tabela comparativa dos 5 modelos e a célula de inferência em produção.
2. **0:25 – 1:05 (Streamlit — Auditoria com Estudantes Reais):** Na aba **Simulador de Risco**, selecionar um estudante real que evadiu (ex.: índice `0` ou `2`) e um que concluiu, comparando a previsão com o gabarito real.
3. **1:05 – 1:35 (Streamlit — Simulação "E se?"):** Alternar para **Simulação personalizada**, reduzir as aprovações do 2º semestre e desmarcar mensalidade em dia para mostrar o aumento imediato da probabilidade de evasão em tempo real.
4. **1:35 – 2:00 (Streamlit — Abas Analíticas):** Navegar rapidamente pela aba **Avaliação dos Modelos** (Curva ROC + Matriz de Confusão) e pela aba **Exploração & K-Means** (gráfico interativo por curso e clusters).

---

## 4. Orientações de Montagem dos Slides (Cleiton Mizael) & Checklist

**Cleiton Mizael** monta os 10 slides seguindo os blocos acima e inserindo diretamente os 6 gráficos gerados em `models/figures/`:
- **Slide 4:** `models/figures/01_distribuicao_alvo_e_aprovacao.png`
- **Slide 5:** `models/figures/06_clusters_kmeans.png`
- **Slide 6:** `models/figures/02_comparacao_modelos_cv.png`
- **Slide 7:** `models/figures/03_curva_roc_modelos.png` e `models/figures/04_matriz_confusao_melhor_modelo.png`
- **Slide 8:** `models/figures/05_importancia_atributos.png`

### Checklist (07h40, antes do início às 07h50)
- [ ] Conferir link público do repositório no GitHub e link "Open in Colab" funcionando sem login extra.
- [ ] Exportar a apresentação final para PDF como backup offline.
- [ ] Deixar o vídeo MP4 salvo localmente na pasta do notebook da apresentação (sem depender de internet da sala).
- [ ] Testar o cronômetro em ensaio completo: meta <= 13m30s para sobrar margem de perguntas dentro dos 15 min.
