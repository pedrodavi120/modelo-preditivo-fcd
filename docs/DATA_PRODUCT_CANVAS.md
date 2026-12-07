# Data Product Canvas — Predição de Evasão no Ensino Superior (UCI ID 697)

> Baseado no framework **Data Product Canvas** de Leandro Carvalho ([artigo original](https://medium.com/@leandroscarvalho/data-product-canvas-cd91f24776b1)).

| Identificação Acadêmica | |
| --- | --- |
| **Instituição** | Universidade Federal do Rio Grande do Norte (UFRN) |
| **Curso** | TADS — Tecnólogo em Análise e Desenvolvimento de Sistemas (EAJ) |
| **Disciplina** | Fundamentos e Técnicas em Ciência de Dados (FCD) |
| **Professor** | Josenalde Barbosa de Oliveira |
| **Integrantes** | Pedro Davi, Natanael Lucas e Cleiton Mizael |

---

## 1. Visão do Produto (Product Vision)

### 1.1 Comece pelo Problema (Problem)
A evasão no ensino superior gera alto custo financeiro, desperdiça vagas públicas e impacta diretamente a trajetória dos estudantes. Quando a instituição percebe o abandono, o vínculo já foi perdido. A dor real é: **como identificar precocemente alunos com alto risco de evasão a partir do perfil de ingresso, situação financeira e desempenho acadêmico dos dois primeiros semestres?**

### 1.2 Solução (Solution)
Pipeline completo de Ciência de Dados ponta a ponta em Python (`scikit-learn`), comparando **5 algoritmos de Classificação Supervisionada** (`Random Forest`, `Regressão Logística`, `SVM`, `MLP` e `KNN`) com validação cruzada estratificada (5-fold), complementado por **Segmentação K-Means (`k=4`)** e entregue via **Google Colab** + **aplicativo interativo Streamlit (100% em PT-BR)** consumindo o modelo serializado (`.joblib`).

### 1.3 Dados (Data)
- **Fonte:** Base pública oficial **UCI Machine Learning Repository — ID 697** (*Predict Students' Dropout and Academic Success*), contendo **4.424 registros reais** de estudantes de **17 cursos de graduação**.
- **Curadoria (Zero Leakage):** Filtragem exclusiva dos **3.630 alunos com desfecho concluído** (`1.421` Evasões = `39,15%` e `2.209` Conclusões = `60,85%`), removendo os `794` registros ainda cursando (`Enrolled`), e criação de `taxa_aprovacao_1s`, `taxa_aprovacao_2s` e `evolucao_nota`.

### 1.4 Hipóteses (Hypotheses)
- **H1:** As taxas de aprovação no 1º e 2º semestres são os preditores mais decisivos para discriminar risco de evasão.
- **H2:** A regularidade financeira (`mensalidade_em_dia`) e o apoio via bolsa (`bolsista`) reduzem significativamente o risco de abandono.
- **H3:** Estudantes mais velhos no ingresso apresentam perfis distintos de evasão (identificáveis via **K-Means**) em comparação aos ingressantes recém-saídos do ensino médio.

---

## 2. Visão da Estratégia (Strategy Vision)

### 2.1 Atores (Actors / Stakeholders)
- **Usuários finais:** Coordenações de curso (ex.: TADS/EAJ), pró-reitorias de assistência estudantil, orientadores acadêmicos e docentes.
- **Equipe do projeto:** Pedro Davi (Canvas, Arquitetura, Streamlit), Natanael Lucas (ETL, Mapeamento de Cursos, EDA, K-Means), Cleiton Mizael (Modelagem Preditiva, Avaliação, Slides).

### 2.2 Ações (Actions)
1. Triagem semestral de estudantes em risco logo após o fechamento do 1º e 2º semestres.
2. Direcionamento preventivo para monitoria, tutoria, apoio psicopedagógico ou auxílio estudantil.
3. Simulação de cenários ("e se?") no aplicativo Streamlit para apoiar decisões de coordenação.

### 2.3 KPIs e Métricas de Sucesso (KPIs)
- **Métricas Quantitativas do Modelo:** ROC-AUC (`>= 0,90`), F1-Score, Acurácia, Precisão e Recall (com atenção especial ao *Recall* da classe Evasão para evitar falsos negativos).
- **Indicadores Qualitativos (exigidos na disciplina):**
  1. **Zero Data Leakage:** remoção de estudantes sem desfecho (`Enrolled`) e isolamento estrito da coluna `Target`.
  2. **Interpretabilidade:** explicação dos fatores críticos via *Permutation Importance*.
  3. **Reprodutibilidade:** semente fixa (`random_state=42`), pipeline único `ColumnTransformer + Estimador` e notebook executável no Google Colab.
  4. **Usabilidade:** interface Streamlit clara, 100% em português e pronta para uso por não-programadores.

---

## 3. Visão de Negócios (Business Vision)

### 3.1 Valores (Values)
- **Atuação preventiva:** transforma a gestão acadêmica de reativa (pós-evasão) para preditiva (antes da perda definitiva do vínculo).
- **Foco de recursos:** prioriza bolsas, tutorias e acompanhamento nos grupos de maior vulnerabilidade acadêmica e financeira.

### 3.2 Riscos (Risks)
- **Generalização institucional:** a base UCI foi coletada no ensino superior europeu (escala de notas `0–20` e `0–200`), exigindo recalibração antes de aplicação direta sobre o histórico do SIGAA/UFRN.
- **Viés de rotulagem ou estigmatização:** o score de risco deve orientar **ações de apoio**, nunca decisões punitivas ou excludentes contra o aluno.

### 3.3 Performance e Impactos (Performance & Impacts)
- **Impacto Social e Acadêmico:** redução potencial de evasão e melhor aproveitamento das vagas no ensino superior público.
- **Impacto na Disciplina:** entrega ponta a ponta alinhada aos seminários de FCD (Canvas -> ETL -> K-Means -> 5 Modelos -> Colab -> Streamlit).
