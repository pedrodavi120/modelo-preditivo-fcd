"""Aplicação Streamlit (100% PT-BR) para o Modelo Preditivo de Evasão Acadêmica (UCI 697).

Responsável principal: Pedro Davi, integrando ETL/K-Means (Natanael Lucas)
e Modelagem Preditiva/Avaliação (Cleiton Mizael).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_prep import FEATURE_COLUMNS, compute_derived_features

MODEL_PATH = ROOT_DIR / "models" / "modelo_preditivo_pipeline.joblib"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"
CLEAN_DATA_PATH = ROOT_DIR / "data" / "processed" / "evasao_ensino_superior_clean.csv"
FIGURES_DIR = ROOT_DIR / "models" / "figures"

st.set_page_config(
    page_title="Predição de Evasão no Ensino Superior | FCD - UFRN/TADS",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main {background-color: #F8FAFC;}
        .ufrn-banner {
            background: linear-gradient(135deg, #0B2545 0%, #1D4ED8 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.8rem;
            border-radius: 12px;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 14px rgba(11, 37, 69, 0.14);
        }
        .ufrn-banner h1 {margin: 0 0 0.35rem 0; font-size: 1.65rem; font-weight: 700; color: #FFFFFF;}
        .ufrn-banner p {margin: 0; font-size: 0.94rem; color: #E2E8F0;}
        .canvas-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1D4ED8;
            border-radius: 10px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.9rem;
            min-height: 145px;
        }
        .canvas-card h4 {margin: 0 0 0.45rem 0; color: #0B2545; font-size: 0.98rem;}
        .canvas-card p {font-size: 0.87rem; color: #334155; line-height: 1.45; margin: 0;}
        .pred-box-risk {
            background: #FEF2F2;
            border: 1px solid #EF4444;
            border-left: 6px solid #DC2626;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            color: #7F1D1D;
        }
        .pred-box-safe {
            background: #ECFDF5;
            border: 1px solid #10B981;
            border-left: 6px solid #059669;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            color: #064E3B;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_pt(value: float, decimals: int = 2) -> str:
    """Formata número decimal no padrão brasileiro (ponto de milhar, vírgula decimal)."""
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_pct(value: float, decimals: int = 1) -> str:
    """Formata porcentagem no padrão brasileiro."""
    return f"{fmt_pt(value, decimals)}%"


def fmt_int_pt(value: int | float) -> str:
    """Formata inteiro com separador de milhar brasileiro."""
    return f"{int(round(value)):,}".replace(",", ".")


@st.cache_resource
def load_model_and_metadata() -> tuple[Any, dict[str, Any]]:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Artefatos do modelo não encontrados. Execute `python -m src.train_pipeline`."
        )
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return pipeline, metadata


@st.cache_data
def load_clean_dataset() -> pd.DataFrame:
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            "Base processada não encontrada. Execute `python -m src.train_pipeline`."
        )
    return pd.read_csv(CLEAN_DATA_PATH, encoding="utf-8")


def render_header(metadata: dict[str, Any]) -> None:
    best_name = metadata["best_model_name"]
    bm = metadata["best_model_metrics"]
    st.markdown(
        f"""
        <div class="ufrn-banner">
            <h1>Predição de Evasão no Ensino Superior — Base UCI (ID 697)</h1>
            <p>
                UFRN • TADS (EAJ) • Fundamentos e Técnicas em Ciência de Dados • Prof. Josenalde Barbosa de Oliveira
                <br/>
                Equipe: Pedro Davi, Natanael Lucas e Cleiton Mizael &nbsp;|&nbsp;
                Modelo ativo: <strong>{best_name}</strong> (Teste ROC-AUC: {fmt_pt(bm['test_roc_auc'], 4)} | Acurácia: {fmt_pct(bm['test_accuracy'] * 100, 1)})
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(metadata: dict[str, Any], df_clean: pd.DataFrame) -> None:
    cs = metadata["clean_stats"]
    bm = metadata["best_model_metrics"]
    st.sidebar.header("Resumo do Pipeline")
    st.sidebar.markdown("**Base Oficial:** UCI ML Repository (ID 697)")
    st.sidebar.markdown(
        f"**Registros Analisados:** {fmt_int_pt(cs['clean_rows'])} de {fmt_int_pt(cs['raw_rows'])} "
        f"({fmt_int_pt(cs['enrolled_removed'])} em curso removidos)"
    )
    st.sidebar.markdown(f"**Taxa de Evasão na Base:** {fmt_pct(cs['dropout_rate_pct'], 1)}")
    st.sidebar.markdown(f"**Cursos Mapeados:** {fmt_int_pt(df_clean['curso'].nunique())}")

    st.sidebar.divider()
    st.sidebar.subheader("Modelo Campeão (Teste 20%)")
    st.sidebar.markdown(f"**Algoritmo:** {metadata['best_model_name']}")
    st.sidebar.metric("ROC-AUC (Teste)", fmt_pt(bm["test_roc_auc"], 4))
    st.sidebar.metric("F1-Score (Teste)", fmt_pt(bm["test_f1"], 4))
    st.sidebar.metric("Acurácia (Teste)", fmt_pct(bm["test_accuracy"] * 100, 1))

    st.sidebar.divider()
    st.sidebar.caption(
        "Política Zero Leakage: somente estudantes com desfecho definido (Conclusão vs. Evasão) "
        "e atributos anteriores à evasão final."
    )


def render_simulator_tab(
    pipeline: Any, metadata: dict[str, Any], df_clean: pd.DataFrame
) -> None:
    st.subheader("Simulador de Risco de Evasão Acadêmica")
    st.write(
        "Audite o modelo selecionando um registro real da base ou simule um perfil estudantil para avaliar o impacto no risco de evasão."
    )

    mode = st.radio(
        "Modo de entrada:",
        ["Carregar estudante real da base (UCI 697)", "Simulação personalizada"],
        horizontal=True,
    )

    medians = metadata["numeric_medians"]
    courses = metadata["courses"]
    selected_row: pd.Series | None = None

    if mode == "Carregar estudante real da base (UCI 697)":
        max_idx = len(df_clean) - 1
        student_idx = st.number_input(
            f"Índice do estudante na base curada (0 a {fmt_int_pt(max_idx)}):",
            min_value=0,
            max_value=max_idx,
            value=2,
            step=1,
        )
        selected_row = df_clean.iloc[int(student_idx)]
        def_course = str(selected_row["curso"])
        def_age = int(selected_row["idade_matricula"])
        def_adm = float(selected_row["nota_ingresso"])
        def_prev = float(selected_row["nota_ensino_medio"])
        def_day = bool(int(selected_row["turno_diurno"]) == 1)
        def_disp = bool(int(selected_row["deslocado"]) == 1)
        def_schol = bool(int(selected_row["bolsista"]) == 1)
        def_tuition = bool(int(selected_row["mensalidade_em_dia"]) == 1)
        def_debtor = bool(int(selected_row["devedor"]) == 1)
        def_enr1 = int(selected_row["disc_matriculadas_1s"])
        def_app1 = int(selected_row["disc_aprovadas_1s"])
        def_grd1 = float(selected_row["nota_media_1s"])
        def_enr2 = int(selected_row["disc_matriculadas_2s"])
        def_app2 = int(selected_row["disc_aprovadas_2s"])
        def_grd2 = float(selected_row["nota_media_2s"])
    else:
        def_course = "Engenharia Informática" if "Engenharia Informática" in courses else courses[0]
        def_age = int(round(medians["idade_matricula"]))
        def_adm = float(medians["nota_ingresso"])
        def_prev = float(medians["nota_ensino_medio"])
        def_day = True
        def_disp = True
        def_schol = False
        def_tuition = True
        def_debtor = False
        def_enr1 = int(round(medians["disc_matriculadas_1s"]))
        def_app1 = int(round(medians["disc_aprovadas_1s"]))
        def_grd1 = float(medians["nota_media_1s"])
        def_enr2 = int(round(medians["disc_matriculadas_2s"]))
        def_app2 = int(round(medians["disc_aprovadas_2s"]))
        def_grd2 = float(medians["nota_media_2s"])

    with st.form("dropout_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            curso = st.selectbox(
                "Curso de Graduação",
                courses,
                index=courses.index(def_course) if def_course in courses else 0,
            )
            idade_matricula = st.number_input("Idade na Matrícula", min_value=16, max_value=75, value=def_age, step=1)
            nota_ingresso = st.number_input("Nota de Ingresso (0 a 200)", min_value=0.0, max_value=200.0, value=def_adm, step=1.0)
            nota_ensino_medio = st.number_input("Nota no Ensino Médio (0 a 200)", min_value=0.0, max_value=200.0, value=def_prev, step=1.0)
            turno_diurno = st.checkbox("Turno Diurno (desmarque para Noturno)", value=def_day)
        with col2:
            disc_matriculadas_1s = st.number_input("Disciplinas Matriculadas (1º Sem.)", min_value=0, max_value=26, value=def_enr1, step=1)
            disc_aprovadas_1s = st.number_input("Disciplinas Aprovadas (1º Sem.)", min_value=0, max_value=26, value=def_app1, step=1)
            nota_media_1s = st.number_input("Nota Média 1º Semestre (0 a 20)", min_value=0.0, max_value=20.0, value=def_grd1, step=0.2)
            bolsista = st.checkbox("Possui Bolsa de Estudos", value=def_schol)
            deslocado = st.checkbox("Estudante Deslocado de Outra Cidade", value=def_disp)
        with col3:
            disc_matriculadas_2s = st.number_input("Disciplinas Matriculadas (2º Sem.)", min_value=0, max_value=26, value=def_enr2, step=1)
            disc_aprovadas_2s = st.number_input("Disciplinas Aprovadas (2º Sem.)", min_value=0, max_value=26, value=def_app2, step=1)
            nota_media_2s = st.number_input("Nota Média 2º Semestre (0 a 20)", min_value=0.0, max_value=20.0, value=def_grd2, step=0.2)
            mensalidade_em_dia = st.checkbox("Situação Financeira / Matrícula em Dia", value=def_tuition)
            devedor = st.checkbox("Possui Pendências Financeiras", value=def_debtor)

        submitted = st.form_submit_button("Avaliar Risco de Evasão", type="primary")

    if submitted or selected_row is not None:
        input_df = pd.DataFrame(
            [
                {
                    "curso": curso,
                    "idade_matricula": float(idade_matricula),
                    "nota_ingresso": float(nota_ingresso),
                    "nota_ensino_medio": float(nota_ensino_medio),
                    "turno_diurno": int(turno_diurno),
                    "deslocado": int(deslocado),
                    "bolsista": int(bolsista),
                    "mensalidade_em_dia": int(mensalidade_em_dia),
                    "devedor": int(devedor),
                    "disc_matriculadas_1s": float(disc_matriculadas_1s),
                    "disc_aprovadas_1s": float(min(disc_aprovadas_1s, disc_matriculadas_1s)),
                    "nota_media_1s": float(nota_media_1s),
                    "disc_matriculadas_2s": float(disc_matriculadas_2s),
                    "disc_aprovadas_2s": float(min(disc_aprovadas_2s, disc_matriculadas_2s)),
                    "nota_media_2s": float(nota_media_2s),
                }
            ]
        )
        input_df = compute_derived_features(input_df)
        X_input = input_df[FEATURE_COLUMNS]

        pred_class = int(pipeline.predict(X_input)[0])
        pred_prob = float(pipeline.predict_proba(X_input)[0][1])

        res_c1, res_c2 = st.columns([1.4, 1])
        with res_c1:
            if pred_class == 1:
                st.markdown(
                    f"""
                    <div class="pred-box-risk">
                        <strong>Alerta: ALTO RISCO DE EVASÃO</strong><br/>
                        Probabilidade estimada de evasão: <strong>{fmt_pct(pred_prob * 100, 1)}</strong>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="pred-box-safe">
                        <strong>Baixo Risco: PROVÁVEL CONCLUSÃO</strong><br/>
                        Probabilidade estimada de evasão: <strong>{fmt_pct(pred_prob * 100, 1)}</strong>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.progress(min(max(pred_prob, 0.0), 1.0))

        with res_c2:
            if selected_row is not None:
                real_label = "Evadiu (1)" if int(selected_row["evasao"]) == 1 else "Concluiu (0)"
                st.info(
                    f"**Gabarito Real na Base (Estudante #{int(student_idx)}):**\n\n"
                    f"- Desfecho real: **{real_label}**\n"
                    f"- Curso: **{selected_row['curso']}**"
                )

        st.markdown("#### Indicadores Acadêmicos Calculados em Tempo Real")
        row_calc = input_df.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Taxa de Aprovação (1º Sem.)", fmt_pct(row_calc["taxa_aprovacao_1s"] * 100, 1))
        m2.metric("Taxa de Aprovação (2º Sem.)", fmt_pct(row_calc["taxa_aprovacao_2s"] * 100, 1))
        m3.metric("Evolução de Nota (2º - 1º Sem.)", fmt_pt(row_calc["evolucao_nota"], 2))


def render_evaluation_tab(metadata: dict[str, Any]) -> None:
    st.subheader("Comparação de Algoritmos (5-Fold CV Estratificada e Conjunto de Teste 20%)")
    df_comp = pd.DataFrame(metadata["model_comparison"])
    df_fmt = pd.DataFrame(
        {
            "Algoritmo": df_comp["model"],
            "CV ROC-AUC": df_comp["cv_roc_auc_mean"].apply(lambda v: fmt_pt(v, 4)),
            "CV Desvio": df_comp["cv_roc_auc_std"].apply(lambda v: fmt_pt(v, 4)),
            "CV F1-Score": df_comp["cv_f1_mean"].apply(lambda v: fmt_pt(v, 4)),
            "CV Acurácia": df_comp["cv_accuracy_mean"].apply(lambda v: fmt_pct(v * 100, 2)),
            "Teste ROC-AUC": df_comp["test_roc_auc"].apply(lambda v: fmt_pt(v, 4)),
            "Teste F1-Score": df_comp["test_f1"].apply(lambda v: fmt_pt(v, 4)),
            "Teste Acurácia": df_comp["test_accuracy"].apply(lambda v: fmt_pct(v * 100, 2)),
            "Teste Precisão": df_comp["test_precision"].apply(lambda v: fmt_pct(v * 100, 2)),
            "Teste Recall": df_comp["test_recall"].apply(lambda v: fmt_pct(v * 100, 2)),
        }
    )
    st.dataframe(df_fmt, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        p_roc = FIGURES_DIR / "03_curva_roc_modelos.png"
        if p_roc.exists():
            st.image(str(p_roc), caption="Curvas ROC comparativas no conjunto de teste (20%).", use_container_width=True)
    with c2:
        p_cm = FIGURES_DIR / "04_matriz_confusao_melhor_modelo.png"
        if p_cm.exists():
            st.image(str(p_cm), caption=f"Matriz de Confusão — {metadata['best_model_name']}.", use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        p_cv = FIGURES_DIR / "02_comparacao_modelos_cv.png"
        if p_cv.exists():
            st.image(str(p_cv), caption="Desempenho médio na validação cruzada 5-fold.", use_container_width=True)
    with c4:
        p_imp = FIGURES_DIR / "05_importancia_atributos.png"
        if p_imp.exists():
            st.image(str(p_imp), caption="Permutation Importance no conjunto de teste.", use_container_width=True)


def render_exploration_tab(metadata: dict[str, Any], df_clean: pd.DataFrame) -> None:
    st.subheader("Análise Exploratória e Segmentação Não-Supervisionada (K-Means)")

    selected_courses = st.multiselect(
        "Filtrar cursos de graduação:",
        options=sorted(df_clean["curso"].unique()),
        default=[],
    )
    df_view = df_clean[df_clean["curso"].isin(selected_courses)] if selected_courses else df_clean

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Estudantes no Recorte", fmt_int_pt(len(df_view)))
    k2.metric("Idade Mediana", f"{fmt_int_pt(df_view['idade_matricula'].median())} anos")
    k3.metric("Nota Mediana (2º Sem.)", fmt_pt(df_view["nota_media_2s"].median(), 2))
    k4.metric("Taxa de Evasão", fmt_pct(df_view["evasao"].mean() * 100, 1))

    col_a, col_b = st.columns(2)
    with col_a:
        course_rates = (
            df_view.groupby("curso", as_index=False)
            .agg(
                taxa_evasao_pct=("evasao", lambda s: round(s.mean() * 100, 1)),
                estudantes=("evasao", "count"),
            )
            .sort_values("taxa_evasao_pct", ascending=True)
        )
        fig_course = px.bar(
            course_rates,
            x="taxa_evasao_pct",
            y="curso",
            orientation="h",
            hover_data=["estudantes"],
            title="Taxa de Evasão (%) por Curso",
            labels={"taxa_evasao_pct": "Taxa de Evasão (%)", "curso": "Curso"},
            color="taxa_evasao_pct",
            color_continuous_scale="Reds",
        )
        fig_course.update_layout(height=480, showlegend=False)
        st.plotly_chart(fig_course, use_container_width=True)

    with col_b:
        df_plot = df_view.copy()
        df_plot["grupo"] = "Cluster " + df_plot["cluster_kmeans"].astype(str)
        fig_km = px.scatter(
            df_plot,
            x="nota_media_1s",
            y="nota_media_2s",
            color="grupo",
            hover_data=["curso", "idade_matricula", "evasao"],
            title="Segmentação K-Means: Nota Média 1º Sem. vs. 2º Sem.",
            labels={
                "nota_media_1s": "Nota Média 1º Semestre (0 a 20)",
                "nota_media_2s": "Nota Média 2º Semestre (0 a 20)",
                "grupo": "Grupo K-Means",
            },
            opacity=0.65,
        )
        fig_km.update_layout(height=480)
        st.plotly_chart(fig_km, use_container_width=True)

    st.markdown("#### Perfil Mediano dos 4 Clusters (K-Means)")
    df_km = pd.DataFrame(metadata["kmeans_summary"])
    df_km_fmt = pd.DataFrame(
        {
            "Cluster": df_km["cluster_id"].apply(lambda c: f"Cluster {c}"),
            "Estudantes": df_km["estudantes"].apply(fmt_int_pt),
            "Idade Mediana": df_km["idade_mediana"].apply(lambda v: f"{v} anos"),
            "Nota Ingresso (Med.)": df_km["nota_ingresso_mediana"].apply(lambda v: fmt_pt(v, 1)),
            "Aprovação 2º Sem. (Med.)": df_km["taxa_aprovacao_2s_mediana_pct"].apply(lambda v: fmt_pct(v, 1)),
            "Nota 2º Sem. (Med.)": df_km["nota_media_2s_mediana"].apply(lambda v: fmt_pt(v, 2)),
            "Taxa de Evasão": df_km["taxa_evasao_pct"].apply(lambda v: fmt_pct(v, 2)),
        }
    )
    st.dataframe(df_km_fmt, use_container_width=True, hide_index=True)


def render_canvas_tab() -> None:
    st.subheader("Data Product Canvas — Framework de Leandro Carvalho")

    st.markdown("### 1. Visão do Produto")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.markdown(
            '<div class="canvas-card"><h4>1. Comece pelo Problema</h4><p>A evasão universitária gera alto custo acadêmico e social. Como identificar estudantes em risco logo após os primeiros semestres para agir antes do abandono definitivo?</p></div>',
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            '<div class="canvas-card"><h4>2. Solução Proposta</h4><p>Pipeline de Classificação Binária comparando 5 algoritmos (Logística, KNN, SVM, MLP, Random Forest) + K-Means exploratório + App Streamlit.</p></div>',
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            '<div class="canvas-card"><h4>3. Dados</h4><p>Base oficial UCI (ID 697) com 4.424 estudantes em 17 cursos; 3.630 registros com desfecho definido após ETL e zero leakage.</p></div>',
            unsafe_allow_html=True,
        )
    with p4:
        st.markdown(
            '<div class="canvas-card"><h4>4. Hipóteses</h4><p>Taxas de aprovação nos 2 primeiros semestres, regularidade financeira e curso são os principais preditores de permanência.</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### 2. Visão da Estratégia")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            '<div class="canvas-card"><h4>5. Atores</h4><p>Coordenações de curso (ex.: TADS/EAJ), pró-reitorias de assistência estudantil, orientadores acadêmicos e discentes.</p></div>',
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            '<div class="canvas-card"><h4>6. Ações</h4><p>Triagem semestral de risco, encaminhamento preventivo para monitoria/bolsas e simulações de cenário no aplicativo Streamlit.</p></div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            '<div class="canvas-card"><h4>7. KPIs & Indicadores Qualitativos</h4><p>Quantitativos: ROC-AUC e F1 (5-fold CV). Qualitativos: Zero Leakage, Explicabilidade, Reprodutibilidade e Usabilidade.</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### 3. Visão de Negócios")
    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown(
            '<div class="canvas-card"><h4>8. Valores Gerados</h4><p>Antecipação de intervenções pedagógicas e redução da perda de vagas públicas em cursos superiores.</p></div>',
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            '<div class="canvas-card"><h4>9. Riscos & Limitações</h4><p>Base originada no ensino superior europeu (escala de notas 0–20 e 0–200) e necessidade de recalibração com dados locais do SIGAA/UFRN.</p></div>',
            unsafe_allow_html=True,
        )
    with b3:
        st.markdown(
            '<div class="canvas-card"><h4>10. Performance & Impactos</h4><p>Sistema preditivo de alta precisão pronto para apoiar decisões de retenção estudantil baseadas em evidências.</p></div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("Divisão de Contribuições da Equipe (UFRN / TADS)")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Integrante": "Pedro Davi",
                    "Papel Principal": "Arquitetura, Canvas & Aplicação Streamlit",
                    "Entregas Realizadas": "Definição do problema, Data Product Canvas, arquitetura do repositório, app Streamlit 100% em PT-BR e validação ponta a ponta.",
                },
                {
                    "Integrante": "Natanael Lucas",
                    "Papel Principal": "Engenharia de Dados (ETL), EDA & K-Means",
                    "Entregas Realizadas": "Extração da base UCI (ID 697), mapeamento dos 17 cursos, atributos sem leakage (src/data_prep.py), EDA e clusterização K-Means.",
                },
                {
                    "Integrante": "Cleiton Mizael",
                    "Papel Principal": "Modelagem Preditiva, Avaliação & Slides",
                    "Entregas Realizadas": "Treinamento e comparação dos 5 classificadores (5-fold CV), Permutation Importance, serialização (.joblib), roteiro de 15 min e slides.",
                },
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    try:
        pipeline, metadata = load_model_and_metadata()
        df_clean = load_clean_dataset()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    render_header(metadata)
    render_sidebar(metadata, df_clean)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Simulador de Risco",
            "Avaliação dos Modelos",
            "Exploração & K-Means",
            "Data Product Canvas & Equipe",
        ]
    )

    with tab1:
        render_simulator_tab(pipeline, metadata, df_clean)
    with tab2:
        render_evaluation_tab(metadata)
    with tab3:
        render_exploration_tab(metadata, df_clean)
    with tab4:
        render_canvas_tab()


if __name__ == "__main__":
    main()
