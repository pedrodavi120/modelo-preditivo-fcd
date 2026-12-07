"""Pipeline completo de treinamento, validação cruzada, K-Means e figuras (UCI 697).

Responsáveis na equipe:
- Cleiton Mizael: Modelagem comparativa, validação cruzada e serialização.
- Natanael Lucas: Segmentação K-Means e análise exploratória.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from src.data_prep import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    load_and_clean_dropout_data,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

PALETTE_PRIMARY = "#0B2545"
PALETTE_ACCENT = "#1D4ED8"
PALETTE_TEAL = "#0EA5E9"
PALETTE_GREEN = "#10B981"
PALETTE_AMBER = "#F59E0B"
PALETTE_RED = "#EF4444"
MODEL_COLORS = [
    PALETTE_ACCENT,
    PALETTE_GREEN,
    PALETTE_TEAL,
    PALETTE_AMBER,
    PALETTE_RED,
]

FEATURE_LABELS_PT: dict[str, str] = {
    "idade_matricula": "Idade na Matrícula",
    "nota_ingresso": "Nota de Ingresso",
    "nota_ensino_medio": "Nota no Ensino Médio",
    "turno_diurno": "Turno Diurno",
    "deslocado": "Estudante Deslocado",
    "bolsista": "Bolsista",
    "mensalidade_em_dia": "Mensalidade em Dia",
    "devedor": "Possui Débitos",
    "disc_matriculadas_1s": "Disciplinas Matriculadas (1º Sem.)",
    "disc_aprovadas_1s": "Disciplinas Aprovadas (1º Sem.)",
    "nota_media_1s": "Nota Média (1º Sem.)",
    "disc_matriculadas_2s": "Disciplinas Matriculadas (2º Sem.)",
    "disc_aprovadas_2s": "Disciplinas Aprovadas (2º Sem.)",
    "nota_media_2s": "Nota Média (2º Sem.)",
    "taxa_aprovacao_1s": "Taxa de Aprovação (1º Sem.)",
    "taxa_aprovacao_2s": "Taxa de Aprovação (2º Sem.)",
    "evolucao_nota": "Evolução da Nota (2º - 1º Sem.)",
    "curso": "Curso de Graduação",
}


def build_preprocessor() -> ColumnTransformer:
    """Pré-processador padrão com imputação, padronização e OneHotEncoder."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def get_candidate_models(random_state: int = 42) -> dict[str, Any]:
    """Cinco algoritmos supervisionados alinhados à disciplina."""
    return {
        "Regressão Logística": LogisticRegression(max_iter=1000, random_state=random_state),
        "KNN": KNeighborsClassifier(n_neighbors=11, weights="distance"),
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, probability=True, random_state=random_state),
        "MLP (Rede Neural)": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=500,
            early_stopping=True,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=3,
            random_state=random_state,
        ),
    }


def _evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Pipeline], dict[str, dict[str, Any]]]:
    """Executa 5-fold CV estratificada e avaliação no conjunto de teste (20%)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    roc_data: dict[str, dict[str, Any]] = {}

    for model_name, estimator in get_candidate_models(random_state).items():
        pipe = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("classifier", estimator)]
        )
        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        test_roc_auc = float(roc_auc_score(y_test, y_proba))

        row = {
            "model": model_name,
            "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "cv_roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            "cv_f1_std": round(float(np.std(cv_scores["test_f1"])), 4),
            "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "cv_precision_mean": round(float(np.mean(cv_scores["test_precision"])), 4),
            "cv_recall_mean": round(float(np.mean(cv_scores["test_recall"])), 4),
            "test_roc_auc": round(test_roc_auc, 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred)), 4),
        }
        results.append(row)
        fitted_pipelines[model_name] = pipe
        roc_data[model_name] = {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
            "auc": round(test_roc_auc, 4),
        }

    results.sort(key=lambda r: (r["cv_roc_auc_mean"], r["cv_f1_mean"]), reverse=True)
    return results, fitted_pipelines, roc_data


def _run_kmeans_segmentation(
    df_clean: pd.DataFrame, n_clusters: int = 4, random_state: int = 42
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Segmenta perfis estudantis com K-Means (k=4) sem usar o alvo."""
    cluster_features = [
        "idade_matricula",
        "nota_ingresso",
        "taxa_aprovacao_1s",
        "nota_media_1s",
        "taxa_aprovacao_2s",
        "nota_media_2s",
    ]
    X_cluster = StandardScaler().fit_transform(
        SimpleImputer(strategy="median").fit_transform(df_clean[cluster_features])
    )
    labels = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state).fit_predict(
        X_cluster
    )

    df_out = df_clean.copy()
    df_out["cluster_kmeans"] = labels

    summary: list[dict[str, Any]] = []
    for cid in sorted(df_out["cluster_kmeans"].unique()):
        sub = df_out[df_out["cluster_kmeans"] == cid]
        summary.append(
            {
                "cluster_id": int(cid),
                "estudantes": int(len(sub)),
                "idade_mediana": int(round(float(sub["idade_matricula"].median()))),
                "nota_ingresso_mediana": round(float(sub["nota_ingresso"].median()), 1),
                "taxa_aprovacao_2s_mediana_pct": round(
                    float(sub["taxa_aprovacao_2s"].median() * 100.0), 1
                ),
                "nota_media_2s_mediana": round(float(sub["nota_media_2s"].median()), 2),
                "taxa_evasao_pct": round(float(sub[TARGET_COLUMN].mean() * 100.0), 2),
            }
        )
    return df_out, summary


def _generate_figures(
    df_clean: pd.DataFrame,
    results: list[dict[str, Any]],
    roc_data: dict[str, dict[str, Any]],
    cm: np.ndarray,
    best_model_name: str,
    importances: list[dict[str, Any]],
    figures_dir: Path,
) -> list[str]:
    """Gera e salva os 6 gráficos analíticos em PNG."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[str] = []

    # 1. Distribuição do alvo e taxa de aprovação por desfecho
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    counts = df_clean[TARGET_COLUMN].value_counts().sort_index()
    bars = axes[0].bar(
        ["Conclusão (0)", "Evasão (1)"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=[PALETTE_GREEN, PALETTE_RED],
        width=0.52,
    )
    for bar in bars:
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 45,
            f"{int(h)} ({h / len(df_clean) * 100:.1f}%)",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_title(f"Balanceamento do Alvo (n = {len(df_clean)})", fontweight="bold")
    axes[0].set_ylabel("Número de Estudantes")
    axes[0].set_ylim(0, max(counts.values) * 1.18)

    df_plot = df_clean.copy()
    df_plot["Desfecho"] = df_plot[TARGET_COLUMN].map({0: "Conclusão", 1: "Evasão"})
    sns.boxplot(
        data=df_plot,
        x="Desfecho",
        y="taxa_aprovacao_2s",
        hue="Desfecho",
        palette={"Conclusão": PALETTE_GREEN, "Evasão": PALETTE_RED},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Taxa de Aprovação no 2º Semestre por Desfecho", fontweight="bold")
    axes[1].set_ylabel("Proporção de Disciplinas Aprovadas (0 a 1)")
    plt.tight_layout()
    p1 = figures_dir / "01_distribuicao_alvo_e_aprovacao.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    generated_files.append(p1.name)

    # 2. Comparação dos modelos na CV 5-fold
    df_res = pd.DataFrame(results).sort_values("cv_roc_auc_mean", ascending=True)
    y_pos = np.arange(len(df_res))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    height = 0.26
    ax.barh(y_pos + height, df_res["cv_roc_auc_mean"], height, label="ROC-AUC (CV 5-fold)", color=PALETTE_ACCENT)
    ax.barh(y_pos, df_res["cv_f1_mean"], height, label="F1-Score (CV 5-fold)", color=PALETTE_GREEN)
    ax.barh(y_pos - height, df_res["cv_accuracy_mean"], height, label="Acurácia (CV 5-fold)", color=PALETTE_PRIMARY)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_res["model"], fontsize=10, fontweight="bold")
    ax.set_xlim(0.70, 0.98)
    ax.set_xlabel("Pontuação Média (5-Fold Estratificado)")
    ax.set_title("Comparação de Desempenho entre Algoritmos (Validação Cruzada)", fontweight="bold")
    ax.legend(loc="lower right")
    for idx, (_, row) in enumerate(df_res.iterrows()):
        ax.text(row["cv_roc_auc_mean"] + 0.004, idx + height, f"{row['cv_roc_auc_mean']:.3f}", va="center", fontsize=8.5)
        ax.text(row["cv_f1_mean"] + 0.004, idx, f"{row['cv_f1_mean']:.3f}", va="center", fontsize=8.5)
    plt.tight_layout()
    p2 = figures_dir / "02_comparacao_modelos_cv.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    generated_files.append(p2.name)

    # 3. Curvas ROC no conjunto de teste
    fig, ax = plt.subplots(figsize=(8, 6))
    for color, row in zip(MODEL_COLORS, results):
        mname = row["model"]
        rd = roc_data[mname]
        ax.plot(rd["fpr"], rd["tpr"], lw=2.2, color=color, label=f"{mname} (AUC = {rd['auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", lw=1.4, label="Aleatório (AUC = 0.500)")
    ax.set_title("Curvas ROC no Conjunto de Teste (20%)", fontweight="bold")
    ax.set_xlabel("Taxa de Falsos Positivos (FPR)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (TPR)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    p3 = figures_dir / "03_curva_roc_modelos.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    generated_files.append(p3.name)

    # 4. Matriz de Confusão do modelo campeão
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Prev: Conclusão", "Prev: Evasão"],
        yticklabels=["Real: Conclusão", "Real: Evasão"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Matriz de Confusão — {best_model_name} (Teste)", fontweight="bold")
    ax.set_xlabel("Predição")
    ax.set_ylabel("Valor Real")
    plt.tight_layout()
    p4 = figures_dir / "04_matriz_confusao_melhor_modelo.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    generated_files.append(p4.name)

    # 5. Permutation Importance (top 10)
    top_imp = sorted(importances, key=lambda d: d["importance_mean"])[-10:]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(
        [d["feature_label"] for d in top_imp],
        [d["importance_mean"] for d in top_imp],
        xerr=[d["importance_std"] for d in top_imp],
        color=PALETTE_ACCENT,
        alpha=0.9,
    )
    ax.set_title(f"Importância por Permutação (Queda de ROC-AUC) — {best_model_name}", fontweight="bold")
    ax.set_xlabel("Impacto Médio no ROC-AUC (Teste)")
    plt.tight_layout()
    p5 = figures_dir / "05_importancia_atributos.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    generated_files.append(p5.name)

    # 6. Segmentação K-Means
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for cid, color in zip(sorted(df_clean["cluster_kmeans"].unique()), MODEL_COLORS):
        sub = df_clean[df_clean["cluster_kmeans"] == cid]
        ax.scatter(
            sub["nota_media_1s"],
            sub["nota_media_2s"],
            s=22,
            alpha=0.65,
            color=color,
            label=f"Cluster {cid} (n={len(sub)})",
        )
    ax.set_title("Segmentação K-Means (k=4) — Nota Média 1º vs. 2º Semestre", fontweight="bold")
    ax.set_xlabel("Nota Média 1º Semestre (Escala 0 a 20)")
    ax.set_ylabel("Nota Média 2º Semestre (Escala 0 a 20)")
    ax.legend()
    plt.tight_layout()
    p6 = figures_dir / "06_clusters_kmeans.png"
    fig.savefig(p6, dpi=160)
    plt.close(fig)
    generated_files.append(p6.name)

    return generated_files


def run_training_pipeline(
    project_root: str | Path = ".",
    random_state: int = 42,
) -> dict[str, Any]:
    """Executa ETL, treino comparativo, K-Means, gráficos e exportação."""
    root = Path(project_root)
    raw_csv = root / "data" / "raw" / "evasao_ensino_superior_uci.csv"
    processed_csv = root / "data" / "processed" / "evasao_ensino_superior_clean.csv"
    models_dir = root / "models"
    figures_dir = models_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)

    df_clean, clean_stats = load_and_clean_dropout_data(
        raw_csv, processed_csv_path=processed_csv
    )

    X = df_clean[FEATURE_COLUMNS].copy()
    y = df_clean[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )

    results, fitted_pipelines, roc_data = _evaluate_models(
        X_train, y_train, X_test, y_test, random_state=random_state
    )

    best_row = results[0]
    best_model_name = best_row["model"]
    best_pipeline = fitted_pipelines[best_model_name]

    y_test_pred = best_pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_test_pred)
    clf_report = classification_report(y_test, y_test_pred, output_dict=True)

    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=random_state,
    )
    importances = [
        {
            "feature": col,
            "feature_label": FEATURE_LABELS_PT.get(col, col),
            "importance_mean": round(float(perm.importances_mean[i]), 4),
            "importance_std": round(float(perm.importances_std[i]), 4),
        }
        for i, col in enumerate(FEATURE_COLUMNS)
    ]
    importances.sort(key=lambda d: d["importance_mean"], reverse=True)

    df_clustered, cluster_summary = _run_kmeans_segmentation(
        df_clean, n_clusters=4, random_state=random_state
    )
    df_clustered.to_csv(processed_csv, index=False, encoding="utf-8")

    generated_figures = _generate_figures(
        df_clustered,
        results,
        roc_data,
        cm,
        best_model_name,
        importances,
        figures_dir,
    )

    model_path = models_dir / "modelo_preditivo_pipeline.joblib"
    joblib.dump(best_pipeline, model_path)

    numeric_medians = {
        col: round(float(df_clean[col].median()), 4) for col in NUMERIC_FEATURES
    }
    courses = sorted(df_clean["curso"].dropna().unique().tolist())

    metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "UCI ML Repository ID 697 (Predict Students' Dropout and Academic Success)",
        "problem_type": "Classificação Binária Supervisionada (+ Segmentação K-Means)",
        "target_column": TARGET_COLUMN,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "courses": courses,
        "numeric_medians": numeric_medians,
        "clean_stats": clean_stats,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "best_model_name": best_model_name,
        "best_model_metrics": best_row,
        "model_comparison": results,
        "confusion_matrix_test": cm.tolist(),
        "classification_report_test": clf_report,
        "roc_curves_test": roc_data,
        "permutation_importance_test": importances,
        "kmeans_summary": cluster_summary,
        "figures": generated_figures,
    }

    metadata_path = models_dir / "model_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    meta = run_training_pipeline()
    print(f"Melhor modelo: {meta['best_model_name']}")
    for row in meta["model_comparison"]:
        print(
            f"  - {row['model']}: CV ROC-AUC={row['cv_roc_auc_mean']} (+/- {row['cv_roc_auc_std']}) | "
            f"CV F1={row['cv_f1_mean']} | Teste AUC={row['test_roc_auc']} | Teste Acc={row['test_accuracy']}"
        )
