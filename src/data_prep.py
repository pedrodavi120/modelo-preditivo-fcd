"""ETL, limpeza e engenharia de atributos da base UCI de Evasão no Ensino Superior (ID 697).

Responsável na equipe: Natanael Lucas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TARGET_COLUMN: str = "evasao"

COURSE_MAP: dict[int, str] = {
    33: "Tecnologias de Produção de Biocombustíveis",
    171: "Animação e Design Multimídia",
    8014: "Serviço Social (Noturno)",
    9003: "Agronomia",
    9070: "Design de Comunicação",
    9085: "Enfermagem Veterinária",
    9119: "Engenharia Informática",
    9130: "Equinocultura",
    9147: "Gestão",
    9238: "Serviço Social",
    9254: "Turismo",
    9500: "Enfermagem",
    9556: "Higiene Oral",
    9670: "Gestão de Publicidade e Marketing",
    9773: "Jornalismo e Comunicação",
    9853: "Educação Básica",
    9991: "Gestão (Noturno)",
}

NUMERIC_FEATURES: list[str] = [
    "idade_matricula",
    "nota_ingresso",
    "nota_ensino_medio",
    "turno_diurno",
    "deslocado",
    "bolsista",
    "mensalidade_em_dia",
    "devedor",
    "disc_matriculadas_1s",
    "disc_aprovadas_1s",
    "nota_media_1s",
    "disc_matriculadas_2s",
    "disc_aprovadas_2s",
    "nota_media_2s",
    "taxa_aprovacao_1s",
    "taxa_aprovacao_2s",
    "evolucao_nota",
]

CATEGORICAL_FEATURES: list[str] = ["curso"]
FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LEAKAGE_AND_ID_COLUMNS: list[str] = ["Target", "evasao"]


def safe_approval_rate(approved: pd.Series, enrolled: pd.Series) -> pd.Series:
    """Calcula a taxa de aprovação no semestre (0.0 quando não há matrículas)."""
    rate = np.where(enrolled > 0, approved / enrolled, 0.0)
    return pd.Series(rate, index=approved.index).clip(lower=0.0, upper=1.0)


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona taxas de aprovação semestrais e evolução de nota sem data leakage."""
    enriched = df.copy()
    enriched["taxa_aprovacao_1s"] = safe_approval_rate(
        enriched["disc_aprovadas_1s"], enriched["disc_matriculadas_1s"]
    )
    enriched["taxa_aprovacao_2s"] = safe_approval_rate(
        enriched["disc_aprovadas_2s"], enriched["disc_matriculadas_2s"]
    )
    enriched["evolucao_nota"] = enriched["nota_media_2s"] - enriched["nota_media_1s"]
    return enriched


def load_and_clean_dropout_data(
    raw_csv_path: str | Path,
    processed_csv_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Carrega a base UCI 697, filtra desfechos concluídos e gera base curada."""
    raw_path = Path(raw_csv_path)
    df_raw = pd.read_csv(raw_path, encoding="utf-8")
    raw_rows = int(len(df_raw))

    # Remove alunos ainda cursando ('Enrolled'), mantendo apenas desfecho definido
    df_filtered = df_raw[df_raw["Target"].isin(["Dropout", "Graduate"])].copy()
    enrolled_removed = raw_rows - int(len(df_filtered))

    course_ids = pd.to_numeric(df_filtered["Course"], errors="coerce")
    df_clean = pd.DataFrame(
        {
            "curso": course_ids.map(COURSE_MAP).fillna("Outro Curso"),
            "idade_matricula": pd.to_numeric(df_filtered["Age at enrollment"], errors="coerce"),
            "nota_ingresso": pd.to_numeric(df_filtered["Admission grade"], errors="coerce"),
            "nota_ensino_medio": pd.to_numeric(
                df_filtered["Previous qualification (grade)"], errors="coerce"
            ),
            "turno_diurno": pd.to_numeric(
                df_filtered["Daytime/evening attendance"], errors="coerce"
            ),
            "deslocado": pd.to_numeric(df_filtered["Displaced"], errors="coerce"),
            "bolsista": pd.to_numeric(df_filtered["Scholarship holder"], errors="coerce"),
            "mensalidade_em_dia": pd.to_numeric(
                df_filtered["Tuition fees up to date"], errors="coerce"
            ),
            "devedor": pd.to_numeric(df_filtered["Debtor"], errors="coerce"),
            "disc_matriculadas_1s": pd.to_numeric(
                df_filtered["Curricular units 1st sem (enrolled)"], errors="coerce"
            ),
            "disc_aprovadas_1s": pd.to_numeric(
                df_filtered["Curricular units 1st sem (approved)"], errors="coerce"
            ),
            "nota_media_1s": pd.to_numeric(
                df_filtered["Curricular units 1st sem (grade)"], errors="coerce"
            ),
            "disc_matriculadas_2s": pd.to_numeric(
                df_filtered["Curricular units 2nd sem (enrolled)"], errors="coerce"
            ),
            "disc_aprovadas_2s": pd.to_numeric(
                df_filtered["Curricular units 2nd sem (approved)"], errors="coerce"
            ),
            "nota_media_2s": pd.to_numeric(
                df_filtered["Curricular units 2nd sem (grade)"], errors="coerce"
            ),
            TARGET_COLUMN: (df_filtered["Target"] == "Dropout").astype(int),
        }
    ).reset_index(drop=True)

    df_clean = compute_derived_features(df_clean)

    if processed_csv_path is not None:
        out_path = Path(processed_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(out_path, index=False, encoding="utf-8")

    counts = df_clean[TARGET_COLUMN].value_counts().to_dict()
    stats: dict[str, Any] = {
        "raw_rows": raw_rows,
        "enrolled_removed": enrolled_removed,
        "clean_rows": int(len(df_clean)),
        "dropout_count": int(counts.get(1, 0)),
        "graduate_count": int(counts.get(0, 0)),
        "dropout_rate_pct": round(float(df_clean[TARGET_COLUMN].mean() * 100.0), 2),
        "courses_count": int(df_clean["curso"].nunique()),
        "missing_values_total": int(df_clean.isna().sum().sum()),
    }
    return df_clean, stats
