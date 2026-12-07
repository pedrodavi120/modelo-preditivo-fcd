"""Testes automatizados do pipeline UCI 697, artefatos e app Streamlit."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.data_prep import (
    COURSE_MAP,
    FEATURE_COLUMNS,
    LEAKAGE_AND_ID_COLUMNS,
    TARGET_COLUMN,
    compute_derived_features,
    load_and_clean_dropout_data,
    safe_approval_rate,
)

ROOT = Path(__file__).resolve().parent.parent


def test_safe_approval_rate_and_course_map():
    assert len(COURSE_MAP) == 17
    rates = safe_approval_rate(pd.Series([4, 0, 8]), pd.Series([5, 0, 6]))
    assert list(rates) == [0.8, 0.0, 1.0]


def test_raw_csv_and_etl_zero_leakage():
    raw_path = ROOT / "data" / "raw" / "evasao_ensino_superior_uci.csv"
    df_raw = pd.read_csv(raw_path, encoding="utf-8")
    assert df_raw.shape == (4424, 37)

    df_clean, stats = load_and_clean_dropout_data(raw_path)
    assert stats["raw_rows"] == 4424
    assert stats["enrolled_removed"] == 794
    assert stats["clean_rows"] == 3630
    assert set(df_clean[TARGET_COLUMN].unique()) == {0, 1}

    for forbidden in LEAKAGE_AND_ID_COLUMNS:
        assert forbidden not in FEATURE_COLUMNS


def test_model_artifact_and_inference():
    model_path = ROOT / "models" / "modelo_preditivo_pipeline.joblib"
    metadata_path = ROOT / "models" / "model_metadata.json"
    assert model_path.exists()
    assert metadata_path.exists()

    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["best_model_metrics"]["test_roc_auc"] >= 0.90
    assert len(metadata["model_comparison"]) == 5

    sample = pd.DataFrame(
        [
            {
                "curso": "Engenharia Informática",
                "idade_matricula": 19.0,
                "nota_ingresso": 135.0,
                "nota_ensino_medio": 140.0,
                "turno_diurno": 1,
                "deslocado": 0,
                "bolsista": 1,
                "mensalidade_em_dia": 1,
                "devedor": 0,
                "disc_matriculadas_1s": 6.0,
                "disc_aprovadas_1s": 6.0,
                "nota_media_1s": 14.0,
                "disc_matriculadas_2s": 6.0,
                "disc_aprovadas_2s": 6.0,
                "nota_media_2s": 14.5,
            },
            {
                "curso": "Gestão (Noturno)",
                "idade_matricula": 26.0,
                "nota_ingresso": 115.0,
                "nota_ensino_medio": 120.0,
                "turno_diurno": 0,
                "deslocado": 1,
                "bolsista": 0,
                "mensalidade_em_dia": 0,
                "devedor": 1,
                "disc_matriculadas_1s": 6.0,
                "disc_aprovadas_1s": 0.0,
                "nota_media_1s": 0.0,
                "disc_matriculadas_2s": 6.0,
                "disc_aprovadas_2s": 0.0,
                "nota_media_2s": 0.0,
            },
        ]
    )
    sample = compute_derived_features(sample)
    preds = pipeline.predict(sample[FEATURE_COLUMNS])
    probs = pipeline.predict_proba(sample[FEATURE_COLUMNS])[:, 1]

    assert list(preds) == [0, 1]
    assert probs[0] < 0.30
    assert probs[1] > 0.70


def test_deliverables_exist_and_streamlit_renders():
    expected_files = [
        ROOT / "notebooks" / "modelo_preditivo_evasao_ufrn.ipynb",
        ROOT / "app" / "streamlit_app.py",
        ROOT / "docs" / "DATA_PRODUCT_CANVAS.md",
        ROOT / "docs" / "GUIA_SLIDES_APRESENTACAO.md",
        ROOT / "README.md",
    ]
    for path in expected_files:
        assert path.exists(), f"Arquivo ausente: {path}"

    figures = list((ROOT / "models" / "figures").glob("*.png"))
    assert len(figures) == 6

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=15)
    at.run()
    assert not at.exception
