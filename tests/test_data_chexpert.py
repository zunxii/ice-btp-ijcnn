"""Unit tests for CheXpert loading, uncertainty handling, patient splits, and pair matching."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ice.data.chexpert import (
    build_matched_pairs,
    extract_patient_id,
    load_chexpert_dataframe,
    patient_level_split,
)


def test_extract_patient_id():
    assert extract_patient_id("CheXpert-v1.0-small/valid/patient64541/study1/view1_frontal.jpg") == "patient64541"


def test_load_chexpert_uncertainty_policies(tmp_path):
    rows = []
    for i in range(6):
        rows.append(
            {
                "Path": f"CheXpert-v1.0-small/valid/patient{i}/study1/view1_frontal.jpg",
                "Frontal/Lateral": "Frontal" if i < 5 else "Lateral",
                "AP/PA": "AP",
                "Pleural Effusion": -1.0 if i == 0 else float(i % 2),
                "Cardiomegaly": float((i + 1) % 2),
            }
        )
    pd.DataFrame(rows).to_csv(tmp_path / "valid.csv", index=False)

    df_ignore = load_chexpert_dataframe(
        tmp_path, "valid.csv", ["Pleural Effusion", "Cardiomegaly"], frontal_only=True, uncertainty_policy="ignore"
    )
    assert len(df_ignore) == 4  # drops lateral (i=5) and uncertain (i=0)

    df_zero = load_chexpert_dataframe(
        tmp_path, "valid.csv", ["Pleural Effusion", "Cardiomegaly"], frontal_only=True, uncertainty_policy="zero"
    )
    assert len(df_zero) == 5
    assert df_zero.loc[0, "Pleural Effusion"] == 0.0

    df_one = load_chexpert_dataframe(
        tmp_path, "valid.csv", ["Pleural Effusion", "Cardiomegaly"], frontal_only=True, uncertainty_policy="one"
    )
    assert df_one.loc[0, "Pleural Effusion"] == 1.0


def test_patient_level_split_no_leakage():
    paths = []
    labels = []
    for p in range(20):
        for study in range(2):
            paths.append(f"CheXpert-v1.0-small/valid/patient{p:03d}/study{study}/view1_frontal.jpg")
            labels.append([float(p % 2), float((p // 2) % 2)])
    labels_arr = np.asarray(labels, dtype=np.float32)

    train_idx, val_idx, test_idx = patient_level_split(paths, labels_arr, seed=42)
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(paths)

    train_p = {extract_patient_id(paths[i]) for i in train_idx}
    val_p = {extract_patient_id(paths[i]) for i in val_idx}
    test_p = {extract_patient_id(paths[i]) for i in test_idx}
    assert not (train_p & val_p)
    assert not (train_p & test_p)
    assert not (val_p & test_p)


def test_build_matched_pairs_prefers_exact_unrelated_and_view_match():
    labels = np.array(
        [
            [1.0, 0.0],  # 0: pos effusion, neg cardio, AP
            [0.0, 1.0],  # 1: neg effusion, pos cardio, AP
            [0.0, 0.0],  # 2: neg effusion, neg cardio, PA
            [0.0, 0.0],  # 3: neg effusion, neg cardio, AP (exact match for 0!)
        ],
        dtype=np.float32,
    )
    meta = pd.DataFrame({"AP/PA": ["AP", "AP", "PA", "AP"]})
    pairs = build_matched_pairs(
        labels=labels,
        indices=[0, 1, 2, 3],
        concept_idx=0,
        metadata_df=meta,
        bidirectional=False,
        seed=42,
    )
    assert len(pairs) == 1
    assert pairs[0].source_idx == 0
    assert pairs[0].target_idx == 3
    assert pairs[0].exact_match_score == 2
