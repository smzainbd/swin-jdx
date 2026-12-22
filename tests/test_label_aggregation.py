"""
Unit tests for swinjdx.data.label_aggregation.
Run via `pytest tests/` or `PYTHONPATH=src python3 tests/test_label_aggregation.py`.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from swinjdx.data.label_aggregation import (
    add_no_finding_images,
    aggregate_image_labels,
    validate_reader_counts,
)

ALL_CLASSES = ["Cardiomegaly", "Pleural effusion", "Pneumothorax"]


def make_synthetic_flags():
    rows = [
        {"image_id": "img_A", "class_name": "Cardiomegaly", "rad_id": "R1"},
        {"image_id": "img_A", "class_name": "Cardiomegaly", "rad_id": "R2"},
        {"image_id": "img_A", "class_name": "Pneumothorax", "rad_id": "R3"},
        {"image_id": "img_A", "class_name": "Pleural effusion", "rad_id": "R1"},
        {"image_id": "img_B", "class_name": "Pneumothorax", "rad_id": "R1"},
        {"image_id": "img_B", "class_name": "Cardiomegaly", "rad_id": "R2"},
    ]
    return pd.DataFrame(rows)


def test_aggregate_image_labels():
    df = make_synthetic_flags()
    result = aggregate_image_labels(df, ALL_CLASSES, rule="majority_vote")
    assert result.loc["img_A", "Cardiomegaly"] == 1
    assert result.loc["img_A", "Pneumothorax"] == 0
    assert result.loc["img_A", "Pleural effusion"] == 0
    assert result.loc["img_A", "n_readers"] == 3

    assert result.loc["img_B", "Pneumothorax"] == 1
    assert bool(result.loc["img_B", "tie_break_used"]) is True
    assert result.loc["img_B", "Cardiomegaly"] == 1

    all_ids = ["img_A", "img_B", "img_C"]
    with_no_finding = add_no_finding_images(result, all_ids, ALL_CLASSES)
    assert "img_C" in with_no_finding.index
    assert with_no_finding.loc["img_C", ALL_CLASSES].sum() == 0
    assert with_no_finding.loc["img_C", "n_readers"] == 0

    lengths = with_no_finding[ALL_CLASSES].apply(lambda r: len(r), axis=1)
    assert lengths.nunique() == 1


def test_validate_reader_counts():
    df = make_synthetic_flags()
    report = validate_reader_counts(df, expected_readers_per_image=3)
    assert report["n_images_checked"] == 2
    assert report["any_violation"] is True
    assert report["mismatched_image_ids"] == ["img_B"]

    clean_df = pd.DataFrame([
        {"image_id": "img_X", "class_name": "Cardiomegaly", "rad_id": r} for r in ["R1", "R2", "R3"]
    ])
    clean_report = validate_reader_counts(clean_df, expected_readers_per_image=3)
    assert clean_report["any_violation"] is False


if __name__ == "__main__":
    test_aggregate_image_labels()
    test_validate_reader_counts()
    print("ALL label_aggregation TESTS PASSED")
