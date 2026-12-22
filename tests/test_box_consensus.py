"""
Unit tests for swinjdx.data.box_consensus (2-of-3 connected-component union rule).
Run via `pytest tests/` or `PYTHONPATH=src python3 tests/test_box_consensus.py`.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from swinjdx.data.box_consensus import summarize_fusion, union_consensus_boxes


def make_synthetic_boxes():
    rows = [
        {"image_id": "img_001", "class_name": "Cardiomegaly", "rad_id": "R1", "x_min": 100, "y_min": 150, "x_max": 300, "y_max": 350},
        {"image_id": "img_001", "class_name": "Cardiomegaly", "rad_id": "R2", "x_min": 110, "y_min": 140, "x_max": 320, "y_max": 340},
        {"image_id": "img_001", "class_name": "Nodule/Mass", "rad_id": "R3", "x_min": 400, "y_min": 400, "x_max": 450, "y_max": 450},
        {"image_id": "img_002", "class_name": "Pleural effusion", "rad_id": "R1", "x_min": 50, "y_min": 200, "x_max": 150, "y_max": 400},
        {"image_id": "img_002", "class_name": "Pleural effusion", "rad_id": "R2", "x_min": 60, "y_min": 210, "x_max": 160, "y_max": 410},
        {"image_id": "img_002", "class_name": "Pleural effusion", "rad_id": "R3", "x_min": 40, "y_min": 190, "x_max": 140, "y_max": 390},
    ]
    return pd.DataFrame(rows)


def test_union_consensus_boxes():
    boxes_df = make_synthetic_boxes()
    consensus = union_consensus_boxes(boxes_df, min_agreeing_readers=2)
    assert len(consensus) == 2, f"Expected 2 consensus boxes, got {len(consensus)}"
    assert not ((consensus["image_id"] == "img_001") & (consensus["class_name"] == "Nodule/Mass")).any()

    card_row = consensus[(consensus["image_id"] == "img_001") & (consensus["class_name"] == "Cardiomegaly")].iloc[0]
    assert card_row["x_min"] == 100 and card_row["y_min"] == 140
    assert card_row["x_max"] == 320 and card_row["y_max"] == 350
    assert card_row["n_agreeing_readers"] == 2

    pe_row = consensus[(consensus["image_id"] == "img_002") & (consensus["class_name"] == "Pleural effusion")].iloc[0]
    assert pe_row["x_min"] == 40 and pe_row["y_min"] == 190
    assert pe_row["x_max"] == 160 and pe_row["y_max"] == 410
    assert pe_row["n_agreeing_readers"] == 3

    summary = summarize_fusion(boxes_df, consensus)
    assert summary["raw_box_count"] == 6
    assert summary["fused_box_count"] == 2
    assert summary["assert_raw_gte_fused"] is True

    empty_result = union_consensus_boxes(pd.DataFrame(columns=["image_id", "class_name", "rad_id", "x_min", "y_min", "x_max", "y_max"]))
    assert len(empty_result) == 0

    bad_df = boxes_df.rename(columns={"rad_id": "radiologist_id"})
    try:
        union_consensus_boxes(bad_df)
        raise AssertionError("Expected ValueError for missing column, got none")
    except ValueError as e:
        assert "missing required columns" in str(e)


def test_multi_instance_connected_components():
    rows = [
        {"image_id": "img_010", "class_name": "Nodule/Mass", "rad_id": "R1", "x_min": 50,  "y_min": 100, "x_max": 100, "y_max": 150},
        {"image_id": "img_010", "class_name": "Nodule/Mass", "rad_id": "R2", "x_min": 55,  "y_min": 105, "x_max": 105, "y_max": 155},
        {"image_id": "img_010", "class_name": "Nodule/Mass", "rad_id": "R1", "x_min": 500, "y_min": 400, "x_max": 550, "y_max": 450},
        {"image_id": "img_010", "class_name": "Nodule/Mass", "rad_id": "R3", "x_min": 505, "y_min": 405, "x_max": 555, "y_max": 455},
        {"image_id": "img_011", "class_name": "Nodule/Mass", "rad_id": "R1", "x_min": 50,  "y_min": 100, "x_max": 100, "y_max": 150},
        {"image_id": "img_011", "class_name": "Nodule/Mass", "rad_id": "R2", "x_min": 500, "y_min": 400, "x_max": 550, "y_max": 450},
    ]
    boxes_df = pd.DataFrame(rows)
    consensus = union_consensus_boxes(boxes_df, min_agreeing_readers=2)

    img010 = consensus[consensus["image_id"] == "img_010"].sort_values("x_min")
    assert len(img010) == 2
    left, right = img010.iloc[0], img010.iloc[1]
    assert left["x_max"] < 200 and right["x_min"] > 400
    assert set(img010["instance_id"]) == {0, 1}

    img011 = consensus[consensus["image_id"] == "img_011"]
    assert len(img011) == 0


if __name__ == "__main__":
    test_union_consensus_boxes()
    test_multi_instance_connected_components()
    print("ALL box_consensus TESTS PASSED")
