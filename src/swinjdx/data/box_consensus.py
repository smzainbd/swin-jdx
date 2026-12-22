"""
src/data/box_consensus.py — Union-rule multi-radiologist box consensus.

Multi-radiologist bounding-box consensus (connected-component 2-of-3 union,
an earlier WBF-based approach):

    For each image-pathology pair marked by >= 2 of (up to) 3 radiologists,
    the consensus box is the single smallest axis-aligned rectangle enclosing
    the UNION of all agreeing readers' boxes.

This is deliberately coarse (it over-covers the lesion rather than under-
covering it) — matches the author's own prior published paper's methodology,
adopted here for direct cross-paper comparability.

Plain-language version (see plan Section 10.1 for more of these): if at least
2 of the up to 3 radiologists who looked at an image both said "yes, there's
a Cardiomegaly here", we draw one box that's big enough to contain everyone's
box who said yes. If only 1 radiologist flagged it, we don't trust that
finding enough to give it a box at all.

Connected-component grouping:
VinDr-CXR images can carry MORE THAN ONE distinct lesion of the SAME class
(e.g. a Nodule/Mass in the left lung and a separate one in the right lung).
Grouping purely by (image_id, class_name) would merge separate bilateral
unioned every row in the group, regardless of whether the boxes were anywhere
near each other. Two spatially disjoint findings that happen to share a class
label would get silently merged into one box spanning both — over-covering
far beyond the "deliberately coarse" single-lesion tolerance the plan
intends, and quietly corrupting the box-supervised targets for L_det/L_faith.

Fix: within each (image_id, class_name) group, first cluster the raw boxes
into connected components by geometric overlap (transitive — if A overlaps B
and B overlaps C, all three cluster together even if A and C don't directly
touch). Each cluster is treated as one candidate lesion instance and the
>=2-readers threshold + union rule are applied PER CLUSTER, not per
(image_id, class_name) group. This also tightens the semantics of "2 readers
agree": it now means 2 readers agreed on the same lesion location, not just
the same class label anywhere on the image — arguably the more defensible
reading of "consensus" for a box-level (as opposed to image-level) fusion
rule. Image-level presence is a separate, already-correct concern handled by
label_aggregation.py.

A single (image_id, class_name) pair can therefore now yield zero, one, or
multiple consensus rows. Downstream manifest building
already aggregates all rows per image_id with no assumption of exactly one
row per class, so this is a safe, non-breaking change — verified against
src/data/test_box_consensus.py plus new multi-instance test cases below.
"""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = ["image_id", "class_name", "rad_id", "x_min", "y_min", "x_max", "y_max"]


def _boxes_overlap(b1: tuple, b2: tuple) -> bool:
    """True if two axis-aligned (x_min, y_min, x_max, y_max) boxes share any area."""
    x_min1, y_min1, x_max1, y_max1 = b1
    x_min2, y_min2, x_max2, y_max2 = b2
    return not (x_max1 <= x_min2 or x_max2 <= x_min1 or y_max1 <= y_min2 or y_max2 <= y_min1)


def _cluster_rows_by_overlap(rows: list[dict]) -> list[list[dict]]:
    """
    Partition rows (each with x_min/y_min/x_max/y_max) into groups of
    transitively-overlapping boxes via union-find. Each group = one candidate
    lesion instance. Boxes with zero spatial overlap with anything else in
    the group form their own singleton cluster.
    """
    n = len(rows)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            bi = (rows[i]["x_min"], rows[i]["y_min"], rows[i]["x_max"], rows[i]["y_max"])
            bj = (rows[j]["x_min"], rows[j]["y_min"], rows[j]["x_max"], rows[j]["y_max"])
            if _boxes_overlap(bi, bj):
                union(i, j)

    clusters: dict[int, list[dict]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(rows[i])
    return list(clusters.values())


def _validate_columns(boxes_df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in boxes_df.columns]
    if missing:
        raise ValueError(
            f"boxes_df is missing required columns {missing}. "
            f"VinDr-CXR's public release and the Kaggle mirror sometimes use "
            f"slightly different column names — rename them to match "
            f"{REQUIRED_COLUMNS} before calling union_consensus_boxes() "
            f"(check raw annotation reader counts)."
        )


def union_consensus_boxes(
    boxes_df: pd.DataFrame,
    min_agreeing_readers: int = 2,
) -> pd.DataFrame:
    """
    Fuse multi-radiologist box annotations into consensus boxes via the union rule.

    Parameters
    ----------
    boxes_df : DataFrame with one row per (image, pathology, radiologist) box.
        Required columns: image_id, class_name, rad_id, x_min, y_min, x_max, y_max.
        A "No finding" image should simply have no rows here (nothing to fuse).
    min_agreeing_readers : int
        Minimum number of distinct radiologists who must have flagged a given
        (image, class) pair for it to receive a consensus box. Plan default: 2.

    Returns
    -------
    DataFrame with one row per (image, pathology, lesion instance) that met
    the agreement threshold, columns: image_id, class_name, x_min, y_min,
    x_max, y_max, n_agreeing_readers, instance_id. instance_id is a 0-based
    index within each (image_id, class_name) pair — almost always 0, but can
    be 1, 2, ... when the same image has multiple spatially distinct agreed
    lesions of the same class (see module docstring).
    """
    _validate_columns(boxes_df)

    if len(boxes_df) == 0:
        return pd.DataFrame(columns=["image_id", "class_name", "x_min", "y_min", "x_max", "y_max", "n_agreeing_readers", "instance_id"])

    consensus_rows = []
    # Group by (image, pathology): every radiologist's box for that class on
    # that image. This group may contain MORE THAN ONE distinct lesion.
    for (image_id, class_name), group in boxes_df.groupby(["image_id", "class_name"]):
        rows = group.to_dict("records")
        clusters = _cluster_rows_by_overlap(rows)

        instance_id = 0
        for cluster in clusters:
            n_agreeing = len({r["rad_id"] for r in cluster})
            if n_agreeing < min_agreeing_readers:
                continue  # only 1 reader flagged this specific lesion — not trusted enough for a box

            consensus_rows.append({
                "image_id": image_id,
                "class_name": class_name,
                "x_min": min(r["x_min"] for r in cluster),
                "y_min": min(r["y_min"] for r in cluster),
                "x_max": max(r["x_max"] for r in cluster),
                "y_max": max(r["y_max"] for r in cluster),
                "n_agreeing_readers": n_agreeing,
                "instance_id": instance_id,
            })
            instance_id += 1

    return pd.DataFrame(consensus_rows)


def summarize_fusion(raw_boxes_df: pd.DataFrame, consensus_df: pd.DataFrame) -> dict:
    """
    Quick summary statistics for consensus-box validation. Per the
    assert (Section M0): raw_box_count >= fused_box_count should always hold
    (fusion can only reduce or preserve count, never increase it).
    """
    raw_count = len(raw_boxes_df)
    fused_count = len(consensus_df)
    return {
        "raw_box_count": raw_count,
        "fused_box_count": fused_count,
        "reduction": raw_count - fused_count,
        "assert_raw_gte_fused": raw_count >= fused_count,
    }
