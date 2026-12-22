"""
src/data/label_aggregation.py — image-level multi-hot label aggregation.

Image-level label aggregation: box_consensus resolves box-level disagreement between
radiologists. This module resolves the separate question of IMAGE-level
diagnosis disagreement — did enough radiologists agree the pathology is
present on this image at all (independent of whether it got a consensus box).

Rule (plan default, configs/default.yaml: data.global_label_agreement_rule):
  majority_vote — a class is positive for an image if a strict majority of
  the radiologists who read that image flagged it.
  Tie-break: union — if exactly tied (e.g., 1-of-2 or a 3-way split with no
  strict majority possible under this reader count), fall back to "positive
  if ANY radiologist flagged it".

Reader-count validation:
IMPORTANT DATA-SOURCE CORRECTION: VinDr-CXR ships TWO separate training CSVs
- annotations_train.csv: ONE ROW PER BOUNDING BOX. A reader who found nothing
  on an image contributes ZERO rows here (there's no box to draw for "no
  finding"). This is the correct input to box_consensus.py, and the WRONG
  input to this file's aggregate_image_labels().
- image_labels_train.csv: one row per (image_id, rad_id) with a full 0/1
  label vector across all classes, submitted by every reader regardless of
  whether they found anything. THIS is the correct input for image-level
  majority-vote aggregation, and it sidesteps the denominator problem below
  entirely, since every reader who read the image is guaranteed a row here.

Point aggregate_image_labels() at image_labels_train.csv (reshaped to this
function's long format: one row per (image_id, class_name, rad_id) where
label==1), rather than only the boxes_df used for box_consensus.py. Counting
plan/starter code did not distinguish between the two source files; feeding
box-only data into image-level majority vote silently undercounts readers
below (see validate_reader_counts docstring for the exact failure mode).

n_readers_total below is computed as the input table's rad_id.nunique() PER
IMAGE. If pointed at image_labels_train.csv as recommended, this is always
correct (every reader contributes exactly one row per image, findings or
not). If for any reason you must derive it from box-only data instead, this
is only correct when every non-finding reader still contributes a row (e.g.
an explicit "No finding" placeholder) — DO NOT assume this without checking;
validate_reader_counts() below turns it from a silent assumption into a
check to run right after loading the raw
CSV, before any aggregation happens. Note VinDr-CXR's TEST set CSVs have no
rad_id column at all (consensus-only) — this whole reader-counting concern
is a training-set-only step.

Also note: with the real VinDr-CXR training set (3 readers/image, always an
odd count), n_flagged == n_readers_total / 2 can never be an integer, so the
tie-break branch is unreachable in practice — it only exists for robustness
if this code is ever pointed at a differently-structured reader panel (e.g.
a subset with 2 or 4 readers). validate_reader_counts() also reports how
often tie_break_used actually fired, as a canary: if it's ever nonzero on
VinDr-CXR proper, that means the assumed reader count is wrong somewhere
upstream and is worth investigating before trusting the labels.
"""
from __future__ import annotations

import pandas as pd


def validate_reader_counts(boxes_df: pd.DataFrame, expected_readers_per_image: int = 3) -> dict:
    """
    Run this immediately after loading the raw annotation
    CSV, before calling aggregate_image_labels(). Fails loudly (returns a
    report with any_violation=True, meant to be asserted on) if any image's
    reader count doesn't match what majority_vote's denominator assumes.

    Parameters
    ----------
    boxes_df : the raw (image_id, class_name, rad_id, ...) annotation table.
    expected_readers_per_image : VinDr-CXR training set default is 3.

    Returns
    -------
    dict with per-image reader counts and a flat list of any image_ids whose
    count != expected_readers_per_image, so it's actionable rather than a
    vague pass/fail.
    """
    counts = boxes_df.groupby("image_id")["rad_id"].nunique()
    mismatched = counts[counts != expected_readers_per_image]
    return {
        "n_images_checked": len(counts),
        "n_mismatched": len(mismatched),
        "mismatched_image_ids": mismatched.index.tolist()[:50],  # capped so this stays printable
        "any_violation": len(mismatched) > 0,
    }


def aggregate_image_labels(
    boxes_df: pd.DataFrame,
    all_classes: list[str],
    rule: str = "majority_vote",
) -> pd.DataFrame:
    """
    Build one multi-hot label vector per image from raw (image, class, rad_id)
    findings. A finding present in boxes_df means "this radiologist flagged
    this class as present on this image" (regardless of exact box coordinates
    — for label aggregation we only care about presence/absence per reader).

    Parameters
    ----------
    boxes_df : DataFrame with at least [image_id, class_name, rad_id].
        Images with NO rows at all are not represented here — the caller
        (M0's manifest-building step) is responsible for adding an all-zero
        vector for any image_id present in the manifest but absent here
        (i.e., "No finding" by all readers).
    all_classes : the fixed 14-class list from configs/class_taxonomy.yaml.
    rule : currently only "majority_vote" is implemented (plan default).

    Returns
    -------
    DataFrame indexed by image_id, one 0/1 column per class in all_classes,
    plus a `tie_break_used` column (bool) logging how often the union
    fallback fired so it can be logged during manifest generation.
    """
    if rule != "majority_vote":
        raise NotImplementedError(f"Only 'majority_vote' is implemented, got rule={rule!r}")

    records = []
    for image_id, image_group in boxes_df.groupby("image_id"):
        n_readers_total = image_group["rad_id"].nunique()
        row = {"image_id": image_id}
        tie_break_fired = False

        for cls in all_classes:
            cls_group = image_group[image_group["class_name"] == cls]
            n_flagged = cls_group["rad_id"].nunique()

            if n_readers_total == 0:
                positive = 0
            elif n_flagged > n_readers_total / 2:
                positive = 1  # strict majority
            elif n_flagged > 0 and n_flagged == n_readers_total / 2:
                # exact tie (only possible with an even reader count) -> union fallback
                positive = 1
                tie_break_fired = True
            else:
                positive = 0

            row[cls] = positive

        row["tie_break_used"] = tie_break_fired
        row["n_readers"] = n_readers_total
        records.append(row)

    result = pd.DataFrame(records).set_index("image_id")
    return result


def add_no_finding_images(label_df: pd.DataFrame, all_image_ids: list[str], all_classes: list[str]) -> pd.DataFrame:
    """
    Any image_id in all_image_ids but not in label_df gets an all-zero row
    (no radiologist flagged anything -> "No finding").
    """
    missing_ids = set(all_image_ids) - set(label_df.index)
    if not missing_ids:
        return label_df

    zero_rows = pd.DataFrame(
        0, index=list(missing_ids), columns=[c for c in label_df.columns if c in all_classes]
    )
    zero_rows["tie_break_used"] = False
    zero_rows["n_readers"] = 0
    return pd.concat([label_df, zero_rows]).sort_index()
