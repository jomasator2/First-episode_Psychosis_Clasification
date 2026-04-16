#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
generate_csv_volumetrics.py
---------------------------
Extract morphometric features from FreeSurfer stats files for each subject
and assemble them into a single TSV compatible with the radiomic feature matrix.

For each of the 107 ROIs used in the radiomics pipeline it extracts:
  - Cortical regions (lh/rh.aparc.stats):
      label{id}_GrayVol_mm3   – gray matter volume
      label{id}_SurfArea_mm2  – white surface area
      label{id}_ThickAvg_mm   – mean cortical thickness
  - Subcortical / other regions (aseg.stats):
      label{id}_Volume_mm3    – segmentation volume

Output columns: ID, Label, label{id}_<measure>, ...

Usage
-----
python generate_csv_volumetrics.py \\
    --root   /path/to/freesurfer_subjects/ \\
    --labels /path/to/df_features.tsv \\
    --mapping /path/to/freesurfer_mapping.csv \\
    --output df_volumetrics.tsv

Arguments
---------
--root      Directory whose first-level subdirs are FreeSurfer subject folders.
            Each must contain a stats/ subdirectory.
--labels    Path to the radiomic feature TSV (or any TSV with columns ID and Label).
            Used to attach the diagnostic label to each subject. Subjects not found
            in this file are assigned NaN for Label.
--mapping   freesurfer_mapping.csv with columns Variable, Label_ID, FS_Label_Name.
            Used to derive the canonical label_id for every ROI.
--output    Output TSV path (default: df_volumetrics.tsv).
--missing   Strategy for missing stats files: 'warn' (default) or 'skip'.
-v          Increase verbosity.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOGGER = logging.getLogger("volumetrics")


def setup_logging(verbosity: int) -> None:
    level = (
        logging.WARNING if verbosity == 0
        else logging.INFO if verbosity == 1
        else logging.DEBUG
    )
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    LOGGER.setLevel(level)
    LOGGER.handlers[:] = [handler]


# ---------------------------------------------------------------------------
# ROI mapping helpers
# ---------------------------------------------------------------------------
def build_roi_map(mapping_path: Path) -> Tuple[Dict[str, int], Dict[str, int], List[int]]:
    """
    Read freesurfer_mapping.csv and return three objects:
      cortical_lh  – {short_struct_name: label_id}  (e.g. "bankssts" -> 1001)
      cortical_rh  – {short_struct_name: label_id}  (e.g. "bankssts" -> 2001)
      subcortical_ids – sorted list of label_ids not in 1001-1035 / 2001-2035 range

    Only unique (Label_ID, FS_Label_Name) pairs are considered.
    """
    df = pd.read_csv(mapping_path, usecols=["Label_ID", "FS_Label_Name"])
    df = df.drop_duplicates(subset=["Label_ID"])

    cortical_lh: Dict[str, int] = {}
    cortical_rh: Dict[str, int] = {}
    subcortical_ids: List[int] = []

    for _, row in df.iterrows():
        label_id = int(row["Label_ID"])
        fs_name: str = str(row["FS_Label_Name"]).strip()

        if fs_name.startswith("ctx-lh-"):
            short = fs_name[len("ctx-lh-"):]
            cortical_lh[short] = label_id
        elif fs_name.startswith("ctx-rh-"):
            short = fs_name[len("ctx-rh-"):]
            cortical_rh[short] = label_id
        else:
            subcortical_ids.append(label_id)

    return cortical_lh, cortical_rh, sorted(set(subcortical_ids))


# ---------------------------------------------------------------------------
# Stats file parsers
# ---------------------------------------------------------------------------
def parse_aparc_stats(stats_file: Path) -> Dict[str, Dict[str, float]]:
    """
    Parse lh.aparc.stats or rh.aparc.stats.
    Returns {struct_name: {"SurfArea": float, "GrayVol": float, "ThickAvg": float}}
    Columns in file (0-indexed): StructName(0) NumVert(1) SurfArea(2) GrayVol(3)
                                  ThickAvg(4) ThickStd(5) ...
    """
    result: Dict[str, Dict[str, float]] = {}
    if not stats_file.is_file():
        return result

    with open(stats_file, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            struct_name = parts[0]
            try:
                result[struct_name] = {
                    "SurfArea": float(parts[2]),
                    "GrayVol":  float(parts[3]),
                    "ThickAvg": float(parts[4]),
                }
            except (ValueError, IndexError):
                LOGGER.warning("Could not parse line in %s: %s", stats_file, line)

    return result


def parse_aseg_stats(stats_file: Path) -> Dict[int, float]:
    """
    Parse aseg.stats.
    Returns {SegId: Volume_mm3}
    Columns: Index(0) SegId(1) NVoxels(2) Volume_mm3(3) StructName(4) ...
    """
    result: Dict[int, float] = {}
    if not stats_file.is_file():
        return result

    with open(stats_file, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                seg_id = int(parts[1])
                volume = float(parts[3])
                result[seg_id] = volume
            except (ValueError, IndexError):
                LOGGER.warning("Could not parse line in %s: %s", stats_file, line)

    return result


# ---------------------------------------------------------------------------
# Per-subject extraction
# ---------------------------------------------------------------------------
def extract_subject(
    subject_dir: Path,
    cortical_lh: Dict[str, int],
    cortical_rh: Dict[str, int],
    subcortical_ids: List[int],
    label: Optional[float],
) -> Optional[Dict]:
    """
    Extract morphometric features for a single subject.
    Returns a flat dict row or None if stats/ is missing.
    """
    stats_dir = subject_dir / "stats"
    if not stats_dir.is_dir():
        LOGGER.warning("No stats/ directory for subject %s — skipping.", subject_dir.name)
        return None

    row: Dict = {"ID": subject_dir.name, "Label": label}

    # ---- cortical lh ----
    lh_data = parse_aparc_stats(stats_dir / "lh.aparc.stats")
    if not lh_data:
        LOGGER.warning("Empty or missing lh.aparc.stats for %s.", subject_dir.name)

    for struct, label_id in cortical_lh.items():
        if struct in lh_data:
            row[f"label{label_id}_GrayVol_mm3"]  = lh_data[struct]["GrayVol"]
            row[f"label{label_id}_SurfArea_mm2"] = lh_data[struct]["SurfArea"]
            row[f"label{label_id}_ThickAvg_mm"]  = lh_data[struct]["ThickAvg"]
        else:
            LOGGER.debug("lh struct '%s' not found for %s — NaN.", struct, subject_dir.name)
            row[f"label{label_id}_GrayVol_mm3"]  = float("nan")
            row[f"label{label_id}_SurfArea_mm2"] = float("nan")
            row[f"label{label_id}_ThickAvg_mm"]  = float("nan")

    # ---- cortical rh ----
    rh_data = parse_aparc_stats(stats_dir / "rh.aparc.stats")
    if not rh_data:
        LOGGER.warning("Empty or missing rh.aparc.stats for %s.", subject_dir.name)

    for struct, label_id in cortical_rh.items():
        if struct in rh_data:
            row[f"label{label_id}_GrayVol_mm3"]  = rh_data[struct]["GrayVol"]
            row[f"label{label_id}_SurfArea_mm2"] = rh_data[struct]["SurfArea"]
            row[f"label{label_id}_ThickAvg_mm"]  = rh_data[struct]["ThickAvg"]
        else:
            LOGGER.debug("rh struct '%s' not found for %s — NaN.", struct, subject_dir.name)
            row[f"label{label_id}_GrayVol_mm3"]  = float("nan")
            row[f"label{label_id}_SurfArea_mm2"] = float("nan")
            row[f"label{label_id}_ThickAvg_mm"]  = float("nan")

    # ---- subcortical / aseg ----
    aseg_data = parse_aseg_stats(stats_dir / "aseg.stats")
    if not aseg_data:
        LOGGER.warning("Empty or missing aseg.stats for %s.", subject_dir.name)

    for label_id in subcortical_ids:
        if label_id in aseg_data:
            row[f"label{label_id}_Volume_mm3"] = aseg_data[label_id]
        else:
            LOGGER.debug("aseg SegId %d not found for %s — NaN.", label_id, subject_dir.name)
            row[f"label{label_id}_Volume_mm3"] = float("nan")

    return row


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def load_labels(labels_path: Path) -> Dict[str, float]:
    """Load {ID: Label} from the radiomic feature TSV."""
    df = pd.read_csv(labels_path, sep="\t", usecols=["ID", "Label"])
    df["ID"] = df["ID"].astype(str)
    return dict(zip(df["ID"], df["Label"]))


def run(
    root: Path,
    labels_path: Path,
    mapping_path: Path,
    output: Path,
    missing: str,
) -> None:
    LOGGER.info("Building ROI map from %s", mapping_path)
    cortical_lh, cortical_rh, subcortical_ids = build_roi_map(mapping_path)
    LOGGER.info(
        "ROIs — cortical lh: %d, cortical rh: %d, subcortical: %d",
        len(cortical_lh), len(cortical_rh), len(subcortical_ids),
    )

    LOGGER.info("Loading labels from %s", labels_path)
    id_to_label = load_labels(labels_path)

    subject_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    LOGGER.info("Found %d subject directories under %s", len(subject_dirs), root)

    rows: List[Dict] = []
    skipped = 0
    for subject_dir in subject_dirs:
        label = id_to_label.get(subject_dir.name, float("nan"))
        if label != label:  # NaN check
            LOGGER.warning("Subject %s not found in labels file — Label will be NaN.", subject_dir.name)

        result = extract_subject(subject_dir, cortical_lh, cortical_rh, subcortical_ids, label)

        if result is None:
            skipped += 1
            if missing == "skip":
                continue
            # 'warn' mode: still skip but already warned above
            continue

        rows.append(result)

    if not rows:
        LOGGER.error("No subjects processed. Check --root and --labels paths.")
        return

    df_out = pd.DataFrame(rows)

    # Ensure ID and Label are the first two columns
    other_cols = [c for c in df_out.columns if c not in ("ID", "Label")]
    df_out = df_out[["ID", "Label"] + sorted(other_cols)]

    output.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output, sep="\t", index=False)

    total = len(rows)
    n_features = len(df_out.columns) - 2  # exclude ID and Label
    LOGGER.info("Done. %d subjects written, %d skipped.", total, skipped)
    print(f"Saved {total} subjects × {n_features} morphometric features → {output}")
    if skipped:
        print(f"  Skipped (missing stats/): {skipped} subjects")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--root", type=Path, required=True,
        help="Root directory containing FreeSurfer subject subdirectories.",
    )
    p.add_argument(
        "--labels", type=Path, required=True,
        help="TSV file with columns 'ID' and 'Label' (e.g. df_features.tsv).",
    )
    p.add_argument(
        "--mapping", type=Path,
        default=Path(__file__).resolve().parents[2]
            / "src/4_results_viewer/data/freesurfer_mapping.csv",
        help="freesurfer_mapping.csv (default: auto-detected from project structure).",
    )
    p.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parent / "data/df_volumetrics.tsv",
        help="Output TSV path (default: data/df_volumetrics.tsv).",
    )
    p.add_argument(
        "--missing", choices=["warn", "skip"], default="warn",
        help="Behaviour when a subject's stats/ directory is missing (default: warn).",
    )
    p.add_argument(
        "-v", "--verbose", action="count", default=0,
        help="Increase verbosity (-v INFO, -vv DEBUG).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)
    run(
        root=args.root,
        labels_path=args.labels,
        mapping_path=args.mapping,
        output=args.output,
        missing=args.missing,
    )


if __name__ == "__main__":
    main()
