#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
apply_combat.py
---------------
Apply ComBat harmonization (Johnson et al., 2007) to a radiomic feature matrix
to remove scanner-induced batch effects while preserving biological signal.

The scanner identity is used as the batch covariate. Biological covariates
(e.g. diagnostic label, age, sex) are passed to ComBat so that their variance
is protected during harmonization.

Usage
-----
python apply_combat.py \\
    --features  src/3_classification/data/df_features_processed.tsv \\
    --metadata  /path/to/metadata.tsv \\
    --batch_col MachineType \\
    --bio_covariates Label \\
    --output    src/3_classification/data/df_features_combat.tsv

Arguments
---------
--features      TSV with columns: ID, Label, feature_1, ..., feature_N
--metadata      TSV/CSV with columns: ID, <batch_col>, [bio_covariate_cols...]
                Must contain one row per subject matching IDs in --features.
--batch_col     Column in --metadata indicating scanner/site (e.g. MachineType).
--bio_covariates  Space-separated column names in --metadata to preserve as
                  biological covariates (e.g. Label age sex). Default: Label
--output        Output path for the harmonized TSV.
--sep_meta      Separator for --metadata file ('tab' or 'comma'). Default: tab.
-v              Increase verbosity.

Notes
-----
- Features with zero variance within any batch are dropped before ComBat
  and restored (as NaN) in the output.
- The Label column in --features is always carried through unchanged.
- Requires: neuroCombat >= 0.2.10  (pip install neuroCombat)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from neuroCombat import neuroCombat

LOGGER = logging.getLogger("combat")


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


def load_metadata(path: Path, sep: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=sep, dtype=str)
    df["ID"] = df["ID"].astype(str).str.strip()
    return df


def load_features(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", index_col="ID")
    df.index = df.index.astype(str).str.strip()
    return df


def drop_zero_variance_per_batch(
    data: np.ndarray,
    batch: np.ndarray,
    feature_names: list[str],
) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Remove features that have zero (or near-zero) variance within any batch,
    as ComBat cannot estimate batch effects for such features.

    Returns (filtered_data, kept_names, dropped_names).
    """
    kept_idx = []
    dropped_names = []
    for j, name in enumerate(feature_names):
        ok = True
        for b in np.unique(batch):
            mask = batch == b
            if np.nanstd(data[mask, j]) < 1e-10:
                ok = False
                break
        if ok:
            kept_idx.append(j)
        else:
            dropped_names.append(name)
    return data[:, kept_idx], [feature_names[i] for i in kept_idx], dropped_names


def run(
    features_path: Path,
    metadata_path: Path,
    batch_col: str,
    bio_covariates: list[str],
    output_path: Path,
    sep_meta: str,
) -> None:
    LOGGER.info("Loading feature matrix from %s", features_path)
    df_feat = load_features(features_path)

    LOGGER.info("Loading metadata from %s", metadata_path)
    df_meta = load_metadata(metadata_path, sep=sep_meta)

    if batch_col not in df_meta.columns:
        LOGGER.error("Batch column '%s' not found in metadata. Available: %s",
                     batch_col, list(df_meta.columns))
        sys.exit(1)

    # Align subjects: keep only IDs present in both files
    df_meta = df_meta.set_index("ID")
    common_ids = df_feat.index.intersection(df_meta.index)
    n_dropped = len(df_feat) - len(common_ids)
    if n_dropped:
        LOGGER.warning(
            "%d subject(s) in features not found in metadata and will be dropped.", n_dropped
        )
    df_feat = df_feat.loc[common_ids]
    df_meta = df_meta.loc[common_ids]

    LOGGER.info("Subjects after alignment: %d", len(common_ids))

    # Separate Label from features (Label is never harmonized)
    label_col = df_feat["Label"].copy() if "Label" in df_feat.columns else None
    feature_cols = [c for c in df_feat.columns if c != "Label"]
    data_raw = df_feat[feature_cols].values.astype(float)  # shape (n_subjects, n_features)

    # Batch vector (integer-encoded)
    batch_labels = df_meta[batch_col].astype(str).values
    unique_batches = sorted(set(batch_labels))
    batch_map = {b: i + 1 for i, b in enumerate(unique_batches)}
    batch_int = np.array([batch_map[b] for b in batch_labels], dtype=int)

    LOGGER.info("Batches found: %s", {b: (batch_int == v).sum() for b, v in batch_map.items()})

    if len(unique_batches) < 2:
        LOGGER.error("ComBat requires at least 2 batches. Only found: %s", unique_batches)
        sys.exit(1)

    # Drop features with near-zero global variance (causes singular matrix in ComBat)
    global_std = np.nanstd(data_raw, axis=0)
    global_ok = global_std > 1e-10
    n_global_drop = (~global_ok).sum()
    if n_global_drop:
        LOGGER.warning("Dropped %d near-zero global-variance feature(s).", n_global_drop)
    data_raw = data_raw[:, global_ok]
    feature_cols = [f for f, ok in zip(feature_cols, global_ok) if ok]

    # Drop zero-variance-within-batch features
    data_filtered, kept_names, dropped_names = drop_zero_variance_per_batch(
        data_raw, batch_int, feature_cols
    )
    if dropped_names:
        LOGGER.warning(
            "Dropped %d zero-variance-within-batch feature(s): %s",
            len(dropped_names), dropped_names[:10],
        )

    LOGGER.info(
        "Running ComBat on %d subjects × %d features (%d batches)...",
        data_filtered.shape[0], data_filtered.shape[1], len(unique_batches),
    )

    # neuroCombat expects:
    #   dat    : (n_features × n_subjects)
    #   covars : DataFrame with one row per subject containing batch_col AND bio covariates
    covars_df = pd.DataFrame({batch_col: batch_labels})
    categorical_cols: list[str] = []
    continuous_cols: list[str] = []

    for col in bio_covariates:
        if col == "Label" and label_col is not None:
            covars_df[col] = label_col.values.astype(float)
            categorical_cols.append(col)
        elif col in df_meta.columns:
            vals = pd.to_numeric(df_meta[col], errors="coerce").values
            covars_df[col] = vals
            continuous_cols.append(col)
        else:
            LOGGER.warning("Bio-covariate '%s' not found — skipping.", col)

    data_T = data_filtered.T  # (n_features × n_subjects)

    combat_output = neuroCombat(
        dat=data_T,
        covars=covars_df,
        batch_col=batch_col,
        categorical_cols=categorical_cols if categorical_cols else None,
        continuous_cols=continuous_cols if continuous_cols else None,
    )

    data_harmonized_T = combat_output["data"]  # (n_features × n_subjects)
    data_harmonized = data_harmonized_T.T      # (n_subjects × n_features)

    # Reconstruct output DataFrame
    df_harmonized = pd.DataFrame(data_harmonized, index=common_ids, columns=kept_names)

    # Restore dropped features as NaN (so downstream code sees same column set)
    for col in dropped_names:
        df_harmonized[col] = np.nan

    # Re-order columns to match original
    df_harmonized = df_harmonized[feature_cols]

    # Re-attach Label as first column
    if label_col is not None:
        df_harmonized.insert(0, "Label", label_col.values)

    df_harmonized.index.name = "ID"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_harmonized.to_csv(output_path, sep="\t", float_format="%.10g", lineterminator="\n")

    n_feat_ok = len(kept_names)
    n_feat_drop = len(dropped_names)
    print(
        f"ComBat harmonization complete.\n"
        f"  Subjects       : {len(common_ids)}\n"
        f"  Features harmonized: {n_feat_ok}\n"
        f"  Features dropped (zero variance within batch): {n_feat_drop}\n"
        f"  Batches        : {unique_batches}\n"
        f"  Output         : {output_path}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--features", type=Path, required=True,
                   help="TSV feature matrix (ID, Label, feature_1, ...)")
    p.add_argument("--metadata", type=Path, required=True,
                   help="TSV/CSV with subject metadata (must contain ID and batch column).")
    p.add_argument("--batch_col", type=str, required=True,
                   help="Column name in --metadata for scanner/site (e.g. MachineType).")
    p.add_argument("--bio_covariates", nargs="*", default=["Label"],
                   help="Biological covariates to preserve (default: Label).")
    p.add_argument("--output", type=Path,
                   default=Path("src/3_classification/data/df_features_combat.tsv"),
                   help="Output path for the harmonized feature TSV.")
    p.add_argument("--sep_meta", choices=["tab", "comma"], default="tab",
                   help="Separator for the metadata file (default: tab).")
    p.add_argument("-v", "--verbose", action="count", default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)
    sep = "\t" if args.sep_meta == "tab" else ","
    run(
        features_path=args.features,
        metadata_path=args.metadata,
        batch_col=args.batch_col,
        bio_covariates=args.bio_covariates,
        output_path=args.output,
        sep_meta=sep,
    )


if __name__ == "__main__":
    main()
