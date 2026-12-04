"""Load prepared English joint A+B frames for multi-task experiments.

This is separate from official Track A/B/C reference baselines. Presence and
intensity columns stay independent; mismatches are never repaired.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from emotion_detection.datasets.prepare import EMOTIONS, REPOSITORY_ROOT, SPLITS
from emotion_detection.datasets.reference_types import (
    ReferencePreparationError,
    prepared_fingerprint,
)
from emotion_detection.datasets.sources import ENGLISH_LABELS

PREPARATION_VARIANT = "joint-english-a-b-v1"


@dataclass
class JointEmotionDataset:
    train: pd.DataFrame
    dev: pd.DataFrame
    test: pd.DataFrame
    label_names: tuple[str, ...]
    metadata: dict


def presence_columns(label_names=ENGLISH_LABELS) -> list[str]:
    return [f"{name}_present" for name in label_names]


def intensity_columns(label_names=ENGLISH_LABELS) -> list[str]:
    return [f"{name}_intensity" for name in label_names]


def validate_joint_frame(frame: pd.DataFrame, *, allow_empty=False) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected an already-loaded pandas DataFrame")
    if frame.empty and not allow_empty:
        raise ValueError("Joint partitions must not be empty")
    required = {
        "id",
        "text",
        "presence_intensity_consistent",
        *presence_columns(),
        *intensity_columns(),
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Joint frame missing columns: {sorted(missing)}")
    if not frame["id"].is_unique:
        raise ValueError("Joint IDs must be unique within a split")
    if (
        not frame["text"]
        .map(lambda value: isinstance(value, str) and bool(value.strip()))
        .all()
    ):
        raise ValueError("Joint texts must be nonempty strings")
    if not frame[presence_columns()].isin([0, 1]).all().all():
        raise ValueError("Presence labels must be binary")
    if not frame[intensity_columns()].isin([0, 1, 2, 3]).all().all():
        raise ValueError("Intensity labels must be integers 0-3")


def _normalize_split(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    """Canonical training/eval columns; keep both annotation sets intact."""
    if "id_a" not in frame.columns or "text" not in frame.columns:
        raise ValueError(f"Prepared joint {split} is missing id_a/text")
    out = pd.DataFrame(
        {
            "id": frame["id_a"].astype(str),
            "id_b": frame["id_b"].astype(str),
            "text": frame["text"].astype(str),
            "presence_intensity_consistent": frame[
                "presence_intensity_consistent"
            ].astype(bool),
        }
    )
    for name in ENGLISH_LABELS:
        out[f"{name}_present"] = frame[f"{name}_present"].astype("int64")
        out[f"{name}_intensity"] = frame[f"{name}_intensity"].astype("int64")
    validate_joint_frame(out)
    return out.reset_index(drop=True)


def load_prepared_joint_dataset(*, project_root=None) -> JointEmotionDataset:
    """Read prepared joint parquet splits without downloading or rewriting."""
    root = Path(project_root or REPOSITORY_ROOT).resolve()
    processed = root / "data/processed"
    analysis = root / "output/analysis/data_preparation"
    frames = {}
    for split in SPLITS:
        path = processed / f"{split}.parquet"
        if not path.is_file():
            raise ReferencePreparationError(
                f"Missing joint {split} parquet. Run "
                "'emotion data prepare --dataset joint' first"
            )
        frames[split] = _normalize_split(pd.read_parquet(path), split)

    metadata = {
        "schema_version": 1,
        "experiment": "joint-ab",
        "preparation_variant": PREPARATION_VARIANT,
        "track": "joint",
        "language": "eng",
        "label_names": list(ENGLISH_LABELS),
        "emotions": list(EMOTIONS),
        "prepared_fingerprints": {
            split: prepared_fingerprint(frames[split]) for split in SPLITS
        },
        "rows": {split: len(frames[split]) for split in SPLITS},
        "presence_intensity_mismatches": {
            split: int((~frames[split]["presence_intensity_consistent"]).sum())
            for split in SPLITS
        },
        "notes": [
            "Presence and intensity labels are preserved independently",
            "No presence label is fabricated from intensity > 0",
            "This dataset is separate from official reference Track A/B/C inputs",
        ],
    }
    summary_path = analysis / "summary.csv"
    if summary_path.is_file():
        metadata["analysis_summary"] = str(summary_path)
    return JointEmotionDataset(
        train=frames["train"],
        dev=frames["dev"],
        test=frames["test"],
        label_names=ENGLISH_LABELS,
        metadata=metadata,
    )


def presence_targets(frame: pd.DataFrame, label_names=ENGLISH_LABELS):
    return frame[presence_columns(label_names)].to_numpy(dtype="float32", copy=True)


def intensity_targets(frame: pd.DataFrame, label_names=ENGLISH_LABELS):
    return frame[intensity_columns(label_names)].to_numpy(dtype="float32", copy=True)
