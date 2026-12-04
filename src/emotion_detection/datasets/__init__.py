"""Data preparation APIs; importing them never loads or trains a model."""

from emotion_detection.datasets.goemotions import (
    load_prepared_goemotions_enrichment,
    prepare_goemotions_enrichment,
)
from emotion_detection.datasets.joint import (
    JointEmotionDataset,
    load_prepared_joint_dataset,
)
from emotion_detection.datasets.reference import (
    iter_prepare_reference_datasets,
    load_prepared_reference_dataset,
    load_reference_dataset,
    prepare_reference_dataset,
)
from emotion_detection.datasets.reference_types import (
    CrosslingualReferenceDataset,
    ReferenceDataset,
)
from emotion_detection.datasets.sources import available_reference_languages

__all__ = [
    "CrosslingualReferenceDataset",
    "JointEmotionDataset",
    "ReferenceDataset",
    "available_reference_languages",
    "iter_prepare_reference_datasets",
    "load_prepared_goemotions_enrichment",
    "load_prepared_joint_dataset",
    "load_prepared_reference_dataset",
    "load_reference_dataset",
    "prepare_goemotions_enrichment",
    "prepare_reference_dataset",
]
