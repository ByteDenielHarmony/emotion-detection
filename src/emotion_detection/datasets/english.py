"""Shared English Track A data selection for reference and experiment training."""

from pathlib import Path

from emotion_detection import datasets
from emotion_detection.datasets.acquisition import AcquisitionError
from emotion_detection.datasets.goemotions import DEFAULT_MAX_EXAMPLES
from emotion_detection.datasets.reference_types import (
    ReferenceDataset,
    ReferencePreparationError,
)
from emotion_detection.datasets.sources import ENGLISH_LABELS
from emotion_detection.datasets.webis_enrichment import append_webis_enrichment


def validate_english_enrichment(
    track: str, language: str, *, enrichment: str | None, enriched_data: Path | None
) -> None:
    """Reject enrichment requests outside their supported training task."""
    if enrichment not in {None, "goemotions"}:
        raise ValueError("enrichment must be omitted or 'goemotions'")
    if enriched_data is not None and enrichment is not None:
        raise ValueError("Choose either --enriched-data or --enrichment")
    if enriched_data is not None and (track, language) != ("a", "eng"):
        raise ValueError("--enriched-data requires --track a --language eng")
    if enrichment == "goemotions" and (language != "eng" or track not in {"a", "all"}):
        raise ValueError("GoEmotions enrichment applies to English Track A only")


def prepare_english_track_a(
    *,
    project_root: Path,
    release: str,
    interactive: bool | None,
    enrichment: str | None = None,
    max_examples: int = DEFAULT_MAX_EXAMPLES,
    seed: int = 42,
) -> None:
    """Prepare SemEval and, if requested, its GoEmotions training extension."""
    try:
        datasets.prepare_reference_dataset(
            "a",
            "eng",
            project_root=project_root,
            release=release,
            interactive=interactive,
        )
        if enrichment == "goemotions":
            datasets.prepare_goemotions_enrichment(
                project_root=project_root,
                release=release,
                max_examples=max_examples,
                seed=seed,
                interactive=interactive,
            )
    except AcquisitionError as error:
        raise RuntimeError(str(error)) from error


def load_prepared_english_track_a(
    *,
    project_root: Path,
    release: str,
    enrichment: str | None = None,
    enriched_data: Path | None = None,
) -> ReferenceDataset:
    """Load a verified English Track A training variant with SemEval dev and test."""
    validate_english_enrichment(
        "a", "eng", enrichment=enrichment, enriched_data=enriched_data
    )
    base = datasets.load_prepared_reference_dataset(
        "a", "eng", project_root=project_root, release=release
    )
    if (
        tuple(base.label_names) != ENGLISH_LABELS
        or base.metadata.get("track") != "a"
        or base.metadata.get("language") != "eng"
    ):
        raise ReferencePreparationError("Expected the prepared English Track A schema")
    if enriched_data is not None:
        return append_webis_enrichment(base, enriched_data)
    if enrichment == "goemotions":
        data = datasets.load_prepared_goemotions_enrichment(
            project_root=project_root, release=release
        )
        base_fingerprints = base.metadata["prepared_fingerprints"]
        recorded = data.metadata.get("reference_provenance", {}).get(
            "prepared_fingerprints"
        )
        if recorded != base_fingerprints or any(
            data.metadata["prepared_fingerprints"][split] != base_fingerprints[split]
            for split in ("dev", "test")
        ):
            raise ReferencePreparationError(
                "Prepared GoEmotions enrichment does not match the SemEval splits; "
                "run 'emotion data prepare --dataset goemotions' again"
            )
        return ReferenceDataset(
            train=data.train,
            dev=base.dev,
            test=base.test,
            label_names=base.label_names,
            metadata=data.metadata,
        )
    return base
