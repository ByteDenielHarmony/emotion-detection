"""Pinned downloads for the three datasets used by the English experiments."""

from pathlib import Path

from emotion_detection.datasets.acquisition import RawSource, acquire_sources
from emotion_detection.datasets.sources import DEFAULT_RELEASE, get_reference_sources
from emotion_detection.datasets.sources_track_c import get_crosslingual_sources

_GOEMOTIONS_REPOSITORY = "google-research/google-research"
_GOEMOTIONS_REVISION = "2adf640a14f11025ae5a9d0ec493b78530d276d3"
_GOEMOTIONS_RELEASE = f"goemotions-{_GOEMOTIONS_REVISION[:12]}"
_GOEMOTIONS_DATA = (
    f"https://raw.githubusercontent.com/{_GOEMOTIONS_REPOSITORY}/"
    f"{_GOEMOTIONS_REVISION}/goemotions/data"
)
_GOEMOTIONS_TSV_SOURCES = tuple(
    RawSource(
        label=f"GoEmotions / {filename}",
        release=_GOEMOTIONS_RELEASE,
        repository=_GOEMOTIONS_REPOSITORY,
        revision=_GOEMOTIONS_REVISION,
        url=f"{_GOEMOTIONS_DATA}/{filename}",
        relative_path=filename,
        sha256=sha256,
    )
    for filename, sha256 in (
        ("train.tsv", "1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5"),
        ("dev.tsv", "575489c079c9de1097062a01738f998590d6b7ead66dd1c9fd1d2ba01fd8bc62"),
        ("test.tsv", "0587b2dd8b27b97352adbfc3fb083d46005c8946657fdc2b1ca8b1cc7f1f8be4"),
        ("emotions.txt", "45c3ef86782d2a4d7fedcd6d8c111aa0d0e94720689bd164fac94fefb4495a89"),
    )
)
_GOEMOTIONS_ANNOTATION_SOURCES = tuple(
    RawSource(
        label=f"GoEmotions / {filename}",
        release=_GOEMOTIONS_RELEASE,
        repository="gs://gresearch/goemotions/data/full_dataset",
        revision=generation,
        url=(
            "https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/"
            f"{filename}?generation={generation}"
        ),
        relative_path=f"full_dataset/{filename}",
        sha256=sha256,
    )
    for filename, generation, sha256 in (
        (
            "goemotions_1.csv",
            "1593104334878780",
            "cac049036bad5d68d1081f72b65f2cc51e4df82af05e3e22cfa747051cac1af3",
        ),
        (
            "goemotions_2.csv",
            "1593104334401872",
            "f699ecc5aa425c1720c1d02475f1e41815244b680bd75b282eb770d2c76cd84d",
        ),
        (
            "goemotions_3.csv",
            "1593104334999779",
            "467f1e7191af00f2e76cc7f425885c2dc304bea8aff284b10e8c460d22f2e1af",
        ),
    )
)
_WEBIS_SOURCE = RawSource(
    label="Webis-TLDR-17 / corpus archive",
    release="zenodo-1043504",
    repository="https://doi.org/10.5281/zenodo.1043504",
    revision="v1",
    url="https://zenodo.org/records/1043504/files/corpus-webis-tldr-17.zip?download=1",
    relative_path="corpus-webis-tldr-17.zip",
    sha256="c1a0f8c4374c7314d3c9ec50dd505303c536062d87037d4dca7035b89b36938a",
    resume_size=3_141_854_161,
)


def webis_archive(project_root: Path) -> tuple[Path, RawSource]:
    """Return the local Webis ZIP path and its pinned source record."""
    directory = Path(project_root).resolve() / "data/raw/webis-tldr-17"
    return directory / _WEBIS_SOURCE.release / _WEBIS_SOURCE.relative_path, _WEBIS_SOURCE


def download_datasets(dataset: str, *, project_root: Path, interactive=None) -> None:
    """Download raw sources into the existing layout without preparing splits."""
    raw = Path(project_root).resolve() / "data/raw"
    if dataset in ("all", "semeval"):
        reference = raw / "reference_baselines" / DEFAULT_RELEASE
        acquire_sources(
            get_reference_sources("a", "eng") + get_reference_sources("b", "eng"),
            reference,
            interactive=interactive,
        )
        acquire_sources(
            get_crosslingual_sources("eng"),
            reference / "crosslingual",
            interactive=interactive,
        )
    if dataset in ("all", "goemotions"):
        acquire_sources(
            _GOEMOTIONS_TSV_SOURCES + _GOEMOTIONS_ANNOTATION_SOURCES,
            raw / "goemotions" / _GOEMOTIONS_RELEASE,
            interactive=interactive,
        )
    if dataset in ("all", "webis"):
        archive, source = webis_archive(project_root)
        acquire_sources((source,), archive.parent, interactive=interactive)
