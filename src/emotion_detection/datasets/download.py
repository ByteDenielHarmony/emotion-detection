"""Pinned downloads for the three datasets used by the English experiments."""

import hashlib
import os
import shutil
import stat
from collections.abc import Iterable
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from emotion_detection.datasets.acquisition import (
    AcquisitionError,
    RawSource,
    acquire_sources,
    lock_partial_file,
)
from emotion_detection.datasets.sources import DEFAULT_RELEASE, get_reference_sources
from emotion_detection.datasets.sources_track_c import get_crosslingual_sources

# Sizes in bytes for the pinned files used by this command. Reference
# manifests remain the source of truth for URLs and checksums.
_SEMEVAL_SIZES = {
    "track_a/eng/train.csv": 316_456,
    "track_a/eng/dev.csv": 12_815,
    "track_a/eng/test.csv": 317_367,
    "track_b/eng/train.csv": 316_456,
    "track_b/eng/dev.csv": 12_815,
    "track_b/eng/test.csv": 317_367,
    "track_a/afr/train.csv": 153_448,
    "track_a/afr/dev.csv": 12_085,
    "track_a/deu/train.csv": 680_115,
    "track_a/deu/dev.csv": 52_568,
    "track_a/esp/train.csv": 185_940,
    "track_a/esp/dev.csv": 17_394,
    "track_a/hin/train.csv": 610_035,
    "track_a/hin/dev.csv": 23_696,
    "track_a/mar/train.csv": 566_489,
    "track_a/mar/dev.csv": 23_121,
    "track_a/ptbr/train.csv": 345_810,
    "track_a/ptbr/dev.csv": 28_208,
    "track_a/ptmz/train.csv": 164_072,
    "track_a/ptmz/dev.csv": 26_909,
    "track_a/ron/train.csv": 172_529,
    "track_a/ron/dev.csv": 16_954,
    "track_a/rus/train.csv": 397_451,
    "track_a/rus/dev.csv": 27_486,
    "track_a/swe/train.csv": 287_812,
    "track_a/swe/dev.csv": 44_421,
    "track_a/ukr/train.csv": 348_190,
    "track_a/ukr/dev.csv": 35_590,
    "track_c/eng/dev.csv": 12_815,
    "track_c/eng/test.csv": 317_367,
}
_GOEMOTIONS_SIZES = {
    "train.tsv": 3_519_053,
    "dev.tsv": 439_059,
    "test.tsv": 436_706,
    "emotions.txt": 248,
    "full_dataset/goemotions_1.csv": 14_174_600,
    "full_dataset/goemotions_2.csv": 14_173_154,
    "full_dataset/goemotions_3.csv": 14_395_164,
}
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
WEBIS_ARCHIVE_MEMBER = "corpus-webis-tldr-17.json"
_WEBIS_JSON_SIZE = 19_620_286_497
_WEBIS_JSON_SHA256 = "b4691bbff149f695cd44b7e55c0ac22209de1d3d3e01a4e3678a339ff3c2985b"
_SPACE_BUFFER = 1024 * 1024


def webis_archive(project_root: Path) -> tuple[Path, RawSource]:
    """Return the local Webis ZIP path and its pinned source record."""
    directory = Path(project_root).resolve() / "data/raw/webis-tldr-17"
    return directory / _WEBIS_SOURCE.release / _WEBIS_SOURCE.relative_path, _WEBIS_SOURCE


def _remaining_bytes(path: Path, size: int, *, reuse_partial=False) -> int:
    if path.exists() or path.is_symlink():
        return 0
    if not reuse_partial:
        return size
    partial = path.with_name(f"{path.name}.part")
    try:
        info = partial.lstat()
    except FileNotFoundError:
        return size
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return size
    # Only credit existing disk blocks, not logical bytes in sparse files.
    allocated = getattr(info, "st_blocks", 0) * 512
    return size - min(size, info.st_size, allocated)


def _check_disk_space(outputs: Iterable[tuple[Path, int]]) -> None:
    """Check all destination filesystems before acquiring any inputs."""
    volumes = {}
    for path, size in outputs:
        if not size:
            continue
        directory = path.parent.resolve()
        while not directory.exists():
            directory = directory.parent
        device = directory.stat().st_dev
        _, total = volumes.get(device, (directory, 0))
        volumes[device] = directory, total + size
    for directory, total in volumes.values():
        required = total + _SPACE_BUFFER
        available = shutil.disk_usage(directory).free
        if available < required:
            raise AcquisitionError(
                f"Not enough free space for dataset files on {directory}: "
                f"need {required:,} bytes, have {available:,} bytes."
            )


def _verify_webis_json(path: Path) -> None:
    if path.is_file() and path.stat().st_size == _WEBIS_JSON_SIZE:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == _WEBIS_JSON_SHA256:
                return
    raise AcquisitionError(
        f"Existing Webis JSON does not match the pinned corpus: {path}. "
        "Move it aside and rerun to extract the archive."
    )


def _extract_webis(archive: Path, destination: Path) -> None:
    partial = destination.with_name(f"{destination.name}.part")
    with lock_partial_file(partial):
        if destination.exists() or destination.is_symlink():
            _verify_webis_json(destination)
            print(f"[OK] Using verified Webis JSON: {destination}", flush=True)
            return
        needed = _remaining_bytes(destination, _WEBIS_JSON_SIZE, reuse_partial=True)
        _check_disk_space([(destination, needed)])
        print(f"[INFO] Extracting Webis to {destination}", flush=True)
        try:
            with ZipFile(archive) as source:
                member = source.getinfo(WEBIS_ARCHIVE_MEMBER)
                if member.file_size != _WEBIS_JSON_SIZE:
                    raise AcquisitionError(
                        f"Unexpected uncompressed Webis length: {member.file_size:,} bytes."
                    )
                partial.unlink(missing_ok=True)
                try:
                    digest = hashlib.sha256()
                    with source.open(member) as stream, partial.open("xb") as output:
                        while chunk := stream.read(1024 * 1024):
                            output.write(chunk)
                            digest.update(chunk)
                    if digest.hexdigest() != _WEBIS_JSON_SHA256:
                        raise AcquisitionError(
                            "Checksum mismatch for the extracted Webis JSON."
                        )
                    try:
                        os.link(partial, destination)
                    except FileExistsError:
                        _verify_webis_json(destination)
                finally:
                    partial.unlink(missing_ok=True)
        except (BadZipFile, KeyError) as error:
            raise AcquisitionError(
                f"Cannot extract {WEBIS_ARCHIVE_MEMBER} from {archive}: {error}"
            ) from error
        print(f"[OK] Extracted and verified Webis JSON: {destination}", flush=True)


def download_datasets(dataset: str, *, project_root: Path, interactive=None) -> None:
    """Check storage, acquire selected datasets, and extract the Webis corpus."""
    raw = Path(project_root).resolve() / "data/raw"
    groups = []
    outputs = []
    archive = None
    if dataset in ("all", "semeval"):
        reference = raw / "reference_baselines" / DEFAULT_RELEASE
        groups.extend(
            [
                (
                    get_reference_sources("a", "eng")
                    + get_reference_sources("b", "eng"),
                    reference,
                    _SEMEVAL_SIZES,
                ),
                (
                    get_crosslingual_sources("eng"),
                    reference / "crosslingual",
                    _SEMEVAL_SIZES,
                ),
            ]
        )
    if dataset in ("all", "goemotions"):
        groups.append(
            (
                _GOEMOTIONS_TSV_SOURCES + _GOEMOTIONS_ANNOTATION_SOURCES,
                raw / "goemotions" / _GOEMOTIONS_RELEASE,
                _GOEMOTIONS_SIZES,
            )
        )
    if dataset in ("all", "webis"):
        archive, source = webis_archive(project_root)
        destination = archive.with_name(WEBIS_ARCHIVE_MEMBER)
        archive_bytes = _remaining_bytes(archive, source.resume_size, reuse_partial=True)
        json_bytes = _remaining_bytes(destination, _WEBIS_JSON_SIZE, reuse_partial=True)
        outputs.extend([(archive, archive_bytes), (destination, json_bytes)])
    for sources, directory, sizes in groups:
        for item in sources:
            path = directory / item.relative_path
            outputs.append((path, _remaining_bytes(path, sizes[item.relative_path])))
    _check_disk_space(outputs)

    for sources, directory, _ in groups:
        acquire_sources(sources, directory, interactive=interactive)
    if archive is not None:
        acquire_sources((source,), archive.parent, interactive=interactive)
        _extract_webis(archive, destination)
