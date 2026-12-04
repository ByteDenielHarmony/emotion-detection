"""GoEmotions acquisition and English Track A training enrichment.

Reannotates GoEmotions into the SemEval English five-emotion schema via an
explicit Ekman-style mapping (documented below). Enrichment extends the prepared
English Track A *training* split only; development and test stay unchanged.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow

from emotion_detection.datasets.acquisition import AcquisitionError
from emotion_detection.datasets.reference import (
    PROJECT_ROOT,
    load_prepared_reference_dataset,
)
from emotion_detection.datasets.reference_types import (
    ReferenceDataset,
    ReferencePreparationError,
    prepared_fingerprint,
)
from emotion_detection.datasets.sources import DEFAULT_RELEASE, ENGLISH_LABELS

# Pinned google-research commit that contains goemotions/data/*.tsv
GOEMOTIONS_REPOSITORY = "google-research/google-research"
GOEMOTIONS_REVISION = "2adf640a14f11025ae5a9d0ec493b78530d276d3"
GOEMOTIONS_RELEASE = f"goemotions-{GOEMOTIONS_REVISION[:12]}"
PREPARATION_VARIANT = "goemotions-ekman-mapped-v1"
DEFAULT_MAX_EXAMPLES = 4000

# Official simplified GoEmotions label order (index -> name).
GOEMOTIONS_LABELS = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
)

# Demszky et al. Ekman grouping, restricted to English SemEval emotions.
# disgust and neutral are dropped (English Track A has no disgust).
_EKMAN_GROUPS = {
    "anger": ("anger", "annoyance", "disapproval"),
    "fear": ("fear", "nervousness"),
    "joy": (
        "joy",
        "amusement",
        "approval",
        "excitement",
        "gratitude",
        "love",
        "optimism",
        "relief",
        "pride",
        "admiration",
        "desire",
        "caring",
    ),
    "sadness": (
        "sadness",
        "disappointment",
        "embarrassment",
        "grief",
        "remorse",
    ),
    "surprise": ("surprise", "realization", "confusion", "curiosity"),
}

GOEMOTION_TO_ENGLISH = {
    source: target
    for target, sources in _EKMAN_GROUPS.items()
    for source in sources
}

_DROPPED_GOEMOTIONS = frozenset({"disgust", "neutral"})


@dataclass(frozen=True)
class GoEmotionsSource:
    split: str
    url: str
    relative_path: str
    sha256: str

    @property
    def label(self):
        return f"GoEmotions / {self.split}"


GOEMOTIONS_SOURCES = (
    GoEmotionsSource(
        split="train",
        url=(
            f"https://raw.githubusercontent.com/{GOEMOTIONS_REPOSITORY}/"
            f"{GOEMOTIONS_REVISION}/goemotions/data/train.tsv"
        ),
        relative_path="train.tsv",
        sha256="1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5",
    ),
    GoEmotionsSource(
        split="dev",
        url=(
            f"https://raw.githubusercontent.com/{GOEMOTIONS_REPOSITORY}/"
            f"{GOEMOTIONS_REVISION}/goemotions/data/dev.tsv"
        ),
        relative_path="dev.tsv",
        sha256="575489c079c9de1097062a01738f998590d6b7ead66dd1c9fd1d2ba01fd8bc62",
    ),
    GoEmotionsSource(
        split="test",
        url=(
            f"https://raw.githubusercontent.com/{GOEMOTIONS_REPOSITORY}/"
            f"{GOEMOTIONS_REVISION}/goemotions/data/test.tsv"
        ),
        relative_path="test.tsv",
        sha256="0587b2dd8b27b97352adbfc3fb083d46005c8946657fdc2b1ca8b1cc7f1f8be4",
    ),
)


def text_identity(text: str) -> str:
    """Diagnostics/leakage key only; model text stays unchanged."""
    return str(text).lower()


def goemotion_names_to_english(names) -> dict[str, int]:
    """Map a set of GoEmotions names onto the English five-label schema."""
    targets = {name: 0 for name in ENGLISH_LABELS}
    for name in names:
        if name in _DROPPED_GOEMOTIONS:
            continue
        mapped = GOEMOTION_TO_ENGLISH.get(name)
        if mapped is None:
            raise ValueError(f"Unknown GoEmotions label: {name!r}")
        targets[mapped] = 1
    return targets


def _verify_file(path: Path, source: GoEmotionsSource) -> None:
    if not path.is_file():
        raise AcquisitionError(f"Required file is missing: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != source.sha256:
        raise AcquisitionError(
            f"Checksum mismatch for {source.label}: expected {source.sha256}; got {digest}"
        )


def _download_file(source: GoEmotionsSource, destination: Path, *, attempts=3) -> None:
    import os
    import tempfile
    import time
    from http.client import HTTPException
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    if destination.exists() or destination.is_symlink():
        _verify_file(destination, source)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    reason = "download failed"
    for attempt in range(1, attempts + 1):
        temporary = None
        retryable = True
        print(
            f"[INFO] Downloading {source.label} (attempt {attempt}/{attempts})",
            flush=True,
        )
        try:
            with (
                urlopen(
                    Request(
                        source.url, headers={"User-Agent": "emotion-detection/0.1.0"}
                    ),
                    timeout=60,
                ) as response,
                tempfile.NamedTemporaryFile(
                    dir=destination.parent,
                    prefix=f".{destination.name}.",
                    suffix=".part",
                    delete=False,
                ) as stream,
            ):
                temporary = Path(stream.name)
                while chunk := response.read(64 * 1024):
                    stream.write(chunk)
            _verify_file(temporary, source)
            try:
                os.link(temporary, destination)
            except FileExistsError:
                _verify_file(destination, source)
            print(f"[OK] Downloaded and verified {source.label}", flush=True)
            return
        except HTTPError as error:
            reason = f"HTTP {error.code}: {error.reason}"
            retryable = error.code in (408, 429) or 500 <= error.code < 600
            error.close()
        except (URLError, TimeoutError, ConnectionError, HTTPException, OSError) as error:
            reason = str(error)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        if not retryable or attempt == attempts:
            break
        time.sleep(attempt)
    raise AcquisitionError(f"Unable to download {source.label}: {reason}")


def acquire_goemotions_sources(
    root: Path, *, splits=("train",), interactive=None
) -> dict[str, Path]:
    """Acquire selected GoEmotions TSV splits under data/raw/goemotions/<release>/."""
    import sys

    wanted = {source.split: source for source in GOEMOTIONS_SOURCES if source.split in splits}
    if not wanted:
        raise ValueError("At least one GoEmotions split is required")
    root = Path(root).resolve()
    interactive = sys.stdin.isatty() if interactive is None else interactive
    paths = {}
    pending = []
    for split, source in wanted.items():
        path = root / source.relative_path
        try:
            if path.exists() or path.is_symlink():
                _verify_file(path, source)
                print(f"[OK] Using verified local file: {source.label}", flush=True)
            else:
                _download_file(source, path)
            paths[split] = path
        except AcquisitionError as error:
            pending.append((source, str(error)))
    while pending:
        for source, reason in pending:
            print(
                f"\n[ERROR] {source.label}: {reason}\nRepository: {GOEMOTIONS_REPOSITORY}\n"
                f"Revision: {GOEMOTIONS_REVISION}\nSource: {source.url}\n"
                f"SHA-256: {source.sha256}\nPlace the file at:\n"
                f"{root / source.relative_path}",
                file=sys.stderr,
            )
        if not interactive:
            raise AcquisitionError(
                "GoEmotions inputs are not ready. Place the files and rerun."
            )
        try:
            answer = input(
                "Press Enter after placing the files to check again, or q to exit: "
            )
        except EOFError:
            answer = "q"
        if answer.strip().lower() in {"q", "quit", "exit"}:
            raise AcquisitionError("Stopped before GoEmotions inputs were ready")
        remaining = []
        for source, _ in pending:
            try:
                path = root / source.relative_path
                _verify_file(path, source)
                paths[source.split] = path
            except AcquisitionError as error:
                remaining.append((source, str(error)))
        pending = remaining
    return paths


def read_goemotions_tsv(path: Path) -> pd.DataFrame:
    """Parse official simplified TSV: text, comma-separated label ids, id."""
    frame = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["text", "label_ids", "id"],
        dtype={"text": str, "label_ids": str, "id": str},
        keep_default_na=False,
        encoding="utf-8",
    )
    if frame.empty:
        raise ValueError(f"GoEmotions file is empty: {path}")
    if not frame["id"].is_unique:
        raise ValueError(f"GoEmotions IDs must be unique: {path}")
    if (
        not frame["text"]
        .map(lambda value: isinstance(value, str) and bool(value.strip()))
        .all()
    ):
        raise ValueError(f"GoEmotions texts must be nonempty strings: {path}")

    def decode_names(raw: str) -> list[str]:
        if not raw.strip():
            return []
        names = []
        for token in raw.split(","):
            index = int(token)
            if index < 0 or index >= len(GOEMOTIONS_LABELS):
                raise ValueError(f"GoEmotions label id out of range: {index}")
            names.append(GOEMOTIONS_LABELS[index])
        return names

    records = []
    for row in frame.itertuples(index=False):
        names = decode_names(row.label_ids)
        mapped = goemotion_names_to_english(names)
        records.append(
            {
                "id": f"goemo-{row.id}",
                "source_id": row.id,
                "text": row.text,
                "source_labels": "|".join(names),
                **mapped,
            }
        )
    return pd.DataFrame.from_records(records)


def filter_mapped_examples(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with at least one English emotion after mapping."""
    present = frame[list(ENGLISH_LABELS)].to_numpy(dtype=int).sum(axis=1) > 0
    return frame.loc[present].reset_index(drop=True)


def remove_text_leakage(
    candidates: pd.DataFrame, blocked: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    """Drop candidate rows whose text_identity collides with blocked partitions."""
    blocked_keys = set(blocked["text"].map(text_identity))
    keep = ~candidates["text"].map(text_identity).isin(blocked_keys)
    removed = int((~keep).sum())
    return candidates.loc[keep].reset_index(drop=True), removed


def select_subset(
    frame: pd.DataFrame, *, max_examples: int, seed: int
) -> pd.DataFrame:
    """Deterministic subsample capped at max_examples."""
    if max_examples < 1:
        raise ValueError("max_examples must be a positive integer")
    if len(frame) <= max_examples:
        return frame.reset_index(drop=True)
    return (
        frame.sample(n=max_examples, random_state=seed)
        .sort_values("id")
        .reset_index(drop=True)
    )


def _enrichment_paths(root: Path) -> dict[str, Path]:
    processed = root / "data/processed/goemotions_enrichment/eng_track_a"
    analysis = root / "output/analysis/goemotions_enrichment/eng_track_a"
    raw = root / "data/raw/goemotions" / GOEMOTIONS_RELEASE
    return {"processed": processed, "analysis": analysis, "raw": raw}


def _write_metadata(path: Path, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare_goemotions_enrichment(
    *,
    project_root=PROJECT_ROOT,
    release=DEFAULT_RELEASE,
    max_examples=DEFAULT_MAX_EXAMPLES,
    seed=42,
    interactive=None,
) -> ReferenceDataset:
    """Build enriched English Track A train from prepared SemEval A + GoEmotions."""
    root = Path(project_root).resolve()
    paths = _enrichment_paths(root)
    reference = load_prepared_reference_dataset(
        "a", "eng", release=release, project_root=root
    )
    if tuple(reference.label_names) != ENGLISH_LABELS:
        raise ValueError("GoEmotions enrichment requires the English five-label schema")

    acquired = acquire_goemotions_sources(
        paths["raw"], splits=("train",), interactive=interactive
    )
    mapped = filter_mapped_examples(read_goemotions_tsv(acquired["train"]))
    mapped_before_leakage = len(mapped)
    blocked = pd.concat(
        [reference.train, reference.dev, reference.test], ignore_index=True
    )
    mapped, removed = remove_text_leakage(mapped, blocked)
    if mapped.empty:
        raise ReferencePreparationError(
            "No GoEmotions examples remained after mapping and leakage removal"
        )
    selected = select_subset(mapped, max_examples=max_examples, seed=seed).copy()
    selected["source_language"] = "eng"
    selected["source_split"] = "goemotions_train"
    selected["source_row"] = range(len(selected))

    train_columns = [
        "id",
        "text",
        *ENGLISH_LABELS,
        "source_row",
        "source_language",
        "source_split",
    ]
    enriched_extra = selected[train_columns]
    base_train = reference.train.copy()
    for column in ("source_row", "source_language", "source_split"):
        if column not in base_train.columns:
            if column == "source_row":
                base_train[column] = range(len(base_train))
            elif column == "source_language":
                base_train[column] = "eng"
            else:
                base_train[column] = "train"
    enriched_train = pd.concat(
        [base_train[train_columns], enriched_extra], ignore_index=True
    )
    if not enriched_train["id"].is_unique:
        raise ReferencePreparationError("Enriched training IDs are not unique")

    metadata = {
        "schema_version": 1,
        "preparation_variant": PREPARATION_VARIANT,
        "track": "a",
        "language": "eng",
        "label_names": list(ENGLISH_LABELS),
        "reference_release": release,
        "goemotions_release": GOEMOTIONS_RELEASE,
        "goemotions_repository": GOEMOTIONS_REPOSITORY,
        "goemotions_revision": GOEMOTIONS_REVISION,
        "mapping": {
            "procedure": "ekman-style reannotation from GoEmotions fine labels",
            "groups": {key: list(value) for key, value in _EKMAN_GROUPS.items()},
            "dropped": sorted(_DROPPED_GOEMOTIONS),
        },
        "selection": {
            "source_split": "train",
            "max_examples": max_examples,
            "seed": seed,
            "mapped_rows_before_leakage_filter": mapped_before_leakage,
            "removed_for_text_leakage": removed,
            "selected_rows": len(selected),
            "official_train_rows": len(reference.train),
            "enriched_train_rows": len(enriched_train),
        },
        "prepared_fingerprints": {
            "train": prepared_fingerprint(enriched_train[train_columns]),
            "dev": reference.metadata.get("prepared_fingerprints", {}).get("dev"),
            "test": reference.metadata.get("prepared_fingerprints", {}).get("test"),
            "goemotions_selected": prepared_fingerprint(selected[train_columns]),
        },
        "reference_provenance": reference.metadata,
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "notes": [
            "Development and test partitions are the prepared SemEval English Track A splits",
            "GoEmotions examples are training-only and were reannotated, not treated as interchangeable labels",
        ],
    }

    paths["processed"].mkdir(parents=True, exist_ok=True)
    paths["analysis"].mkdir(parents=True, exist_ok=True)
    selected[train_columns].to_parquet(
        paths["processed"] / "goemotions_selected.parquet", index=False
    )
    enriched_train[train_columns].to_parquet(
        paths["processed"] / "enriched_train.parquet", index=False
    )
    reference.dev.to_parquet(paths["processed"] / "dev.parquet", index=False)
    reference.test.to_parquet(paths["processed"] / "test.parquet", index=False)
    _write_metadata(paths["processed"] / "metadata.json", metadata)
    _write_metadata(paths["analysis"] / "metadata.json", metadata)
    label_counts = {
        name: int(selected[name].sum()) for name in ENGLISH_LABELS
    }
    pd.DataFrame(
        [{"emotion": name, "positive": count} for name, count in label_counts.items()]
    ).to_csv(
        paths["analysis"] / "selected_label_counts.csv",
        index=False,
        lineterminator="\n",
    )

    return ReferenceDataset(
        train=enriched_train[train_columns],
        dev=reference.dev.copy(),
        test=reference.test.copy(),
        label_names=ENGLISH_LABELS,
        metadata=metadata,
    )


def load_prepared_goemotions_enrichment(
    *,
    project_root=PROJECT_ROOT,
    release=DEFAULT_RELEASE,
) -> ReferenceDataset:
    """Read prepared enrichment artifacts without downloading or rewriting."""
    root = Path(project_root).resolve()
    paths = _enrichment_paths(root)
    meta_path = paths["processed"] / "metadata.json"
    if not meta_path.is_file():
        raise ReferencePreparationError(
            "GoEmotions enrichment is missing. Run "
            "'emotion data prepare --dataset goemotions' first"
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if (
        metadata.get("preparation_variant") != PREPARATION_VARIANT
        or metadata.get("track") != "a"
        or metadata.get("language") != "eng"
        or metadata.get("reference_release") != release
        or metadata.get("label_names") != list(ENGLISH_LABELS)
    ):
        raise ReferencePreparationError(
            "Prepared GoEmotions enrichment metadata does not match the requested release/schema"
        )
    train = pd.read_parquet(paths["processed"] / "enriched_train.parquet")
    dev = pd.read_parquet(paths["processed"] / "dev.parquet")
    test = pd.read_parquet(paths["processed"] / "test.parquet")
    required = {"id", "text", *ENGLISH_LABELS}
    for name, frame in ("train", train), ("dev", dev), ("test", test):
        if frame.empty or not required.issubset(frame.columns):
            raise ReferencePreparationError(f"Invalid enriched {name} partition")
        if not frame["id"].is_unique:
            raise ReferencePreparationError(f"Enriched {name} IDs are not unique")
    expected = metadata.get("prepared_fingerprints", {})
    if prepared_fingerprint(train) != expected.get("train"):
        raise ReferencePreparationError("Enriched train fingerprint mismatch")
    if prepared_fingerprint(dev) != expected.get("dev"):
        raise ReferencePreparationError("Enriched-held development fingerprint mismatch")
    if prepared_fingerprint(test) != expected.get("test"):
        raise ReferencePreparationError("Enriched-held test fingerprint mismatch")
    return ReferenceDataset(
        train=train,
        dev=dev,
        test=test,
        label_names=ENGLISH_LABELS,
        metadata=metadata,
    )
