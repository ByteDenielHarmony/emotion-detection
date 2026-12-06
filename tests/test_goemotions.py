"""Offline GoEmotions mapping and enrichment tests use synthetic TSV fixtures."""

import json
from pathlib import Path

import pandas as pd
import pytest

from emotion_detection.cli import main
from emotion_detection.datasets import goemotions
from emotion_detection.datasets.english import load_prepared_english_track_a
from emotion_detection.datasets.goemotions import (
    GOEMOTIONS_LABELS,
    filter_mapped_examples,
    goemotion_names_to_english,
    load_prepared_goemotions_enrichment,
    prepare_goemotions_enrichment,
    read_goemotions_tsv,
    remove_text_leakage,
    select_subset,
    text_identity,
)
from emotion_detection.datasets.reference_types import (
    ReferenceDataset,
    ReferencePreparationError,
    prepared_fingerprint,
)
from emotion_detection.datasets.sources import DEFAULT_RELEASE, ENGLISH_LABELS


def _label_ids(*names):
    return ",".join(str(GOEMOTIONS_LABELS.index(name)) for name in names)


def _write_tsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{text}\t{_label_ids(*labels)}\t{row_id}" for text, labels, row_id in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_goemotion_mapping_uses_ekman_groups_and_drops_neutral_disgust():
    mapped = goemotion_names_to_english(["annoyance", "neutral", "disgust", "joy"])
    assert mapped == {
        "anger": 1,
        "fear": 0,
        "joy": 1,
        "sadness": 0,
        "surprise": 0,
    }
    only_dropped = goemotion_names_to_english(["neutral", "disgust"])
    assert sum(only_dropped.values()) == 0


def test_read_map_filter_and_leakage_removal(tmp_path):
    tsv = tmp_path / "train.tsv"
    _write_tsv(
        tsv,
        [
            ("Happy day", ["joy"], "1"),
            ("Only neutral", ["neutral"], "2"),
            ("Scared", ["fear", "nervousness"], "3"),
            ("Leak me", ["anger"], "4"),
        ],
    )
    mapped = filter_mapped_examples(read_goemotions_tsv(tsv))
    assert mapped["id"].tolist() == ["goemo-1", "goemo-3", "goemo-4"]
    assert mapped.loc[0, "joy"] == 1
    assert mapped.loc[1, "fear"] == 1
    blocked = pd.DataFrame({"text": ["leak me", "other"]})
    kept, removed = remove_text_leakage(mapped, blocked)
    assert removed == 1
    assert kept["id"].tolist() == ["goemo-1", "goemo-3"]
    assert text_identity("Leak me") in {"leak me"}


def test_select_subset_is_deterministic():
    frame = pd.DataFrame(
        {
            "id": [f"goemo-{i}" for i in range(10)],
            "text": [f"text {i}" for i in range(10)],
            **{name: [1 if i % 2 == 0 else 0 for i in range(10)] for name in ENGLISH_LABELS},
        }
    )
    left = select_subset(frame, max_examples=4, seed=7)
    right = select_subset(frame, max_examples=4, seed=7)
    assert left["id"].tolist() == right["id"].tolist()
    assert len(left) == 4


def test_prepare_and_load_enrichment_offline(tmp_path, monkeypatch):
    def fake_reference(*args, **kwargs):
        train = pd.DataFrame(
            {
                "id": ["a-1", "a-2"],
                "text": ["official one", "official two"],
                "anger": [1, 0],
                "fear": [0, 1],
                "joy": [0, 0],
                "sadness": [0, 0],
                "surprise": [0, 0],
                "source_row": [0, 1],
                "source_language": ["eng", "eng"],
                "source_split": ["train", "train"],
            }
        )
        dev = pd.DataFrame(
            {
                "id": ["d-1"],
                "text": ["dev text"],
                "anger": [0],
                "fear": [0],
                "joy": [1],
                "sadness": [0],
                "surprise": [0],
                "source_row": [0],
                "source_language": ["eng"],
                "source_split": ["dev"],
            }
        )
        test = pd.DataFrame(
            {
                "id": ["t-1"],
                "text": ["test text"],
                "anger": [0],
                "fear": [0],
                "joy": [0],
                "sadness": [1],
                "surprise": [0],
                "source_row": [0],
                "source_language": ["eng"],
                "source_split": ["test"],
            }
        )
        return ReferenceDataset(
            train=train,
            dev=dev,
            test=test,
            label_names=ENGLISH_LABELS,
            metadata={
                "schema_version": 1,
                "track": "a",
                "language": "eng",
                "release": "semeval2025-posteval-44ddc04d",
                "prepared_fingerprints": {
                    "train": prepared_fingerprint(train),
                    "dev": prepared_fingerprint(dev),
                    "test": prepared_fingerprint(test),
                },
            },
        )

    monkeypatch.setattr(
        goemotions, "load_prepared_reference_dataset", fake_reference
    )

    def fake_acquire(root, *, splits=("train",), interactive=None):
        path = Path(root) / "train.tsv"
        _write_tsv(
            path,
            [
                ("official one", ["anger"], "dup"),  # leakage vs official train
                ("Fresh joy", ["amusement"], "10"),
                ("Fresh fear", ["fear"], "11"),
                ("Only neutral", ["neutral"], "12"),
                ("Fresh sadness", ["grief"], "13"),
            ],
        )
        return {"train": path}

    monkeypatch.setattr(goemotions, "acquire_goemotions_sources", fake_acquire)

    prepared = prepare_goemotions_enrichment(
        project_root=tmp_path,
        release="semeval2025-posteval-44ddc04d",
        max_examples=10,
        seed=0,
        interactive=False,
    )
    assert prepared.metadata["track"] == "a"
    assert prepared.metadata["selection"]["removed_for_text_leakage"] == 1
    assert prepared.metadata["selection"]["selected_rows"] == 3
    assert len(prepared.train) == 5  # 2 official + 3 goemotions
    assert prepared.dev["id"].tolist() == ["d-1"]
    assert prepared.test["id"].tolist() == ["t-1"]
    assert all(prepared.train["id"].astype(str).str.startswith(("a-", "goemo-")))

    loaded = load_prepared_goemotions_enrichment(
        project_root=tmp_path,
        release="semeval2025-posteval-44ddc04d",
    )
    assert len(loaded.train) == len(prepared.train)
    meta = json.loads(
        (
            tmp_path
            / "data/processed/goemotions_enrichment/eng_track_a/metadata.json"
        ).read_text(encoding="utf-8")
    )
    assert meta["preparation_variant"] == goemotions.PREPARATION_VARIANT
    assert "anger" in meta["mapping"]["groups"]

    reference = fake_reference()
    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset",
        lambda *args, **kwargs: reference,
    )

    def train(options, dataset):
        assert options.skip_test
        pd.testing.assert_frame_equal(dataset.train, loaded.train)
        assert dataset.dev is reference.dev
        assert dataset.test is reference.test
        return tmp_path / "run"

    monkeypatch.setattr("emotion_detection.experiments.reference._train_one", train)
    assert main(
        [
            "train", "reference", "--track", "a", "--device", "cpu",
            "--enrichment", "goemotions", "--project-root", str(tmp_path), "--skip-test",
        ]
    ) == 0

    reference.metadata["prepared_fingerprints"]["train"] = "changed-semeval-train"
    with pytest.raises(ReferencePreparationError, match="does not match the SemEval splits"):
        load_prepared_english_track_a(
            project_root=tmp_path, release=DEFAULT_RELEASE, enrichment="goemotions"
        )
