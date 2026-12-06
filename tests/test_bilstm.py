"""Offline BiLSTM Track A tests use synthetic English frames only."""

import json

import pandas as pd
import pytest

from emotion_detection.datasets.reference_types import (
    ReferenceDataset,
    prepared_fingerprint,
)
from emotion_detection.datasets.sources import ENGLISH_LABELS
from emotion_detection.experiments.english import (
    EnglishTrainingOptions,
    evaluate_english_run,
    train_english,
)
from emotion_detection.models.bilstm import (
    BiLstmTrackA,
    build_vocabulary,
    ensure_bilstm_registered,
    tokenize,
)
from emotion_detection.models.english import (
    available_english_models,
    supported_english_tracks,
    unregister_english_model,
)


def english_frames():
    def frame(split, rows):
        records = []
        for index in range(rows):
            labels = {
                name: int((index + offset) % 2 == 0)
                for offset, name in enumerate(ENGLISH_LABELS)
            }
            records.append(
                {
                    "id": f"{split}-{index}",
                    "text": f"happy sad day text {split} {index} anger fear joy",
                    **labels,
                }
            )
        return pd.DataFrame(records)

    splits = {
        "train": frame("train", 16),
        "dev": frame("dev", 6),
        "test": frame("test", 6),
    }
    metadata = {
        "track": "a",
        "language": "eng",
        "label_names": list(ENGLISH_LABELS),
        "prepared_fingerprints": {
            name: prepared_fingerprint(value) for name, value in splits.items()
        },
    }
    return ReferenceDataset(
        train=splits["train"],
        dev=splits["dev"],
        test=splits["test"],
        label_names=ENGLISH_LABELS,
        metadata=metadata,
    )


def test_tokenize_and_vocabulary_are_train_only():
    assert tokenize("Happy Day!") == ["happy", "day"]
    vocabulary = build_vocabulary(
        ["happy day", "happy day", "rare once"], min_frequency=2, max_size=100
    )
    assert "happy" in vocabulary and "day" in vocabulary
    assert "rare" not in vocabulary


def test_ensure_registered_is_idempotent_and_track_a_only():
    unregister_english_model("bilstm")
    ensure_bilstm_registered()
    ensure_bilstm_registered()
    assert "bilstm" in available_english_models()
    assert supported_english_tracks("bilstm") == ("a",)


def test_fit_selects_best_development_epoch_and_predicts(tmp_path):
    data = english_frames()
    model = BiLstmTrackA(device="cpu", seed=0, max_length=32)
    model.early_stopping_patience = 5
    model.batch_size = 2
    dev = data.dev.iloc[:5]
    data.metadata["prepared_fingerprints"]["dev"] = prepared_fingerprint(dev)
    model.fit(
        data.train,
        dev,
        output_dir=tmp_path / "output/runs",
        run_id="bilstm-a",
        seed=0,
        epochs=3,
        monitor="macro_f1",
        data_metadata=data.metadata,
    )
    run = tmp_path / "output/runs/bilstm-a"
    history = (run / "epoch_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(history) == 3
    selected = json.loads((run / "validation_report.json").read_text(encoding="utf-8"))
    assert selected["split"] == "dev"
    assert selected["monitor"] == "macro_f1"
    model.predict(dev)
    assert selected["metrics"]["loss"] == pytest.approx(model.evaluation_loss)
    assert (run / "checkpoint" / "model.pt").is_file()
    assert (run / "checkpoint" / "vocabulary.json").is_file()
    predicted = model.predict(data.test)
    assert predicted["id"].tolist() == data.test["id"].tolist()
    assert list(predicted.columns) == ["id", *ENGLISH_LABELS]
    assert model.evaluation_loss is not None
    restored = BiLstmTrackA.load(run / "checkpoint", device="cpu")
    again = restored.predict(data.test)
    assert again["id"].tolist() == predicted["id"].tolist()


def test_train_english_wires_bilstm(tmp_path, monkeypatch):
    data = english_frames()

    def load(track, language="eng", **kwargs):
        del kwargs
        assert track == "a" and language == "eng"
        return data

    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset", load
    )
    unregister_english_model("bilstm")
    ensure_bilstm_registered()
    run = train_english(
        EnglishTrainingOptions(
            model="bilstm",
            project_root=tmp_path,
            track="a",
            device="cpu",
            epochs=2,
            seed=0,
            run_id="wired-bilstm",
            skip_test=True,
        )
    )
    assert (run / "validation_report.json").is_file()
    assert not list(run.glob("test_*"))
    report = evaluate_english_run(run, project_root=tmp_path, device="cpu")
    assert "macro_f1" in report["metrics"]
    with pytest.raises(FileExistsError, match="already exist"):
        evaluate_english_run(run, project_root=tmp_path, device="cpu")


def test_bilstm_rejects_track_b_before_data_load(tmp_path, monkeypatch):
    ensure_bilstm_registered()

    def explode(*args, **kwargs):
        del args, kwargs
        raise AssertionError("data was touched")

    monkeypatch.setattr(
        "emotion_detection.datasets.load_prepared_reference_dataset", explode
    )
    with pytest.raises(ValueError, match="does not support track"):
        train_english(
            EnglishTrainingOptions(
                model="bilstm",
                project_root=tmp_path,
                track="b",
                device="cpu",
                run_id="bilstm-b",
            )
        )


def test_bilstm_rejects_fractional_epochs_before_data_load(tmp_path):
    ensure_bilstm_registered()
    with pytest.raises(ValueError, match="positive whole number"):
        train_english(
            EnglishTrainingOptions(
                model="bilstm", track="a", project_root=tmp_path, epochs=1.5
            )
        )
